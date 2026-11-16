"""Seed helpers and a fake wrapper executor for the autopilot integration tests (Feature 180).

``FakeWrappers`` stands in for ``scripts/jrdb_ops.sh`` / ``scripts/jra_ops.sh``: it records each
argv and applies a scripted effect to the test DB (the shape of what the real command would leave
behind), returning the same JSON-derived ``ActionResult`` the real executor builds. Nothing leaves
the process; the real wrappers are never started."""

from __future__ import annotations

import datetime
import hashlib
import uuid

from horseracing_db.enums import EntryStatus
from horseracing_db.models import Horse, IngestionJob, Race, RaceHorse
from horseracing_db.models.jrdb import JrdbFile
from sqlalchemy import text
from sqlalchemy.orm import Session

from horseracing_ops.autopilot import JST
from horseracing_ops.autopilot.actions import ActionResult


def t(day: datetime.date, hh: int, mm: int = 0, *, plus: int = 0) -> datetime.datetime:
    return datetime.datetime.combine(
        day + datetime.timedelta(days=plus), datetime.time(hh, mm), tzinfo=JST
    )


def rid(day: datetime.date, no: int, venue: str = "05") -> str:
    return f"{day.year}{venue}0501{no:02d}"


def seed_day(session: Session, day: datetime.date, n: int = 2, *, first=(10, 0)) -> list[str]:
    rids = []
    for i in range(n):
        r = rid(day, i + 1)
        post = t(day, *first) + datetime.timedelta(minutes=30 * i)
        session.merge(Race(race_id=r, race_number=i + 1, race_date=day, venue_code="05",
                           post_time=post))
        for h in range(1, 4):
            hid = f"H{r[-4:]}{h}"
            session.merge(Horse(horse_id=hid, horse_name=hid, data_source="jrdb"))
            session.merge(RaceHorse(race_id=r, horse_id=hid, horse_number=h,
                                    entry_status=EntryStatus.STARTED))
        rids.append(r)
    session.commit()
    return rids


def provenance(session: Session, race_id: str, group: str, source: str) -> None:
    session.execute(
        text(
            "INSERT INTO race_field_provenance (race_id, field_group, source, observed_at) "
            "VALUES (:r, :g, :s, now()) ON CONFLICT (race_id, field_group) "
            "DO UPDATE SET source = EXCLUDED.source"
        ),
        {"r": race_id, "g": group, "s": source},
    )


def results(session: Session, race_id: str, *, corners: bool = True, source="jra_official"):
    hids = session.execute(
        text("SELECT horse_id FROM race_horses WHERE race_id = :r ORDER BY horse_number"),
        {"r": race_id},
    ).scalars().all()
    for i, h in enumerate(hids):
        session.execute(
            text(
                "INSERT INTO race_results (race_id, horse_id, finish_order, corner_orders, "
                "result_status, created_at, updated_at) VALUES (:r, :h, :f, :c, 'finished', "
                "now(), now()) ON CONFLICT DO NOTHING"
            ),
            {"r": race_id, "h": h, "f": i + 1, "c": ["1", "2"] if corners else None},
        )
    provenance(session, race_id, "results", source)
    session.commit()


def jrdb_file(session: Session, kind: str, day: datetime.date, status: str, *,
              applied=(), pending=(), fetched_at=None, variant="daily") -> JrdbFile:
    rs = {r: {"status": "applied"} for r in applied}
    rs.update({r: {"status": "pending", "reason": "awaiting_official_results"} for r in pending})
    row = JrdbFile(
        jrdb_file_id=uuid.uuid4(), kind=kind, data_date=day, variant=variant,
        sha256=hashlib.sha256(uuid.uuid4().bytes).hexdigest(), size_bytes=1, record_length=1,
        source_url_sha256="u", fetched_at=fetched_at or t(day, 12, plus=-1), status=status,
        race_status=rs,
    )
    session.add(row)
    session.commit()
    return row


def refresh_job(session: Session, race_id: str, *, status="succeeded", started=None,
                odds=True, predict=True) -> None:
    summary = {"refresh_origin": "daily_bulk"}
    if odds:
        summary["odds_written_by"] = "jra_official"
    if predict:
        summary["predict_job_id"] = "p"
    session.add(IngestionJob(source="netkeiba", job_type="refresh_race", scope="race",
                             scope_value=race_id, status=status, started_at=started,
                             completed_at=started, summary=summary))
    session.commit()


class FakeWrappers:
    """argv → effect(session) and a JSON doc; unknown argv → exit 1."""

    def __init__(self, session_factory, effects: dict | None = None):
        self.sf = session_factory
        self.effects = effects or {}
        self.calls: list[tuple[str, ...]] = []

    def run(self, argv, *, budget_s: float) -> ActionResult:
        self.calls.append(tuple(argv))
        key = " ".join(argv[:2])
        eff = self.effects.get(" ".join(argv)) or self.effects.get(key)
        if eff is None:
            return ActionResult(tuple(argv), 1, 0.01, payload={"jobs": []})
        with self.sf() as s:
            doc = eff(s) or {"jobs": [], "exit_code": 0}
            s.commit()
        from horseracing_ops.autopilot.actions import summarize

        reasons, code, counts = summarize(doc)
        return ActionResult(tuple(argv), int(doc.get("exit_code", 0)), 0.01,
                            reason_codes=reasons, error_code=code, counts=counts, payload=doc)


def live_policy(**stages):
    from horseracing_ops.autopilot import STAGES
    from horseracing_ops.autopilot.policy import AutopilotPolicy

    st = {s: False for s in STAGES}
    st.update(stages)
    return AutopilotPolicy(enabled=True, mode="live", stages=st, collection_paused=False,
                           netkeiba_enabled=True)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def live_deps(engine, tmp_path, policy, clock, executor, sent=None):
    from horseracing_ops.autopilot.tick import TickDeps

    return TickDeps(
        database_url=engine.url.render_as_string(hide_password=False),
        state_dir=tmp_path / "state",
        artifacts=tmp_path / "artifacts",
        policy_loader=lambda: policy,
        fingerprint=lambda: [["p", 1]],
        executor=executor,
        sender=(sent.append if sent is not None else (lambda m: None)),
        clock=clock,
    )


def calendar_answer(day, rids, venue="05"):
    """A ``jra_ops.sh calendar`` effect: the official page lists exactly ``rids``."""

    def eff(_s):
        return {"jobs": [], "exit_code": 0, "calendar": {
            "listed": True, "venues": {venue: sorted(int(r[-2:]) for r in rids)},
            "cancelled": {}, "error": None, "listed_dates": [day.isoformat()],
            "covered_from": day.isoformat(), "covered_to": day.isoformat()}}
    return eff
