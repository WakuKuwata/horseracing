"""180 T010 (research D5・contracts/cli.md (3)): ``jrdb-results`` writes a 正式 SED race only once
its 通過順 are in (official results / netkeiba back-fill); the race waits as ``pending``, the
next run takes it again, an applied race is never re-written nor overwritten by ``pending``, the
paired SRB mirrors the per-race states, and ``--allow-before-official-results`` lifts the wait."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import pytest
from horseracing_db.enums import EntryStatus
from horseracing_db.models import RaceHorse
from horseracing_db.models.jrdb import JrdbFile
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

from horseracing_scrape.corners import corners_complete
from horseracing_scrape.jrdb import upsert_jrdb as W
from horseracing_scrape.jrdb.cli import ingest_archive_bytes
from horseracing_scrape.jrdb.cli_write import run_write
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_scrape.upsert import Counts
from tests._jrdb_synth import (
    DAY,
    JST,
    YEAR,
    public_sample,
    shift_raw,
    shifted_results,
    synth_kyi_raw,
    synth_ukc_raw,
)

pytestmark = pytest.mark.integration
T0 = datetime.datetime(2026, 9, 12, 20, 0, tzinfo=JST)
FORMAL_AT = datetime.datetime.combine(DAY, datetime.time(18, 0), tzinfo=JST) + datetime.timedelta(
    days=8
)
DAY6 = DAY.strftime("%y%m%d")


def _ingest(session, artifacts: Path, name: str, raw: bytes, *, fetched_at) -> None:
    ingest_archive_bytes(
        session, raw=raw, name=name, variant="daily", url="u", fetched_at=fetched_at,
        published_at=None, artifacts_dir=artifacts, counts=Counts(), files_summary=[],
    )
    session.commit()


def _args(policy: Path, artifacts: Path, command: str, **extra) -> argparse.Namespace:
    return argparse.Namespace(
        command=command, date=DAY.isoformat(), profile="current", venue=None, database_url=None,
        policy=str(policy), artifacts_dir=str(artifacts), json=True, **extra,
    )


def _official_corners(session, race_id: str) -> None:
    """Stand-in for the official results: finishers with corners (+ one 競走中止 without)."""

    horses = session.scalars(
        select(RaceHorse).where(
            RaceHorse.race_id == race_id, RaceHorse.entry_status == EntryStatus.STARTED
        ).order_by(RaceHorse.horse_number)
    ).all()
    for i, rh in enumerate(horses):
        stopped = i == len(horses) - 1
        session.execute(
            text(
                "INSERT INTO race_results (race_id, horse_id, finish_order, corner_orders, "
                "result_status, created_at, updated_at) VALUES (:r, :h, :f, :c, :s, now(), now())"
            ),
            {"r": race_id, "h": rh.horse_id, "f": None if stopped else i + 1,
             "c": None if stopped else ["1", "1"], "s": "stopped" if stopped else "finished"},
        )
    session.execute(
        text(
            "INSERT INTO race_field_provenance (race_id, field_group, source, observed_at) "
            "VALUES (:r, 'results', 'jra_official', now())"
        ),
        {"r": race_id},
    )
    session.commit()


def _status(session, kind: str) -> tuple[str, dict]:
    session.expire_all()
    rows = session.scalars(
        select(JrdbFile).where(JrdbFile.kind == kind, JrdbFile.status != "superseded")
    ).all()
    assert len(rows) == 1, [(r.kind, r.status) for r in rows]
    return rows[0].status, rows[0].race_status or {}


@pytest.fixture
def day_with_formal(engine, session, tmp_path):
    artifacts = tmp_path / "artifacts"
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"jrdb_enabled": True}), encoding="utf-8")
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    results = shifted_results(races=2)
    bac = shift_raw("BAC", public_sample("BAC").read_bytes(), year_from=2008, year_to=YEAR)
    _ingest(session, artifacts, f"BAC{DAY6}.txt", bac, fetched_at=T0)
    _ingest(session, artifacts, f"KYI{DAY6}.txt", synth_kyi_raw(results), fetched_at=T0)
    _ingest(session, artifacts, f"UKC{DAY6}.txt", synth_ukc_raw(results, race_year=YEAR),
            fetched_at=T0)
    assert run_write(_args(policy, artifacts, "jrdb-entries"), session_factory=sf,
                     artifacts=artifacts, production_url=None).exit_code == 0
    sed = shift_raw("SED", public_sample("SED").read_bytes(), year_from=2008, year_to=YEAR)
    srb = shift_raw("SRB", public_sample("SRB").read_bytes(), year_from=2008, year_to=YEAR)
    _ingest(session, artifacts, f"SED{DAY6}.txt", sed, fetched_at=FORMAL_AT)
    _ingest(session, artifacts, f"SRB{DAY6}.txt", srb, fetched_at=FORMAL_AT)
    rids = sorted({race_id_from_key(r.key, file_year=YEAR) for r in results})
    return sf, policy, artifacts, rids


def _results(sf, policy, artifacts, **extra):
    return run_write(_args(policy, artifacts, "jrdb-results", **extra), session_factory=sf,
                     artifacts=artifacts, production_url=None)


def test_waits_per_race_then_writes_once_the_corners_are_in(session, day_with_formal):
    sf, policy, artifacts, rids = day_with_formal
    r1, r2 = rids
    _official_corners(session, r1)
    assert corners_complete(session, r1) and not corners_complete(session, r2)

    wr = _results(sf, policy, artifacts)
    assert wr.exit_code == 0, wr
    job = wr.jobs[0]
    assert job.get("awaiting_official_results", 0) >= 1  # (h) the count of waiting races
    st, races = _status(session, "SED")
    assert races[r1]["status"] == "applied"
    assert races[r2] == {**races[r2], "status": "pending", "reason": "awaiting_official_results"}
    assert st == "partially_applied"  # (e)
    _, srb_races = _status(session, "SRB")  # (d) the paired SRB mirrors the SED's states
    assert srb_races[r1]["status"] == "applied" and srb_races[r2]["status"] == "pending"
    n_r2 = session.execute(text("SELECT count(*) FROM race_results WHERE race_id=:r"),
                           {"r": r2}).scalar_one()
    assert n_r2 == 0  # (a) nothing written for the waiting race
    r1_applied_at = races[r1]["applied_at"]

    _official_corners(session, r2)
    wr2 = _results(sf, policy, artifacts)
    assert wr2.exit_code == 0, wr2
    st, races = _status(session, "SED")
    assert races[r2]["status"] == "applied" and st == "applied"  # (c) (e)
    assert races[r1]["applied_at"] == r1_applied_at  # (b) the applied race was not re-run


def test_override_writes_without_the_corners_and_says_so(session, day_with_formal):
    sf, policy, artifacts, rids = day_with_formal
    _official_corners(session, rids[0])
    wr = _results(sf, policy, artifacts, allow_before_official_results=True)
    assert wr.exit_code == 0, wr
    job = wr.jobs[0]
    assert job.get("official_wait_overridden") is True  # (f)
    assert job.get("official_wait_overridden_races") == 1  # (h) the one race without corners
    st, races = _status(session, "SED")
    assert {races[r]["status"] for r in rids} == {"applied"} and st == "applied"


def test_pending_never_overwrites_applied():  # merge rule, (b)
    now = datetime.datetime.now(datetime.UTC)
    new = W.RaceStatus()
    new.set("R1", "pending", "awaiting_official_results", now)
    new.set("R2", "pending", "awaiting_official_results", now)
    merged = W.merge_race_status({"R1": {"status": "applied"}, "R2": {"status": "failed"}}, new)
    assert merged["R1"]["status"] == "applied" and merged["R2"]["status"] == "pending"


def test_canonical_profile_does_not_wait(session, day_with_formal):
    """(g) ``jrdb_canonical`` writes its own 通過順, so it never waits for official corners."""

    sf, policy, artifacts, rids = day_with_formal
    from horseracing_scrape.jrdb.cli_write import _day_files

    with sf() as s:
        files = _day_files(s, artifacts, ("SED",), DAY, profile="jrdb_canonical", venue=None)
        sed = next(f for f in files if f.decoded is not None)
        st = W.RaceStatus()
        c = W.upsert_jrdb_results(
            s, sed.decoded.rows, [], profile="jrdb_canonical", edition="formal", year=YEAR,
            observed_at=datetime.datetime.now(datetime.UTC), job_id=None, race_status=st,
            wait_for_corners=True,
        )
        s.rollback()
    assert not c.extra.get("awaiting_official_results")
    assert "pending" not in {v["status"] for v in st.applied.values()}


def test_all_pending_is_partially_applied(session, day_with_formal):
    """codex impl #4: a version with every race waiting is the version being applied."""

    sf, policy, artifacts, rids = day_with_formal
    wr = _results(sf, policy, artifacts)
    assert wr.exit_code == 0, wr
    st, races = _status(session, "SED")
    assert {races[r]["status"] for r in rids} == {"pending"} and st == "partially_applied"


def test_srb_recovered_after_its_sed_was_applied_still_lands(session, day_with_formal):
    """codex impl #5: the SED's races are applied, its SRB is reset (e.g. re-fetched after a
    failure) — the next run takes those races again for the laps and marks the SRB applied."""

    sf, policy, artifacts, rids = day_with_formal
    for r in rids:
        _official_corners(session, r)
    assert _results(sf, policy, artifacts).exit_code == 0
    session.expire_all()
    srb = session.scalars(select(JrdbFile).where(JrdbFile.kind == "SRB",
                                                 JrdbFile.status != "superseded")).one()
    srb.race_status, srb.status = {}, "fetched"
    session.commit()
    assert _results(sf, policy, artifacts).exit_code == 0
    st, races = _status(session, "SRB")
    assert {races[r]["status"] for r in rids} == {"applied"} and st == "applied"
