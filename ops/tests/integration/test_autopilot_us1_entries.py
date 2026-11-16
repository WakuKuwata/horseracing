"""180 T045 (US1): the day before — wait until 15:00, wait while unpublished, fetch, stop on
the persons gate with a notice, write once the review is done, and nothing on the next tick."""

from __future__ import annotations

import datetime

import pytest
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot.tick import run_tick
from tests.autopilot_seed import (
    Clock,
    FakeWrappers,
    calendar_answer,
    jrdb_file,
    live_deps,
    live_policy,
    provenance,
    seed_day,
    t,
)

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)  # Saturday
POL = live_policy(entries=True)


def _entries(res):
    return next(v for v in res.verdicts if v.stage == "entries" and v.day == D)


def test_day_before_flow(engine, session, tmp_path, monkeypatch):
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    gate = {"published": False, "ready": False}
    rids = [f"{D.year}05050101", f"{D.year}05050102"]

    def fetch(s):
        if not gate["published"]:
            return {"jobs": [{"reason_code": "not_published"}], "exit_code": 0}
        jrdb_file(s, "KYI", D, "fetched", fetched_at=clock.now)
        jrdb_file(s, "BAC", D, "fetched", fetched_at=clock.now)
        return {"jobs": [{"reason_code": "fetched"}], "exit_code": 0}

    def write(s):
        from horseracing_db.models.jrdb import JrdbFile
        from sqlalchemy import select

        seed_day(s, D, 2)
        for r in rids:
            provenance(s, r, "race_static", "jrdb")
        kyi = s.scalars(select(JrdbFile).where(JrdbFile.kind == "KYI")).one()
        kyi.race_status = {r: {"status": "applied"} for r in rids}
        kyi.status = "applied"
        return {"jobs": [], "exit_code": 0}

    monkeypatch.setattr(
        "horseracing_scrape.jrdb.cli_write.persons_readiness",
        lambda s, a, d: {"ready": gate["ready"], "jockey": {"unreviewed": [] if gate["ready"]
                                                            else ["01234"]},
                         "trainer": {"unreviewed": []}},
    )
    ex = FakeWrappers(sf, {
        f"jrdb_ops.sh fetch {D} --kinds BAC KYI UKC": fetch,
        f"jrdb_ops.sh entries {D} --profile current": write,
        f"jra_ops.sh calendar {D}": calendar_answer(D, rids),
    })
    clock = Clock(t(D, 14, plus=-1))
    sent: list = []
    deps = live_deps(engine, tmp_path, POL, clock, ex, sent)

    assert _entries(run_tick(deps)).reason == "not_yet"
    clock.now = t(D, 15, 5, plus=-1)
    run_tick(deps)  # unpublished
    clock.now = t(D, 15, 15, plus=-1)
    assert _entries(run_tick(deps)).reason == "not_published"  # throttled, no new request
    assert sum(1 for c in ex.calls if c[1] == "fetch") == 1
    gate["published"] = True
    clock.now = t(D, 15, 30, plus=-1)
    run_tick(deps)  # fetched
    clock.now = t(D, 15, 40, plus=-1)
    res = run_tick(deps)
    assert _entries(res).reason == "persons_unreviewed"
    assert any("persons_unreviewed" in n["key"] for n in res.record["notifications"])
    gate["ready"] = True
    clock.now = t(D, 16, plus=-1)
    run_tick(deps)  # written
    clock.now = t(D, 16, 10, plus=-1)
    res = run_tick(deps)
    assert _entries(res).state == "applied"
    n_calls = len(ex.calls)
    clock.now = t(D, 16, 20, plus=-1)
    run_tick(deps)
    assert [c for c in ex.calls[n_calls:] if c[1] in ("fetch", "entries")] == []
