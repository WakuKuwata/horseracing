"""180 T050 (US3): nothing before Thursday 16:00; the 正式版 is written only for races whose
corners are in, the rest wait (``pending``) and are written on a later tick."""

from __future__ import annotations

import datetime

import pytest
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot.stages import formal_from
from horseracing_ops.autopilot.tick import run_tick
from tests.autopilot_seed import (
    Clock,
    FakeWrappers,
    jrdb_file,
    live_deps,
    live_policy,
    results,
    seed_day,
)

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 14)  # Saturday; formal from Thu 11/19 16:00
POL = live_policy(formal=True)


def test_formal_waits_for_corners(engine, session, tmp_path):
    a, b = seed_day(session, D, 2)
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])  # past day: kyi_fallback set
    results(session, a)  # official results with corners for race a only
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    holder = {}

    def fetch(s):
        holder["row"] = jrdb_file(s, "SED", D, "fetched", fetched_at=clock.now).jrdb_file_id
        return {"jobs": [{"reason_code": "fetched"}], "exit_code": 0}

    def write(s):  # what jrdb-results does under research D5
        from horseracing_db.models.jrdb import JrdbFile
        from horseracing_scrape.corners import corners_complete

        row = s.get(JrdbFile, holder["row"])
        rs = dict(row.race_status or {})
        for r in (a, b):
            if rs.get(r, {}).get("status") == "applied":
                continue
            rs[r] = ({"status": "applied"} if corners_complete(s, r)
                     else {"status": "pending", "reason": "awaiting_official_results"})
        row.race_status = rs
        row.status = ("applied" if all(v["status"] == "applied" for v in rs.values())
                      else "partially_applied")
        return {"jobs": [{"awaiting_official_results": sum(v["status"] == "pending"
                                                           for v in rs.values())}]}

    ex = FakeWrappers(sf, {
        f"jrdb_ops.sh fetch {D} --kinds SED SRB": fetch,
        f"jrdb_ops.sh results {D} --profile current": write,
    })
    clock = Clock(formal_from(D) - datetime.timedelta(minutes=30))  # Thu 15:30 (published 11:30)
    deps = live_deps(engine, tmp_path, POL, clock, ex)
    run_tick(deps)
    assert [c for c in ex.calls if c[1] != "calendar"] == []  # not before 16:00
    clock.now = formal_from(D)
    run_tick(deps)  # fetch
    clock.now += datetime.timedelta(minutes=10)
    run_tick(deps)  # write: a applied, b pending
    with sf() as s:
        from horseracing_db.models.jrdb import JrdbFile

        rs = s.get(JrdbFile, holder["row"]).race_status
    assert rs[a]["status"] == "applied" and rs[b]["status"] == "pending"
    results(session, b)  # corners for b arrive
    clock.now += datetime.timedelta(minutes=10)
    run_tick(deps)  # the same writer ran 10 min ago: throttled (30 min, codex impl #9)
    assert sum(1 for c in ex.calls if c[1] == "results") == 1
    clock.now += datetime.timedelta(minutes=21)
    run_tick(deps)  # write again (only b is unapplied)
    clock.now += datetime.timedelta(minutes=10)
    res = run_tick(deps)
    v = next(v for v in res.verdicts if v.stage == "formal" and v.day == D)
    assert v.state == "applied"
