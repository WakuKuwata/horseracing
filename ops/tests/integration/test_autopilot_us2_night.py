"""180 T042 (US2): the night — official results first, no HJC until every race has results,
then HJC → payouts; a partial HJC is applied and reported, the full one ends ``held``."""

from __future__ import annotations

import datetime

import pytest
from sqlalchemy.orm import sessionmaker

from horseracing_ops.autopilot import STAGES  # noqa: F401
from horseracing_ops.autopilot.tick import run_tick
from tests.autopilot_seed import (
    Clock,
    FakeWrappers,
    calendar_answer,
    jrdb_file,
    live_deps,
    live_policy,
    results,
    seed_day,
    t,
)

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)
POL = live_policy(official_results=True, payouts=True, sokuho=True)


def _verdict(res, stage, race=None):
    vs = [v for v in res.verdicts if v.stage == stage and v.day == D and v.race_id == race]
    return vs[0]


def test_night_flow(engine, session, tmp_path, monkeypatch):
    a, b = seed_day(session, D, 2, first=(15, 0))  # posts 15:00 / 15:30
    jrdb_file(session, "KYI", D, "applied", applied=[a, b])
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    state = {"jra_results_calls": 0, "hjc": "partial"}

    def jra_results(s):
        state["jra_results_calls"] += 1
        for r in (a, b):
            post_ok = clock.now >= t(D, 15, 10) + datetime.timedelta(minutes=30 * (r == b))
            if post_ok:
                results(s, r)
        return {"jobs": [], "exit_code": 0}

    def fetch_hjc(s):
        races = [a] if state["hjc"] == "partial" else [a, b]
        status = "fetched"
        if state["hjc"] == "full":
            status = "held"
        row = jrdb_file(s, "HJC", D, status, fetched_at=clock.now)
        state.setdefault("rows", []).append((row.jrdb_file_id, races))
        return {"jobs": [{"reason_code": "held" if status == "held" else "fetched"}],
                "exit_code": 0}

    def payouts_write(s):
        from horseracing_db.models.jrdb import JrdbFile

        fid, races = state["rows"][-1]
        row = s.get(JrdbFile, fid)
        row.race_status = {r: {"status": "applied"} for r in races}
        row.status = "applied" if set(races) == {a, b} else "partially_applied"
        return {"jobs": [], "exit_code": 0}

    def file_races(_session, _artifacts, kind, day):
        return [{"jrdb_file_id": str(fid), "races": races} for fid, races in state.get("rows", [])]

    monkeypatch.setattr("horseracing_scrape.jrdb.cli_write.file_races", file_races)
    ex = FakeWrappers(sf, {
        f"jra_ops.sh calendar {D}": calendar_answer(D, [a, b]),
        f"jra_ops.sh results {D}": jra_results,
        f"jrdb_ops.sh fetch {D} --kinds HJC": fetch_hjc,
        f"jrdb_ops.sh payouts {D} --profile current": payouts_write,
        f"jrdb_ops.sh fetch {D} --kinds SED": lambda s: {"jobs": [{"reason_code": "fetched"}]},
    })
    clock = Clock(t(D, 15, 15))
    sent: list = []
    deps = live_deps(engine, tmp_path, POL, clock, ex, sent)

    res = run_tick(deps)  # 15:15 — race a done, b not yet
    assert any(c[:2] == ("jra_ops.sh", "results") for c in ex.calls)
    assert _verdict(res, "official_results", a).state == "waiting"  # results land this tick
    assert not any("HJC" in c for c in ex.calls)

    clock.now = t(D, 15, 25)
    res = run_tick(deps)
    assert _verdict(res, "payouts").reason == "awaiting_all_results"
    assert not any("HJC" in c for c in ex.calls)  # still no HJC: race b has no result

    clock.now = t(D, 16, 50)
    run_tick(deps)  # jra results again (throttle passed) → b's results in
    clock.now = t(D, 17, 0)
    run_tick(deps)  # all results → HJC (partial version) fetched
    assert any("HJC" in c for c in ex.calls)
    clock.now = t(D, 17, 10)
    run_tick(deps)  # P7: the partial version is applied
    clock.now = t(D, 17, 20)
    res = run_tick(deps)
    v = _verdict(res, "payouts")
    assert (v.state, v.reason) == ("blocked", "partial_version")
    assert any("partial_version" in n["key"] for n in res.record["notifications"])

    state["hjc"] = "full"
    clock.now = t(D, 20, 30)  # recheck (3 h) fetches the full version → held
    run_tick(deps)
    clock.now = t(D, 20, 40)
    res = run_tick(deps)
    assert _verdict(res, "payouts").reason == "held_present"
