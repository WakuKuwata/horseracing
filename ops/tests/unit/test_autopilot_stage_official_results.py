"""180 T036: official_results O1〜O6 (contracts/stages.md・research D4a)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot.stages import official_results

from .autopilot_fixtures import SAT, ctx, dc, ev, policy, races, t

R = races(SAT, 3)  # 10:00 / 10:30 / 11:00
A, B, C = sorted(R)
MIN = datetime.timedelta(minutes=1)


def _by_race(vs):
    return {v.race_id: v for v in vs if v.race_id}


def _day_action(vs):
    acts = [v.action for v in vs if v.action is not None and v.action.kind == "run"]
    assert len(acts) <= 1
    return acts[0] if acts else None


def test_o1_o2_o6_and_one_day_level_fetch():
    e = ev(SAT, R, corners_ok=frozenset({A}), results_rows=frozenset({A}))
    vs = official_results(e, dc(SAT, set(R)), ctx(t(SAT, 10, 45)))
    by = _by_race(vs)
    assert by[A].state == "applied"  # O2
    assert by[B].reason == "awaiting_results"  # O6 (10:30 + 10 min passed)
    assert by[C].reason == "not_yet"  # O1
    assert _day_action(vs).argv == ("jra_ops.sh", "results", SAT.isoformat())


def test_o6_waits_while_a_jra_results_job_runs_and_notifies_when_late():
    e = ev(SAT, R, jra_results_running=True)
    vs = official_results(e, dc(SAT, set(R)), ctx(t(SAT, 14, 1)))  # last post 11:00 + 3 h
    assert _day_action(vs) is None and any(v.reason == "in_flight" for v in vs)
    assert all(v.notify for v in vs if v.reason == "awaiting_results")


def test_o3_jrdb_first_results_block():
    e = ev(SAT, R, results_rows=frozenset(R), results_source={A: "jrdb"},
           corners_ok=frozenset({B, C}))
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 18))))[A]
    assert (v.state, v.reason) == ("blocked", "results_without_corners_jrdb") and v.notify


def test_o4_netkeiba_backfill_before_r9_then_o5():
    e = ev(SAT, R, results_rows=frozenset(R), results_source={A: "netkeiba"},
           corners_ok=frozenset({B, C}))
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 20))))[A]
    assert v.reason == "netkeiba_corner_backfill" and v.action is None  # before D+1 09:00
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 9, plus=1))))[A]
    assert v.action.kind == "enqueue" and v.action.origin == "corner_backfill"
    sent = {f"{SAT}/{A}": [{"origin": "corner_backfill", "at": t(SAT, 9, plus=1).isoformat()}]}
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 10, plus=1), enqueued=sent)))[A]
    assert v.action is None  # once
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 14, plus=1), enqueued=sent)))[A]
    assert v.reason == "netkeiba_corner_backfill"  # within 6 h of the back-fill
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 15, plus=1), enqueued=sent)))[A]
    assert (v.state, v.reason) == ("blocked", "results_without_corners_netkeiba")  # O5
    # a carried-over day (asleep until D+3): the back-fill is still queued once
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 10, plus=3))))[A]
    assert v.action is not None and v.action.origin == "corner_backfill"
    v = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 20), pol=policy(netkeiba=False))))[A]
    assert v.reason == "results_without_corners_netkeiba"  # R9: no back-fill any more


def test_results_without_provenance_or_official_without_corners_block():
    e = ev(SAT, R, results_rows=frozenset(R), results_source={B: "jra_official"},
           corners_ok=frozenset({C}))
    by = _by_race(official_results(e, dc(SAT, set(R)), ctx(t(SAT, 18))))
    assert by[A].reason == "results_no_provenance" and by[A].notify
    assert by[B].reason == "results_without_corners_official"
