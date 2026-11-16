"""180 T038: payouts P1〜P8 and the first-match combinations (contracts/stages.md・research D7)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot.stages import payouts

from .autopilot_fixtures import SAT, ctx, dc, ev, fv, races, t

R = races(SAT, 3)
ALL = set(R)
A = min(ALL)
FETCH = ("jrdb_ops.sh", "fetch", SAT.isoformat(), "--kinds", "HJC")
WRITE = ("jrdb_ops.sh", "payouts", SAT.isoformat(), "--profile", "current")


def _ev(**kw):
    kw.setdefault("results_rows", frozenset(ALL))
    return ev(SAT, R, **kw)


def test_p1_unknown_expected_set():
    v = payouts(_ev(), dc(SAT, None, reason="calendar_mismatch"), ctx(t(SAT, 18)))
    assert (v.state, v.reason) == ("unknown", "calendar_mismatch") and not v.notify
    assert payouts(_ev(), dc(SAT, None), ctx(t(SAT, 21))).notify


def test_p2_no_hjc_before_every_result_and_time_does_not_replace_it():
    e = _ev(results_rows=frozenset(ALL - {A}))
    v = payouts(e, dc(SAT, ALL), ctx(t(SAT, 13)))
    assert (v.state, v.reason) == ("waiting", "awaiting_all_results") and v.action is None
    late = payouts(e, dc(SAT, ALL), ctx(t(SAT, 23)))  # long after the last post
    assert late.action is None and late.notify  # still not fetched; only a notice


def test_p6_fetch_then_p8_write():
    v = payouts(_ev(), dc(SAT, ALL), ctx(t(SAT, 17)))
    assert v.action.argv == FETCH
    e = _ev(files={"HJC": [fv("HJC", "fetched")]})
    e.file_races = {e.files["HJC"][0].file_id: frozenset(ALL)}
    assert payouts(e, dc(SAT, ALL), ctx(t(SAT, 17))).action.argv == WRITE


def test_p7_partial_fetched_version_is_applied_then_p5_blocks():
    e = _ev(files={"HJC": [fv("HJC", "fetched")]})
    e.file_races = {e.files["HJC"][0].file_id: frozenset({A})}
    assert payouts(e, dc(SAT, ALL), ctx(t(SAT, 17))).action.argv == WRITE  # P7
    cur = fv("HJC", "applied", applied={A})
    e = _ev(files={"HJC": [cur]})
    e.file_races = {cur.file_id: frozenset({A})}
    v = payouts(e, dc(SAT, ALL), ctx(t(SAT, 17, 20)))
    assert (v.state, v.reason) == ("blocked", "partial_version") and v.notify
    assert v.action is not None and v.action.recheck  # keeps looking for the full version


def test_p3_held_wins_over_applied_and_partial():
    cur = fv("HJC", "applied", applied={A})
    e = _ev(files={"HJC": [cur, fv("HJC", "held")]})
    e.file_races = {cur.file_id: frozenset({A})}
    v = payouts(e, dc(SAT, ALL), ctx(t(SAT, 20)))
    assert (v.state, v.reason) == ("blocked", "held_present") and "--replaces" in v.todo


def test_p4_applied_with_recheck_until_next_day_noon():
    cur = fv("HJC", "applied", applied=ALL)
    e = _ev(files={"HJC": [cur]})
    e.file_races = {cur.file_id: frozenset(ALL)}
    v = payouts(e, dc(SAT, ALL), ctx(t(SAT, 18)))
    assert v.state == "applied" and v.action.argv == FETCH and v.action.recheck
    recent = {f"{SAT}/payouts/recheck": {"last_at": t(SAT, 17).isoformat()}}
    assert payouts(e, dc(SAT, ALL), ctx(t(SAT, 18), attempts=recent)).action is None
    assert payouts(e, dc(SAT, ALL), ctx(t(SAT, 12, plus=1))).action is None


def test_recheck_every_three_hours():
    cur = fv("HJC", "applied", applied=ALL)
    e = _ev(files={"HJC": [cur]})
    att = {f"{SAT}/payouts/recheck": {"last_at": t(SAT, 18).isoformat()}}
    assert payouts(e, dc(SAT, ALL), ctx(t(SAT, 20, 59), attempts=att)).action is None
    now = t(SAT, 18) + datetime.timedelta(hours=3)
    assert payouts(e, dc(SAT, ALL), ctx(now, attempts=att)).action is not None
