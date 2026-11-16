"""180 T043: entries E1〜E7 (contracts/stages.md) and spec US1 acceptance 1〜5."""

from __future__ import annotations

from horseracing_ops.autopilot.stages import entries

from .autopilot_fixtures import SAT, ctx, dc, ev, fv, races, t

R = races(SAT)
ALL = set(R)


def _applied_ev(**kw):
    return ev(SAT, R, files={"KYI": [fv("KYI", "applied", applied=ALL)],
                             "BAC": [fv("BAC", "applied")]},
              race_static_jrdb=frozenset(ALL), **kw)


def test_e1_before_the_day_before_1500():
    v = entries(ev(SAT, R), dc(SAT, ALL), ctx(t(SAT, 14, 59, plus=-1)))
    assert (v.state, v.reason) == ("waiting", "not_yet")


def test_e2_held_wins_over_everything():
    e = _applied_ev()
    e.files["BAC"].append(fv("BAC", "held"))
    v = entries(e, dc(SAT, ALL), ctx(t(SAT, 16, plus=-1)))
    assert (v.state, v.reason) == ("blocked", "held_present") and v.notify and v.todo


def test_e3_applied_when_kyi_and_static_cover_the_expected_races():  # US1-1 (second tick)
    v = entries(_applied_ev(), dc(SAT, ALL), ctx(t(SAT, 16, plus=-1)))
    assert v.state == "applied" and v.races_done == 2 and v.action is None


def test_e4_written_but_calendar_unconfirmed_is_unknown_and_notifies_after_2000():  # US1-5
    v = entries(_applied_ev(), dc(SAT, None, reason="calendar_mismatch"),
                ctx(t(SAT, 19, plus=-1)))
    assert (v.state, v.reason) == ("unknown", "calendar_unconfirmed") and not v.notify
    v = entries(_applied_ev(), dc(SAT, None), ctx(t(SAT, 20, plus=-1)))
    assert v.notify


def test_e5_fetch_when_no_kyi_yet():  # US1-1 (first tick) / US1-2 / US1-4
    v = entries(ev(SAT, {}), dc(SAT, None, kind="unknown"), ctx(t(SAT, 7)))  # after a long sleep
    assert v.action.argv == ("jrdb_ops.sh", "fetch", SAT.isoformat(), "--kinds", "BAC", "KYI",
                             "UKC")
    att = {f"{SAT}/entries": {"outcome": "waiting", "reason_code": "not_published",
                              "last_at": t(SAT, 6, 55).isoformat()}}
    v = entries(ev(SAT, {}), dc(SAT, None), ctx(t(SAT, 7), attempts=att))
    assert (v.state, v.reason) == ("waiting", "not_published") and v.action is None  # US1-2


def test_e5_never_arrived_after_the_day():
    v = entries(ev(SAT, {}), dc(SAT, None), ctx(t(SAT, 23, 59)))
    assert v.reason == "kyi_never_arrived" and v.notify


def test_e6_persons_gate_blocks_and_reopens():  # US1-3
    e = ev(SAT, {}, files={"KYI": [fv("KYI", "fetched")]}, persons_ready=False,
           persons_unreviewed=2)
    v = entries(e, dc(SAT, None), ctx(t(SAT, 16, plus=-1)))
    assert (v.state, v.reason) == ("blocked", "persons_unreviewed") and v.notify
    assert "2" in v.todo
    e.persons_ready = True
    v = entries(e, dc(SAT, None), ctx(t(SAT, 16, 10, plus=-1)))
    assert v.action.argv[:2] == ("jrdb_ops.sh", "entries")  # E7 once the review is done


def test_e7_rerun_for_unapplied_races():
    e = ev(SAT, R, files={"KYI": [fv("KYI", "partially_applied", applied={min(ALL)})]},
           race_static_jrdb=frozenset(ALL), persons_ready=True)
    v = entries(e, dc(SAT, ALL), ctx(t(SAT, 16, plus=-1)))
    assert v.action.argv == ("jrdb_ops.sh", "entries", SAT.isoformat(), "--profile", "current")
