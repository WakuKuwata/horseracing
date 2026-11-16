"""180 T030: an outage over a race day's refresh window is recorded once, with the races whose
window passed without a refresh (research D14)."""

from __future__ import annotations

from horseracing_ops.autopilot.tick import detect_outage, target_days, thursdays

from .autopilot_fixtures import SAT, ev, job, races, t

R = races(SAT, 3)  # posts 10:00 / 10:30 / 11:00
A, B, C = sorted(R)


def test_gap_over_the_window_lists_the_races_missed():
    e = ev(SAT, R, refresh_jobs={C: [job(started=t(SAT, 10, 5))]})
    out = detect_outage({"last_tick_at": t(SAT, 8).isoformat()}, t(SAT, 12), {SAT: e})
    assert out["race_day"] == SAT.isoformat() and out["races_missed"] == [A, B]


def test_short_gap_or_gap_outside_the_window_is_no_outage():
    e = ev(SAT, R)
    assert detect_outage({"last_tick_at": t(SAT, 9, 50).isoformat()}, t(SAT, 10, 10),
                         {SAT: e}) is None
    assert detect_outage({"last_tick_at": t(SAT, 1).isoformat()}, t(SAT, 7), {SAT: e}) is None
    assert detect_outage({}, t(SAT, 12), {SAT: e}) is None


def test_days_and_thursdays():
    days = target_days(SAT, {}, {SAT.replace(day=7)})
    assert SAT in days and SAT.replace(day=22) in days and SAT.replace(day=7) in days
    th = thursdays(SAT)
    assert [d.weekday() for d in th] == [3, 3] and th[1] == SAT.replace(day=19)
