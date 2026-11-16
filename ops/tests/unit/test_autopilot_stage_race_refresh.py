"""180 T051: race_refresh R1〜R8 (contracts/stages.md・research D8)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot.stages import race_refresh

from .autopilot_fixtures import SAT, ctx, dc, ev, job, policy, t

POST = t(SAT, 12)
RID = f"{SAT.year}05050101"
MIN = datetime.timedelta(minutes=1)


def _one(e, now, **kw):
    out = [v for v in race_refresh(e, dc(SAT, {RID}), ctx(now, **kw)) if v.race_id == RID]
    assert len(out) == 1
    return out[0]


def _ev(jobs=()):
    return ev(SAT, {RID: POST}, refresh_jobs={RID: list(jobs)})


def test_r1_before_the_window():
    assert _one(_ev(), POST - 61 * MIN).reason == "not_yet"


def test_r2_applied_needs_a_job_started_in_the_window_with_odds_and_prediction():
    v = _one(_ev([job(started=POST - 50 * MIN)]), POST - 30 * MIN)
    assert v.state == "applied"
    old = _one(_ev([job(started=POST - 70 * MIN)]), POST - 30 * MIN)  # before the window
    assert old.state != "applied"
    partial = _one(_ev([job("partial", started=POST - 50 * MIN, odds=False)]), POST - 30 * MIN)
    assert partial.state != "applied"  # PARTIAL (odds failed) is not applied


def test_r3_in_flight():
    assert _one(_ev([job("queued", started=None)]), POST - 40 * MIN).reason == "in_flight"


def test_r4_two_successes_without_prediction_block():
    jobs = [job(started=POST - 55 * MIN, predict=False), job(started=POST - 25 * MIN, predict=False)]
    v = _one(_ev(jobs), POST - 20 * MIN)
    assert (v.state, v.reason) == ("blocked", "predict_not_enqueued") and v.notify


def test_r5_missed_window():
    v = _one(_ev(), POST - 4 * MIN)
    assert (v.state, v.reason) == ("blocked", "missed_window") and not v.notify


def test_r6_r7_r8_enqueue_once_then_once_more():
    now = POST - 55 * MIN
    v = _one(_ev(), now)
    assert v.action.kind == "enqueue" and v.action.origin == "daily_bulk"
    key = f"{SAT}/{RID}"
    first = {key: [{"job_id": "a", "reused": False, "at": now.isoformat()}]}
    assert _one(_ev(), now + 10 * MIN, enqueued=first).reason == "retry_wait"
    v = _one(_ev(), now + 31 * MIN, enqueued=first)
    assert v.reason == "to_enqueue_again" and v.action is not None
    two = {key: first[key] * 2}
    assert _one(_ev(), now + 40 * MIN, enqueued=two).reason == "retry_exhausted"


def test_post_time_unknown_and_switch():
    v = race_refresh(ev(SAT, {RID: None}), dc(SAT, {RID}), ctx(POST))[0]
    assert v.reason == "post_time_unknown"
    v = race_refresh(_ev(), dc(SAT, {RID}), ctx(POST, pol=policy(race_refresh=False)))[0]
    assert v.state == "disabled"
