"""180 T027: the common rows C2/C3/C5/C6 and the attempt bookkeeping (contracts/stages.md)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot.actions import ActionResult
from horseracing_ops.autopilot.stages import Action, classify, common, record_attempt

from .autopilot_fixtures import SAT, ctx, policy, t

KEY = f"{SAT.isoformat()}/entries"


def test_switches():
    assert common("entries", SAT, ctx(t(SAT, 9), pol=policy(enabled=False))).state == "disabled"
    assert common("entries", SAT, ctx(t(SAT, 9), pol=policy(paused=True))).state == "disabled"
    v = common("entries", SAT, ctx(t(SAT, 9), pol=policy(entries=False)))
    assert v.state == "disabled" and v.reason == "switched_off"
    assert common("entries", SAT, ctx(t(SAT, 9))) is None


def test_refused_waits_for_a_configuration_change():
    att = {KEY: {"outcome": "refused", "config_fingerprint": [["p", 1]],
                 "last_at": t(SAT, 8).isoformat()}}
    v = common("entries", SAT, ctx(t(SAT, 12), attempts=att))
    assert v.state == "blocked" and v.reason == "config_refused" and v.notify
    assert common("entries", SAT, ctx(t(SAT, 12), attempts=att, fingerprint=[["p", 2]])) is None


def test_throttle_after_waiting_or_failed_only():
    last = t(SAT, 9)
    for outcome, reason in (("waiting", "not_published"), ("failed", None)):
        att = {KEY: {"outcome": outcome, "reason_code": reason, "last_at": last.isoformat()}}
        v = common("entries", SAT, ctx(last + datetime.timedelta(minutes=10), attempts=att))
        assert v.state == "waiting" and v.reason == (reason or "throttled")
        assert common("entries", SAT, ctx(last + datetime.timedelta(minutes=21),
                                          attempts=att)) is None
    att = {KEY: {"outcome": "progress", "last_at": last.isoformat()}}
    assert common("entries", SAT, ctx(last + datetime.timedelta(minutes=1), attempts=att)) is None


def test_three_failures_notify():
    att = {KEY: {"outcome": "failed", "consecutive_failures": 3, "last_at": t(SAT, 9).isoformat()}}
    c = ctx(t(SAT, 9, 5), attempts=att)
    v = common("entries", SAT, c)
    assert v.reason == "run_failing" and not v.notify  # the notice comes from failing_verdicts
    from horseracing_ops.autopilot.stages import failing_verdicts

    assert [f.reason for f in failing_verdicts(c) if f.notify] == ["run_failing"]


def _r(**kw):
    base = dict(argv=("jrdb_ops.sh", "fetch"), exit_code=0, elapsed_s=1.0)
    base.update(kw)
    return ActionResult(**base)


def test_classify_reads_reason_codes_not_only_exit_codes():
    assert classify(_r(reason_codes=["not_published"])) == "waiting"  # 404 is exit 0
    assert classify(_r(exit_code=1, reason_codes=["refused_auth"])) == "refused"  # 401 is exit 1
    assert classify(_r(exit_code=1, reason_codes=["refused_rate"])) == "refused"
    assert classify(_r(exit_code=2)) == "refused"
    assert classify(_r(exit_code=3)) == "waiting"
    assert classify(_r(exit_code=1)) == "failed"
    assert classify(_r(exit_code=None, timed_out=True)) == "failed"
    assert classify(_r(reason_codes=["fetched"])) == "progress"
    assert classify(_r(exit_code=None, refused="record_mode")) == "none"


def test_record_attempt_counts_failures_and_keeps_the_fingerprint_on_refusal():
    c = ctx(t(SAT, 9))
    a = Action("entries", SAT, "run", ("jrdb_ops.sh", "fetch"))
    record_attempt(c, a, _r(exit_code=1))
    record_attempt(c, a, _r(exit_code=1))
    assert c.attempts[KEY]["consecutive_failures"] == 2
    record_attempt(c, a, _r(exit_code=0, reason_codes=["fetched"]))
    assert c.attempts[KEY]["consecutive_failures"] == 0
    record_attempt(c, a, _r(exit_code=1, reason_codes=["refused_auth"]))
    assert c.attempts[KEY]["outcome"] == "refused"
    assert c.attempts[KEY]["config_fingerprint"] == [["p", 1]]
    record_attempt(c, a, _r(exit_code=3))
    assert c.attempts[KEY]["reason_code"] == "busy"
