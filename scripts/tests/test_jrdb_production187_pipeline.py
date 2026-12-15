"""B50 morning orchestration uses fake suppliers and never backfills a seal."""

import datetime as dt

from scripts.jrdb_morning184 import pipeline as P, scheduler as S
from scripts.tests import test_jrdb_morning184_pipeline as F
from scripts.tests.test_jrdb_morning184_pipeline import (
    BEFORE,
    DAY,
    FakeBackend,
)

context = F.context


class BlendBackend(FakeBackend):
    def __init__(self, *, missing=False, terminal=False):
        super().__init__()
        self.past_missing = missing
        self.past_terminal = terminal
        self.blend_ready = False

    def past(self, settings, day, out, clock):
        self.calls.append("past")
        self.blend_ready = not (self.past_missing or self.past_terminal)
        return {
            "status": "READY_B50_INPUTS" if self.blend_ready else "NOT_READY",
            "requests_sent": 1,
            "retryable": self.past_missing and not self.past_terminal,
            "terminal_refusal": self.past_terminal,
            "reasons": ["PAST_SOURCE_NOT_AVAILABLE"] if not self.blend_ready else [],
        }

    def verify(self, settings, day, clock):
        result = super().verify(settings, day, clock)
        if result["head"] == "win112" and self.blend_ready:
            result.update(status="READY_B50", head="winB50")
        return result


def test_b50_past_follows_both_morning_seals_and_is_not_a_prediction(context):
    settings, clock = context
    settings["b50_enabled"] = True
    backend = BlendBackend()
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert backend.calls[-3:] == ["t1", "past", "verify"]
    assert result["status"] == "READY_B50" and result["actual_prediction"] is False
    assert (
        result["requests_sent_this_attempt"] == 6 and result["past_requests_sent_this_attempt"] == 1
    )


def test_missing_formal_past_keeps112_and_retries_without_the_five_gets(context):
    settings, clock = context
    settings["b50_enabled"] = True
    backend = BlendBackend(missing=True)
    first = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert first["status"] == "READY_112" and first["retryable"]
    assert not S._capture_terminal(first)
    backend.past_missing = False
    clock.value = BEFORE + dt.timedelta(minutes=30)
    second = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert second["status"] == "READY_B50" and second["requests_sent_this_attempt"] == 1
    assert len([x for x in backend.calls if isinstance(x, tuple)]) == 1
    assert backend.writes == ["entries", "t2", "t1"]


def test_past_auth_refusal_preserves112_and_prevents_manual_redelivery(context):
    settings, clock = context
    settings["b50_enabled"] = True
    backend = BlendBackend(terminal=True)
    first = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert first["status"] == "READY_112" and first["terminal_refusal"]
    assert S._capture_terminal(first)
    second = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert second["status"] == "READY_112" and second["requests_sent_this_attempt"] == 0
    assert backend.calls.count("past") == 1


def test_after_nine_never_gets_past_even_with_b50_enabled(context):
    settings, clock = context
    settings["b50_enabled"] = True
    backend = BlendBackend(missing=True)
    P.run_morning(settings, DAY, clock=clock, backend=backend)
    before = list(backend.calls)
    clock.value = BEFORE.replace(hour=9, minute=0)
    result = P.run_morning(settings, DAY, clock=clock, backend=backend)
    assert backend.calls[len(before) :] == ["preflight", "verify"]
    assert result["status"] == "READY_112" and result["requests_sent_this_attempt"] == 0


def test_input_ready_cannot_claim_live_b50_before_verified_commit():
    state = {"morning_status": "READY_B50", "events": {}}
    assert S._daily_summary(state)["actual_liveB50_prediction_observed"] is False
    state["events"]["one"] = {
        "verified_committed": True,
        "observed_head": "winB50",
        "race_id": "202605050101",
    }
    value = S._daily_summary(state)
    assert value["actual_liveB50_prediction_observed"] is True
    assert value["actual_live112_prediction_observed"] is False
