"""Regression checks for isolated T90 routing and same-field scoring."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts import jrdb_clock_residual_forward as F
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_morning184 import pipeline, scheduler


@pytest.mark.parametrize("payout", [False, True])
def test_native_scheduler_wraps_only_the_t90_runtime(tmp_path, monkeypatch, payout):
    from scripts import jrdb_expected_payout_forward as early_payout
    from scripts.source_exclusive180.service import RuntimeBackend

    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(F, "registered_for", lambda _: True)
    monkeypatch.setattr(F.annual, "registered_for", lambda _: True)
    monkeypatch.setattr(F.floor, "registered_for", lambda _: True)
    monkeypatch.setattr(early_payout, "registered_for", lambda _: payout)
    used = []

    def run_native(*args, backend, **kwargs):
        used.append(backend)
        return {"status": "TEST_NO_COMMIT"}

    monkeypatch.setattr(pipeline, "run_service_native", run_native)
    day = dt.date(2026, 11, 28)
    race = "202605050701"
    backend = scheduler.NativeBackend()
    for offset in (90, 15, 5):
        backend.race({}, day, race, action="quote", event_key=f"prediction-{race}-abcdef0123-{offset}",
                     clock=lambda: dt.datetime(2026, 11, 28, 1, tzinfo=dt.UTC))
    assert type(used[0]) is (F.ClockPayoutRuntime if payout else F.ClockRuntime)
    assert used[0].capture_clr is True
    near_post = early_payout.PayoutRuntime if payout else RuntimeBackend
    assert type(used[1]) is near_post and isinstance(used[2], near_post)
    assert isinstance(used[2], scheduler.FiveMinuteCapture)
    assert [item.wait_for_capture for item in used] == [False, False, True]


def test_five_minute_hold_stops_before_verified_post():
    from scripts.source_exclusive180.service import ServiceNotReady

    post = dt.datetime(2026, 11, 28, 1, tzinfo=dt.UTC)
    samples = iter([post - dt.timedelta(seconds=46), post - dt.timedelta(seconds=45)])

    class Waiting:
        clock = staticmethod(lambda: next(samples))

        def race_boundary(self, *args):
            return post

        def collect(self):
            assert self.clock() < post
            self.clock()
            pytest.fail("A request would be dispatched after the quote deadline")

    class Backend(scheduler.FiveMinuteCapture, Waiting):
        pass

    backend = Backend()
    original = backend.clock
    backend.race_boundary(None, None, None, None)
    with pytest.raises(ServiceNotReady, match="NATIVE_PREDICTION_OUTSIDE_RACE_WINDOW"):
        backend.collect()
    assert backend.clock is original


def test_clock_maps_jra_dirt_without_changing_the_annual_inputs():
    rows = pd.DataFrame({"race_id": ["202605050701"] * 2, "track_type": ["ダート"] * 2})
    declared = {"native_rows": [{"race_id": rows.race_id.iloc[0], "track_type": "ダ"}]}
    assert F.clock_rows(rows, declared).track_type.tolist() == ["ダ", "ダ"]
    assert rows.track_type.tolist() == ["ダート", "ダート"]
    declared["native_rows"][0]["track_type"] = "障"
    with pytest.raises(C.AutomationNotReady, match="CLOCK_NON_FLAT_RACE"):
        F.clock_rows(rows, declared)


def test_results_use_same_starters_and_report_three_paired_comparisons():
    rows = pd.DataFrame({
        "race_id": ["202605050701"] * 2,
        "horse_id": ["2024100001", "2024100002"],
        "horse_number": [1, 2], "odds": [2.0, 4.0],
        "current": [0.5, 0.5], "annual15": [0.6, 0.4], "annual15_clock": [0.7, 0.3],
    })
    pair = {"paired": rows.to_dict("records"), "race_date": "2026-11-28",
            "race_class": "maiden", "track_type": "芝"}
    labels = rows[["horse_id", "horse_number"]].assign(result_status="finished", finish_order=[1, 2])
    scored = F.frame_with_result(pair, {"labels": labels.iloc[::-1].to_dict("records")})
    metrics = F.aggregate(scored, F.annual.FORWARD_GATE)
    assert metrics["clock_vs_annual15"]["delta_nll"] == pytest.approx(np.log(0.6 / 0.7))
    assert metrics["clock_vs_current"]["delta_nll"] == pytest.approx(np.log(0.5 / 0.7))
    assert metrics["annual15_vs_current"]["delta_nll"] == pytest.approx(np.log(0.5 / 0.6))
    assert metrics["clock_vs_annual15"]["ci_high"] is None
    assert F.favorite_quality(scored)["annual15_clock"]["brier"] == pytest.approx(0.09)
    with pytest.raises(C.AutomationNotReady, match="CLOCK_OFFICIAL_STARTERS_CHANGED"):
        F.frame_with_result(pair, {"labels": labels.iloc[:1].to_dict("records")})
