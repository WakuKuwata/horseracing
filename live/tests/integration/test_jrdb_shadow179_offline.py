"""Independent, compressed-time twelve-day shadow acceptance; no real race waiting."""

from __future__ import annotations

import copy
import datetime as dt
import socket

import numpy as np
import pandas as pd
import pytest

from horseracing_live import jrdb_feature_shadow179 as shadow
from horseracing_training.jrdb_feature_cycle179.features import make_morning_freeze
from horseracing_training.jrdb_feature_cycle179.records import ContractError
from horseracing_training.jrdb_feature_cycle179.shadow_io import settle_records
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from tests._jrdb_shadow179_synth import base_rows, quote


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("offline shadow acceptance must not access the network")

    monkeypatch.setattr(socket.socket, "connect", deny)


def morning():
    return make_morning_freeze(
        base_rows(),
        pd.DataFrame(),
        day="2026-11-08",
        groups=["E1"],
        started_at="2026-11-07T23:59:00Z",
        completed_at="2026-11-08T00:00:01Z",
    )


def candidate(frozen):
    return {
        "candidate_id": "independent-offline",
        "schema_sha": frozen.schema_sha,
        "groups": ["E1"],
        "baseline_feature_contract_sha": "invented-base-contract",
        "formal_display_eligibility": False,
    }


def predict_once(q, *, clock, counters=None):
    frozen = morning()
    counters = counters if counters is not None else []

    def prediction(name, values):
        def call(rows):
            counters.append(name)
            if name == "candidate":
                assert "jrdb179_blinker_code" in rows
            return np.array(values)

        return call

    return shadow.evaluate_shadow_quote(
        quote=q,
        base_rows=base_rows(),
        addition=frozen,
        candidate=candidate(frozen),
        baseline_feature_contract_sha="invented-base-contract",
        predict_v5=prediction("v5", [0.6, 0.4]),
        predict_b179=prediction("b179", [0.55, 0.45]),
        predict_candidate=prediction("candidate", [0.65, 0.35]),
        clock=clock,
    )


def test_offline_predict_save_duplicate_and_handoff_keep_original_untouched(tmp_path):
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    original = quote()
    before = copy.deepcopy(original)
    counters = []
    record = predict_once(
        original, clock=lambda: dt.datetime(2026, 11, 8, 1, 57, 1, tzinfo=dt.UTC), counters=counters
    )
    assert record["eligible"]
    assert counters == ["v5", "b179", "candidate"]
    assert original == before
    path = shadow.save_shadow_record(store, record)
    first = path.read_bytes()
    assert shadow.save_shadow_record(store, record).read_bytes() == first
    altered = copy.deepcopy(record)
    altered["predictions"]["candidate"][0]["p_raw"] = 0.1
    with pytest.raises(ContractError, match="differs"):
        shadow.save_shadow_record(store, altered)
    assert path.read_bytes() == first

    dates = [(dt.date(2026, 11, 8) + dt.timedelta(days=i)).isoformat() for i in range(12)]
    frozen_candidate = shadow.register_horizon(
        candidate(morning()), dates, registered_at="2026-11-07T00:00:00Z"
    )
    handoff = shadow.handoff_payload(frozen_candidate, [record], now="2026-11-20T00:00:00Z")
    assert handoff["formal_display_eligibility"] is False
    assert handoff["horizon"]["status"] == "HORIZON_ENDED"
    assert len(handoff["horizon"]["days"]) == 12
    assert sum(x["observed"] for x in handoff["horizon"]["days"].values()) == 1
    assert handoff["compatibility_gaps"]


def test_twelve_scheduled_missing_days_are_retained_without_invented_predictions():
    dates = [(dt.date(2026, 11, 8) + dt.timedelta(days=i)).isoformat() for i in range(12)]
    frozen_candidate = shadow.register_horizon(
        candidate(morning()), dates, registered_at="2026-11-07T00:00:00Z"
    )
    report = shadow.horizon_report(frozen_candidate, [], now="2026-11-20T00:00:00Z")
    assert list(report["days"]) == dates
    assert all(x == {"observed": 0, "eligible": 0} for x in report["days"].values())
    assert report["formal_display_eligibility"] is False
    with pytest.raises(ContractError, match="outside"):
        shadow.horizon_report(
            frozen_candidate, [{"race_date": "2026-11-21"}], now="2026-11-22T00:00:00Z"
        )


def test_completion_after_deadline_is_refused_even_if_prediction_started_in_time():
    times = iter(
        [
            dt.datetime(2026, 11, 8, 1, 57, 29, tzinfo=dt.UTC),
            dt.datetime(2026, 11, 8, 1, 57, 31, tzinfo=dt.UTC),
        ]
    )
    record = predict_once(quote(), clock=lambda: next(times))
    assert not record["eligible"] and record["reason"] == "LATE_PREDICTION"


def test_observer_restart_reuses_saved_record_without_reprediction(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    q = quote()
    record = predict_once(q, clock=lambda: dt.datetime(2026, 11, 8, 1, 57, 1, tzinfo=dt.UTC))
    shadow.save_shadow_record(store, record)
    dates = [(dt.date(2026, 11, 8) + dt.timedelta(days=i)).isoformat() for i in range(12)]
    frozen_candidate = shadow.register_horizon(
        candidate(morning()), dates, registered_at="2026-11-07T00:00:00Z"
    )
    monkeypatch.setattr(shadow, "load_quote_snapshots", lambda engine, day: [q])
    now = [dt.datetime(2026, 11, 8, 1, 57, 2, tzinfo=dt.UTC)]

    def advance(_seconds):
        now[0] = dt.datetime(2026, 11, 8, 10, tzinfo=dt.UTC)

    def never_repredict(_quote):
        pytest.fail("an already saved decision must not be inferred again after restart")

    report = shadow.shadow_watch(
        engine=None,
        day="2026-11-08",
        candidate=frozen_candidate,
        store=store,
        evaluate=never_repredict,
        clock=lambda: now[0],
        sleep=advance,
    )
    assert report["observed_quotes"] == 1
    assert report["records"] == 0


def settlement_case(*, dead_heat=False, missing_payout=False, cancelled=False, days=1):
    dates = [(dt.date(2026, 11, 8) + dt.timedelta(days=i)).isoformat() for i in range(12)]
    frozen = shadow.register_horizon(
        candidate(morning()), dates, registered_at="2026-11-07T00:00:00Z"
    )
    original = quote()
    template = predict_once(
        original, clock=lambda: dt.datetime(2026, 11, 8, 1, 57, 1, tzinfo=dt.UTC)
    )
    records, results = [], []
    for i, day in enumerate(dates[:days]):
        record = copy.deepcopy(template)
        record.update(race_id=f"20260505{i + 1:04d}", race_date=day)
        records.append(record)
        for number in (1, 2):
            winner = number == 1 or dead_heat
            results.append(
                {
                    "race_id": record["race_id"],
                    "horse_id": f"202110000{number}",
                    "horse_number": number,
                    "entry_status": "started",
                    "finish_order": 1 if winner else 2,
                    "result_status": "finished",
                    "official_payout_yen": None
                    if missing_payout and number == 2
                    else 150
                    if winner
                    else None,
                }
            )
        if cancelled:
            results.append(
                {
                    "race_id": record["race_id"],
                    "horse_id": "2021100003",
                    "horse_number": 3,
                    "entry_status": "cancelled",
                    "finish_order": None,
                    "result_status": None,
                    "official_payout_yen": None,
                }
            )
    return frozen, records, pd.DataFrame(results), original


@pytest.mark.parametrize("missing_payout", [False, True])
def test_official_dead_heat_payout_is_required_without_rebuilding_quote(tmp_path, missing_payout):
    frozen, records, results, original = settlement_case(
        dead_heat=True, missing_payout=missing_payout
    )
    before = copy.deepcopy(original)
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    report = settle_records(frozen, records, results, store=store, now="2026-11-20T00:00:00Z")
    assert report["quality"]["candidate"]["n_races"] == 1
    assert report["quality"]["candidate"]["n_nll_races"] == 0
    assert report["economics"]["candidate"]["n_bets"] == (0 if missing_payout else 1)
    assert report["economics"]["candidate"]["payout"] == (0 if missing_payout else 150)
    assert (
        report["missing_settlement_days"] == frozen["horizon_dates"][0 if missing_payout else 1 :]
    )
    assert original == before
    assert records[0]["predictions"]["candidate"][0]["odds"] == 2
    assert report["formal_display_eligibility"] is False


def test_cancelled_horse_does_not_hide_complete_started_results(tmp_path):
    frozen, records, results, _ = settlement_case(cancelled=True)
    report = settle_records(
        frozen,
        records,
        results,
        store=ArtifactStore(tmp_path / "research", owner_root=tmp_path),
        now="2026-11-20T00:00:00Z",
    )
    assert report["quality"]["candidate"]["n_races"] == 1
    assert report["quality"]["candidate"]["n_nll_races"] == 1
    assert report["economics"]["candidate"]["n_bets"] == 1


def test_twelve_date_settlement_handoff_retains_evidence_and_remains_research_only(tmp_path):
    frozen, records, results, _ = settlement_case(days=12)
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    for record in records:
        shadow.save_shadow_record(store, record)
    snapshots = {str(path): path.read_bytes() for path in store.path("shadow").rglob("*.json")}
    report = settle_records(frozen, records, results, store=store, now="2026-11-20T00:00:00Z")
    assert report["status"] == "INSUFFICIENT"  # Twelve races are below the frozen 300-bet minimum.
    assert report["funnel"]["eligible_prediction_races"] == 12
    assert report["economics"]["candidate"]["stake"] == 1200
    assert report["economics"]["candidate"]["payout"] == 1800
    assert report["missing_settlement_days"] == []
    for comparison in report["comparisons"].values():
        assert comparison["economic"]["scheduled_days"] == frozen["horizon_dates"]
        assert comparison["economic"]["profit_difference_ci"] is not None
        if comparison["economic"]["control"]["stake"]:
            assert comparison["economic"]["roi_difference_ci"] is not None
        else:
            assert comparison["economic"]["roi_difference_ci"] is None
    handoff = shadow.handoff_payload(frozen, records, settlement=report, now="2026-11-20T00:00:00Z")
    assert handoff["settlement"]["snapshot_sha"] == report["snapshot_sha"]
    assert len(handoff["horizon"]["days"]) == 12
    assert handoff["formal_display_eligibility"] is False
    assert snapshots == {
        str(path): path.read_bytes() for path in store.path("shadow").rglob("*.json")
    }
