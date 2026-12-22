import copy
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import jrdb_10am_training_capture as training


@pytest.fixture
def record(monkeypatch):
    monkeypatch.setattr(training.winner, "matrix", lambda left, right, columns: right[columns])
    monkeypatch.setattr(training.winner, "native_frame_sha", lambda frame: training.C.digest(frame.astype(float).to_dict("list")))
    frame = pd.DataFrame({"race_id": ["202605050805"] * 2, "horse_id": ["2023000001", "2023000002"],
                          "horse_number": [1, 2], "odds": [2.1, 3.2]})
    predicted = SimpleNamespace(frame=frame.assign(p_raw=[0.4, 0.3]))
    inputs = frame.assign(field_size=2.0)
    manifest = {"columns": ["field_size"], "baseline": {"base_annual_promotion_sha": "annual", "base_calibration_exponent": 1.045513}}
    audit = {"status": "PROCESSED", "features_sha": training.winner.native_frame_sha(inputs[["field_size"]]),
             "base_annual_promotion_sha": "annual", "base_calibration_exponent": 1.045513}
    base = {"status": "ANNUAL_INPUT_CAPTURED", "race_id": "202605050805", "race_date": "2026-11-29",
            "nominal_time": "2026-11-29T10:00:00+09:00", "scheduled_post_at": "2026-11-29T12:00:00+09:00",
            "recorded_at": "2026-11-29T10:10:00+09:00", "official_quote": {
                "official_at": "2026-11-29T09:59:00+09:00", "observed_at": "2026-11-29T01:02:00+00:00",
                "rows": [{"horse_id": row.horse_id, "horse_number": row.horse_number,
                          "values": {"entry_status": "started", "win_odds": row.odds}} for row in frame.itertuples()]}}
    return base, training.capture(predicted, inputs, manifest, audit, price_source=training.AROUND), manifest


def test_around_receipt_validates_display_observation_and_saved_times(record):
    base, payload, manifest = record
    rows = training.read_input({**base, **payload}, manifest)
    assert rows.year.tolist() == [2026, 2026]
    assert rows.current.tolist() == [0.4, 0.3]


@pytest.mark.parametrize("location,value", [
    ("official_at", "2026-11-29T10:03:00+09:00"),
    ("official_at", "2026-11-29T09:56:59+09:00"),
    ("observed_at", "2026-11-29T10:08:00+09:00"),
    ("recorded_at", "2026-11-29T10:30:00+09:00"),
    ("scheduled_post_at", "2026-11-29T10:09:00+09:00"),
    ("observed_at", "2026-11-29T10:02:00"),
])
def test_around_receipt_rejects_future_stale_late_and_naive_timestamps(record, location, value):
    base, payload, manifest = record
    altered = copy.deepcopy({**base, **payload})
    container = altered["official_quote"] if location in {"official_at", "observed_at"} else altered
    container[location] = value
    with pytest.raises(training.C.AutomationNotReady, match="TEN_AM_TRAINING_QUOTE_TIME_INVALID"):
        training.read_input(altered, manifest)


def test_existing_exact_receipt_still_reads(record):
    base, payload, manifest = record
    payload["annual_training_input"] = training.C.seal({**payload["annual_training_input"], "price_source": training.EXACT}, "input_sha")
    base["official_quote"]["official_at"] = base["nominal_time"]
    assert len(training.read_input({**base, **payload}, manifest)) == 2
    base["official_quote"]["official_at"] = "2026-11-29T09:59:00+09:00"
    with pytest.raises(training.C.AutomationNotReady, match="TEN_AM_TRAINING_QUOTE_TIME_INVALID"):
        training.read_input({**base, **payload}, manifest)


def test_price_must_match_whole_field(record):
    base, payload, manifest = record
    base["official_quote"]["rows"][0]["values"]["win_odds"] = 8.0
    with pytest.raises(training.C.AutomationNotReady, match="TEN_AM_TRAINING_OFFICIAL_PRICE_DIFFERS"):
        training.read_input({**base, **payload}, manifest)
