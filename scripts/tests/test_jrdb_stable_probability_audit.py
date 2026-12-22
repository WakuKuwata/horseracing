import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_archive200 import stable_probability_audit as audit


def test_calibration_gap_uses_present_labels_and_probabilities_only():
    rows = pd.DataFrame(
        {
            "race_date": ["2024-01-06"] * 4,
            "race_id": ["A", "A", "B", "C"],
            "win_p": [0.6, 0.3, 0.9, np.nan],
            "win_y": [1, 0, np.nan, 1],
            "market_win_p": [0.2, 0.2, 0.4, 0.5],
        }
    )
    result = audit._calibration(rows, "win")
    assert result["horses"] == 2
    assert result["races"] == 1
    assert result["expected_hits"] == pytest.approx(0.9)
    assert result["actual_hits"] == 1
    assert result["actual_minus_predicted"] == pytest.approx(0.05)
    assert result["brier"] == pytest.approx(0.125)
    assert result["market_benchmark_expected_hits"] == 0.4
    assert result["day_bootstrap95_gap"] is None


def test_place_audit_uses_hjc_payout_depth_and_keeps_unknowns_out():
    frame = pd.DataFrame(
        {
            "race_date": ["2024-01-06"] * 7,
            "race_id": ["A"] * 3 + ["B"] * 3 + ["C"],
            "horse_id": [str(i) for i in range(7)],
            "horse_number": [1, 2, 3, 1, 2, 3, 1],
            "win_probability": [0.2] * 7,
            "win": [False] * 7,
            "top2_probability": [0.4] * 7,
            "top2": [False] * 7,
            "top3_probability": [0.7] * 7,
            "place": [True, True, False, True, True, True, False],
            "place_training_eligible": [True] * 6 + [False],
        }
    )
    result = audit._cohort_frame(frame)
    assert result.place_p.head(6).tolist() == [0.4, 0.4, 0.4, 0.7, 0.7, 0.7]
    assert pd.isna(result.iloc[-1].place_y)
