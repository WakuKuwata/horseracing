"""Official replay teachers and exact prediction grouping; no new fit."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1] / "roi_explore/track_variant_20261104/replay.py"
)
spec = importlib.util.spec_from_file_location("test_track_variant_replay", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_official_payout_teachers_ignore_placeholder_won(monkeypatch, tmp_path):
    d = pd.DataFrame(
        {
            "race_id": ["r", "r"],
            "horse_id": ["a", "b"],
            "race_date": ["2026-10-31"] * 2,
            "horse_number": [1, 2],
            "odds": [3.0, 4.0],
            "payout_yen": [300.0, 0.0],
            "y_win": [1, 0],
            "won": [False, False],
            "complete_results": [False, False],
            "y_top2": [np.nan, np.nan],
            "y_top3": [np.nan, np.nan],
        }
    )
    monkeypatch.setattr(
        M,
        "predict_model",
        lambda frame, folder, arm: (
            np.array([0.2, 0.3]) if arm == "variant" else np.array([0.3, 0.3])
        ),
    )
    out = M.score_frame(d, tmp_path)
    np.testing.assert_array_equal(out.won, [False, False])
    np.testing.assert_allclose(out.variant_p, [0.4, 0.6])
    np.testing.assert_allclose(out.control_p, [0.5, 0.5])
    np.testing.assert_allclose(out.static_p, [0.5, 0.5])
    assert M.metrics.quality(out, out.variant_p)["implied_top2_logloss"] is None


def test_mismatched_official_winner_fails_before_model_load(tmp_path):
    d = pd.DataFrame(
        {"race_id": ["r", "r"], "payout_yen": [0.0, 300.0], "y_win": [1, 0]}
    )
    with pytest.raises(ValueError, match="Official payout"):
        M.score_frame(d, tmp_path)
