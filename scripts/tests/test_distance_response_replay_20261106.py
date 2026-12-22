"""Official replay teachers and exact prediction grouping; no new fit."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/distance_response_20261106/replay.py"
)
spec = importlib.util.spec_from_file_location(
    "test_distance_response_replay", SOURCE
)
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


def test_same_day_corrected_speed_observation_is_rejected_before_replay_model_load(monkeypatch, tmp_path):
    d = pd.DataFrame(
        {"race_id": ["r", "r"], "race_date": pd.to_datetime(["2026-10-31"] * 2),
         M.train.PROVENANCE_COLUMN: pd.to_datetime(["2026-10-31", None]),
         "payout_yen": [300.0, 0.0], "y_win": [1, 0]}
    )
    calls = []
    monkeypatch.setattr(M, "predict_model", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="strictly before"):
        M.score_frame(d, tmp_path)
    assert calls == []


def test_replay_preserves_old_full_columns_and_appends_only_four():
    old = pd.DataFrame(
        {
            "race_id": ["r"],
            "horse_id": ["a"],
            "variant_spdfig_count": [4.0],
            "old": [np.nan],
            "distance": [1600.],
        }
    )
    new = old.assign(**{c: [0.1] for c in M.train.CONDITION_EXTRA})
    new[M.train.PROVENANCE_COLUMN] = pd.to_datetime(["2025-01-01"])
    M.assert_preserved_input(new, old)
    with pytest.raises(AssertionError):
        M.assert_preserved_input(new.assign(variant_spdfig_count=5.0), old)
    with pytest.raises(ValueError, match="exactly"):
        M.assert_preserved_input(new.assign(unregistered=1), old)
    with pytest.raises(AssertionError):
        M.assert_preserved_input(new.assign(distance=1400.), old)


def test_replay_averages_three_raw_seed_vectors_before_normalization(
    monkeypatch, tmp_path
):
    frame = pd.DataFrame(
        {
            "race_id": ["r", "r"],
            "horse_id": ["a", "b"],
            "race_date": ["2026-10-31"] * 2,
            "horse_number": [1, 2],
            "odds": [3.0, 4.0],
            "payout_yen": [300.0, 0.0],
            "y_win": [1, 0],
            "complete_results": [False, False],
            "y_top2": [np.nan, np.nan],
            "y_top3": [np.nan, np.nan],
        }
    )
    vectors = [[0.8, 0.4], [0.1, 0.2], [0.3, 0.3]]
    calls = {arm: 0 for arm in M.metrics.ARMS}

    def predict(rows, folder, arm):
        k = calls[arm]
        calls[arm] += 1
        return np.array(vectors[k])

    monkeypatch.setattr(M, "predict_model", predict)
    result = M.score_frame(frame, tmp_path)
    expected = np.mean(np.array(vectors), axis=0)
    for arm in M.metrics.ARMS:
        np.testing.assert_array_equal(result[f"{arm}_p_raw"], expected)
        np.testing.assert_array_equal(
            result[f"{arm}_p"], M.metrics.normalize(expected, result.race_id)
        )
        assert calls[arm] == 3


@pytest.mark.parametrize("arm", ["control", "static", "variant"])
def test_replay_dispatches_exact_saved_feature_schema_and_fixed_rounds(
    monkeypatch, tmp_path, arm
):
    expected = M.train.NUM[arm] + M.train.base.CAT
    nums = M.train.NUM[arm]
    (tmp_path / "model.txt").write_text("fake-native-fixture")
    spec = {
        "features": nums,
        "cats": M.train.base.CAT,
        "objective": "binary",
        "feature_order": expected,
        "trained_for_year": 2026,
        "train_through": 2025,
        "training_cutoff": "2025-12-31",
        "cat_maps": {},
    }
    (tmp_path / "feature_spec.json").write_text(json.dumps(spec))
    (tmp_path / "receipt.json").write_text(
        json.dumps(
            {
                "hashes": {
                    n: M.sha(tmp_path / n) for n in ["model.txt", "feature_spec.json"]
                }
            }
        )
    )
    seen = []

    def design(frame, maps, numeric):
        seen.append(numeric)
        return np.zeros((len(frame), len(expected)))

    monkeypatch.setattr(M.train.models143, "design_matrix", design)

    class Booster:
        def __init__(self, **kwargs):
            self.rounds = 300

        def current_iteration(self):
            return self.rounds

        def num_trees(self):
            return self.rounds

        def feature_name(self):
            return expected

        def dump_model(self, **kwargs):
            return {"objective": "binary sigmoid:1"}

        def predict(self, matrix, **kwargs):
            assert kwargs == {"raw_score": True, "num_threads": 1}
            return np.array([0.0, np.log(3.0)])

    monkeypatch.setattr(M.lgb, "Booster", Booster)
    frame = pd.DataFrame({"race_id": ["r", "r"]})
    np.testing.assert_allclose(
        M.predict_model(frame, tmp_path, arm), [0.5, 0.75], atol=1e-15, rtol=0
    )
    assert seen == [nums]
    bad = Booster()
    bad.rounds = 299
    monkeypatch.setattr(M.lgb, "Booster", lambda **kwargs: bad)
    with pytest.raises(ValueError, match="native"):
        M.predict_model(frame, tmp_path, arm)
