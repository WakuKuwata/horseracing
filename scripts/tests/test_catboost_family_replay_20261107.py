"""Official-teacher and cache-count guards for the two native families."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

PATH = Path(__file__).resolve().parents[1] / "roi_explore/catboost_family_20261107/replay.py"
spec = importlib.util.spec_from_file_location("catboost_family_replay_test", PATH)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def fields():
    return pd.DataFrame({"race_id": ["r"]*3, "horse_id": ["a", "b", "c"], "horse_number": [1, 2, 3],
        "race_date": ["2026-08-15"]*3, "year": [2026]*3, "field_size": [3]*3,
        "odds": [2., 3., 8.], "won": [False]*3, "y_win": [1, 0, 0],
        "y_top2": [1, 1, 0], "y_top3": [1, 1, 1], "complete_results": [True]*3,
        "payout_yen": [250., 0., 0.], "original_float": [-0., np.nan, 1.]})


def test_official_winner_teacher_accepted_with_placeholder_won():
    frame = fields()
    assert not frame.won.any()
    R.official_teacher(frame)


@pytest.mark.parametrize("change", ["winner", "negative", "nonfinite", "two_winners"])
def test_bad_official_teacher_rejected_before_native_calls(change, monkeypatch, tmp_path):
    frame = fields()
    if change == "winner":
        frame["y_win"] = [0, 1, 0]
    elif change == "negative":
        frame.loc[1, "payout_yen"] = -1.
    elif change == "nonfinite":
        frame.loc[1, "payout_yen"] = np.nan
    else:
        frame["payout_yen"], frame["y_win"] = [250., 100., 0.], [1, 1, 0]
    monkeypatch.setattr(R.train, "predict_native", lambda *a: pytest.fail("Native must not run"))
    with pytest.raises(ValueError, match="teacher"):
        R.score_frame(frame, tmp_path, "judged389")


def test_all_old_columns_dtypes_and_signed_zero_preserved():
    frame = fields()
    R.assert_preserved_input(frame.copy(), frame)
    with pytest.raises(ValueError, match="bits"):
        R.assert_preserved_input(frame.assign(original_float=[0., np.nan, 1.]), frame)
    with pytest.raises(AssertionError):
        R.assert_preserved_input(frame.assign(extra=1), frame)
    with pytest.raises(AssertionError):
        R.assert_preserved_input(frame.assign(year=2025), frame)


def test_three_arm_ensemble_uses_only_six_native_calls_and_saves_each_raw_cache(tmp_path, monkeypatch):
    calls = []
    def native(frame, folder, arm):
        calls.append((str(folder), arm))
        raw = np.array([-.5, -1., -2.]) if arm == "baseline" else np.array([-1., -.3, -1.5])
        return raw, expit(raw)
    monkeypatch.setattr(R.train, "predict_native", native)
    frame = fields()
    result = R.score_frame(frame, tmp_path, "judged389")
    assert len(calls) == 6 and {a for _, a in calls} == {"baseline", "catboost"}
    caches = list((tmp_path / "replay-predictions").rglob("*.parquet"))
    assert len(caches) == 6 and not any("hybrid" in p.parts for p in caches)
    for p in caches:
        cache = pd.read_parquet(p)
        pd.testing.assert_frame_equal(cache[R.train.models143.PRED_KEYS], frame[R.train.models143.PRED_KEYS], check_exact=True)
        np.testing.assert_array_equal(cache.p, expit(cache.raw_score.to_numpy()))
    expected = .5 * (result.catboost_p_raw.to_numpy() + result.baseline_p_raw.to_numpy())
    np.testing.assert_array_equal(result.hybrid_p_raw, expected)
    pd.testing.assert_frame_equal(result[frame.columns], frame, check_exact=True)
    R.metrics.validate(result)


def test_invalid_replay_cohort_rejected_before_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(R.train, "predict_native", lambda *a: pytest.fail("Native must not run"))
    with pytest.raises(ValueError, match="Unregistered"):
        R.score_frame(fields(), tmp_path, "unregistered")


def test_incomplete_field_rejected_before_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(R.train, "predict_native", lambda *a: pytest.fail("Native must not run"))
    with pytest.raises(ValueError, match="incomplete"):
        R.score_frame(fields().iloc[:2], tmp_path, "judged389")
