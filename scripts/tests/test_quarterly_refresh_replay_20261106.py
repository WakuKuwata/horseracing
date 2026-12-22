"""Official settlement and unchanged-field replay guards; no models are trained."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/quarterly_refresh_20261106/replay.py"
spec = importlib.util.spec_from_file_location("quarterly_replay_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def frame():
    return pd.DataFrame({"race_id": ["r"]*3, "horse_id": ["a", "b", "c"],
        "horse_number": [1, 2, 3], "race_date": ["2026-10-04"]*3, "year": [2026]*3,
        "odds": [2., 4., 8.], "won": [False]*3, "y_win": [1, 0, 0],
        "payout_yen": [200., 0., 0.], "old": [-0., np.nan, 1.]})


def test_all_original_columns_and_extra_columns_are_exactly_preserved():
    old = frame()
    M.assert_preserved_input(old.copy(), old)
    with pytest.raises(AssertionError):
        M.assert_preserved_input(old.assign(new_feature=0), old)
    with pytest.raises(AssertionError):
        M.assert_preserved_input(old.assign(odds=[3., 4., 8.]), old)
    changed = old.copy()
    changed.loc[0, "old"] = 0.
    with pytest.raises(ValueError, match="bits"):
        M.assert_preserved_input(changed, old)


def test_official_ywin_is_used_instead_of_placeholder_won(monkeypatch, tmp_path):
    seen = []
    def predictor(cohort, data, out):
        seen.append((cohort, out))
        result = data.copy()
        for arm in M.metrics.ARMS:
            result[arm+"_p_raw"] = [.4, .2, .2]
            result[arm+"_p"] = [.5, .25, .25]
        return result
    monkeypatch.setattr(M.train, "predict_replay", predictor)
    original = frame()
    result = M.score_frame(original, tmp_path, "judged389")
    assert seen == [("judged389", tmp_path)]
    assert result.y_win.sum() == 1 and not result.won.any()
    pd.testing.assert_frame_equal(result[original.columns], original, check_exact=True)


@pytest.mark.parametrize("values", [[0, 1, 0], [1, 1, 0], [0, 0, 0]])
def test_wrong_teacher_rejected_before_native_inference(monkeypatch, tmp_path, values):
    monkeypatch.setattr(M.train, "predict_replay", lambda *args: pytest.fail("native called too early"))
    with pytest.raises(ValueError, match="Official payout"):
        M.score_frame(frame().assign(y_win=values), tmp_path, "judged389")


def test_invalid_normalized_fields_rejected(monkeypatch, tmp_path):
    def predictor(cohort, data, out):
        result = data.copy()
        for arm in M.metrics.ARMS:
            result[arm+"_p"] = [.6, .3, .3]
        return result
    monkeypatch.setattr(M.train, "predict_replay", predictor)
    with pytest.raises(ValueError, match="normalized"):
        M.score_frame(frame(), tmp_path, "nearpost21")


def test_replay_is_fixed_july_diagnostic_not_october_refresh():
    assert M.CONFIG["new_fits"] == 0 and M.CONFIG["new_features"] == 0
    assert "no October update" in M.CONFIG["model_snapshot"]
    assert M.CONFIG["primary_policy"] == "flat100"
