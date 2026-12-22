"""No-fit checks for fixed preweight replay and fail-closed saved inputs."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/first3f_mixture_increment_20261103/infer.py"
spec = importlib.util.spec_from_file_location("test_mixture136_inference", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def frames():
    rows = pd.DataFrame({"race_id": ["r", "r"], "horse_id": ["b", "a"],
                         "race_date": ["2026-01-01"]*2, "weight": [450., 470.],
                         "weight_diff": [2., -3.], "carried_weight_ratio": [.12, .11],
                         "prev_weight": [448., 473.], "asof_rel_first3f_avg": [np.nan, .1],
                         "category": pd.Categorical(["x", "y"], categories=["x", "y", "z"])})
    template = pd.DataFrame({"race_id": ["r", "r"], "horse_id": ["a", "b"],
                             "race_date": ["2026-01-01"]*2, "y_win": [1, 0],
                             "eligible": [True, True], "complete_results": [True, True],
                             **{k: [.5, .5] for k in M.PROBABILITY_COLUMNS}})
    return rows, template


def test_masks_only_three_current_weight_columns():
    original, _ = frames()
    before = original.copy(deep=True)
    result = M.preweight(original)
    assert result[list(M.WEIGHT_MASK_COLUMNS)].isna().all().all()
    pd.testing.assert_frame_equal(original, before)
    pd.testing.assert_series_equal(original.prev_weight, result.prev_weight)
    pd.testing.assert_series_equal(original.asof_rel_first3f_avg, result.asof_rel_first3f_avg)
    pd.testing.assert_series_equal(original.category, result.category)


def test_missing_weight_column_rejected():
    rows, _ = frames()
    with pytest.raises(ValueError, match="Missing registered"):
        M.preweight(rows.drop(columns="weight"))


def test_projection_retains_started_order_metadata_and_teachers(monkeypatch):
    rows, template = frames()
    old = template.copy(deep=True)

    def fake(model, context, data):
        assert [h.horse_id for h in context.started_horses] == ["a", "b"]
        assert data.horse_id.tolist() == ["a", "b"]
        assert data.category.dtype == rows.category.dtype
        return np.array([.2, .8]), np.array([.3, .7]), np.array([[.3, 1., 1.], [.7, 1., 1.]])

    monkeypatch.setattr(M.S, "predict_loaded", fake)
    result = M.predict_frame(None, rows, template)
    np.testing.assert_array_equal(result.p_win, [.3, .7])
    pd.testing.assert_frame_equal(result.drop(columns=M.PROBABILITY_COLUMNS), old.drop(columns=M.PROBABILITY_COLUMNS))
    pd.testing.assert_frame_equal(template, old)


@pytest.mark.parametrize("fault", ["duplicate", "missing", "date"])
def test_field_or_date_mismatch_rejected(fault):
    rows, template = frames()
    if fault == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]], ignore_index=True)
    elif fault == "missing":
        rows = rows.iloc[:1]
    else:
        rows.loc[0, "race_date"] = "2026-01-02"
    with pytest.raises(ValueError):
        M.predict_frame(None, rows, template)


def test_cache_requires_bit_exact_all_three_heads():
    _, template = frames()
    template.loc[:, ["p_win", "p_top2", "p_top3"]] = [[.3, 1., 1.], [.7, 1., 1.]]
    cache = {"r": {"a": (.3, 1., 1.), "b": (.7, 1., 1.)}}
    assert M.compare_cached(template, cache)["maximum_difference"] == 0
    cache["r"]["b"] = (np.nextafter(.7, 1.), 1., 1.)
    with pytest.raises(AssertionError):
        M.compare_cached(template, cache)


def test_cache_missing_field_cannot_shrink_population():
    _, template = frames()
    with pytest.raises(ValueError, match="started field"):
        M.compare_cached(template, {"r": {"a": (.3, 1., 1.)}})


def test_hash_guard_before_use(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("fixed")
    with pytest.raises(ValueError):
        M.check_hashes({str(path): M.sha(path)})
    with pytest.raises(ValueError):
        M.run(tmp_path, 3)


def test_manifest_lists_no_training_entrypoint():
    assert M.INFERENCE_CONFIG["new_fits"] == 0
    paths = M.source_paths()
    assert SOURCE in paths
    assert M.HELPERS / "serialize.py" in paths
    assert M.HELPERS / "dependencies.py" in paths
    assert len(M.input_paths()) > 42
    assert len([p for p in M.input_paths() if p.name == "model.txt"]) == 42
