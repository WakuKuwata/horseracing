"""No-fit recipe and fixed ensemble order checks for the track correction screen."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_20261104/run.py"
spec = importlib.util.spec_from_file_location("test_track_variant_run", SOURCE)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_exact_77_static84_variant84_contract_and_fixed_recipe():
    assert len(M.base.FEATURES) == 77
    assert {a: len(v) for a, v in M.FEATURES.items()} == {"variant": 84}
    assert M.NUM["variant"] == M.base.NUM + M.VARIANT_EXTRA
    assert set(M.VARIANT_EXTRA).isdisjoint(M.STATIC_EXTRA)
    assert all(v[-len(M.base.CAT) :] == M.base.CAT for v in M.FEATURES.values())
    assert M.CONFIG["seeds"] == [1, 2, 3] and M.CONFIG["new_fits"] == 24
    assert M.CONFIG["rounds"] == 300
    assert M.CONFIG["execution_order"] == list(range(2026, 2018, -1))


def test_average_raw_before_race_normalization_has_distinct_contract():
    probabilities = np.array([[0.8, 0.4], [0.1, 0.2], [0.3, 0.3]])
    actual = M.metrics.normalize(probabilities.mean(axis=0), ["r", "r"])
    wrong = np.stack([M.metrics.normalize(p, ["r", "r"]) for p in probabilities]).mean(
        axis=0
    )
    assert not np.allclose(actual, wrong)
    assert actual.sum() == pytest.approx(1.0)


def test_original_stock_native_and_no_query_optin(monkeypatch):
    M.assert_native()
    monkeypatch.setenv("HORSERACING_QUERY_BAGGING_LIB", "forbidden")
    with pytest.raises(ValueError, match="original installed"):
        M.assert_native()


def test_paths_bind_all48_control_models_and_raw_weights():
    paths = M.input_paths()
    assert M.ROWS in paths and M.WEIGHTS in paths
    assert len([p for p in paths if p.name == "model.txt"]) == 48
    assert (
        M.control_dir(1, 2026)
        .as_posix()
        .endswith("seed_01/year_2026/weighted_baseline")
    )
