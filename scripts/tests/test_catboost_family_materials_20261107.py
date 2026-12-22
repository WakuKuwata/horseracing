"""Shared input semantics, target-free tokens and prior-only weight selection."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

P = Path(__file__).resolve().parents[1] / "roi_explore/catboost_family_20261107/materials.py"
spec = importlib.util.spec_from_file_location("catboost_materials_test", P)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def frame():
    f = pd.DataFrame({c: [-0., 2., 3., 4.] for c in M.NUM})
    for c in M.CAT:
        f[c] = ["known", None, "known", "future"]
    f["race_id"], f["horse_id"] = ["r1", "r1", "r2", "r2"], ["a", "b", "c", "d"]
    f["race_date"], f["year"] = ["2019-01-01"] * 2 + ["2025-01-01"] * 2, [2019, 2019, 2025, 2025]
    f["odds"], f["won"] = [3., 4., 5., 6.], [True, False, False, True]
    return f


def test_numeric_bits_kept_and_category_tokens_use_training_vocabulary_only():
    f = frame()
    maps = {c: {"known": 0} for c in M.CAT}
    x = M.catboost_matrix(f, maps)
    assert x.columns.tolist() == M.FEATURES and len(M.FEATURES) == 84
    assert x[M.NUM].to_numpy(np.float32).tobytes() == f[M.NUM].to_numpy(np.float32).tobytes()
    for c in M.CAT:
        assert x[c].tolist() == ["C0", "M", "C0", "M"]
    pd.testing.assert_frame_equal(x, M.catboost_matrix(f.assign(won=False, y_win=-999), maps), check_exact=True)


def test_unknown_categories_share_missing_token_without_revealing_raw_value():
    f = frame()
    maps = {c: {"known": 0, "M": 1} for c in M.CAT}
    x = M.catboost_matrix(f, maps)
    changed = f.copy()
    for c in M.CAT:
        changed.loc[3, c] = "other unseen"
    pd.testing.assert_frame_equal(x, M.catboost_matrix(changed, maps), check_exact=True)
    for c in M.CAT:
        assert M.catboost_matrix(f.assign(**{c: "M"}), maps)[c].eq("C1").all()


def test_onehot_cardinality_cap_and_infinite_numeric_fail_closed():
    f = frame()
    maps = {c: {"known": 0} for c in M.CAT}
    too_many = dict(maps)
    too_many[M.CAT[0]] = {str(i): i for i in range(255)}
    with pytest.raises(ValueError, match="255"):
        M.catboost_matrix(f, too_many)
    with pytest.raises(ValueError, match="Infinite"):
        M.catboost_matrix(f.assign(distance=np.inf), maps)


def test_future_rows_labels_categories_and_bad_unrelated_oof_cannot_change_past_inputs():
    f = frame()
    before = M.train_slice(f, 2020)
    changed = f.copy()
    changed.loc[2:, "won"] = False
    for c in M.CAT:
        changed.loc[2:, c] = "newfuture"
    after = M.train_slice(changed, 2020)
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    maps = M.base.category_maps(before)
    assert maps == M.base.category_maps(after)
    pd.testing.assert_frame_equal(M.catboost_matrix(before, maps), M.catboost_matrix(after, maps), check_exact=True)
    oof = pd.DataFrame({"race_id": ["r1", "r1"], "horse_id": ["a", "b"], "p_oof": [.4, .3], "oof_train_through": [2018, 2018]})
    bad_future = pd.DataFrame({"race_id": ["future"] * 2, "horse_id": ["x"] * 2,
        "p_oof": [np.inf, -99.], "oof_train_through": [9999, 9999]})
    a, ai = M.select_weights(before, oof)
    b, bi = M.select_weights(after, pd.concat([oof, bad_future], ignore_index=True))
    assert a.tobytes() == b.tobytes() and ai == bi
    with pytest.raises(ValueError):
        M.select_weights(before, oof.assign(oof_train_through=2019))


def test_calendar_cutoff_retains_original_order_and_unknown_year_rejected():
    f = frame().iloc[::-1].reset_index(drop=True)
    t = M.train_slice(f, 2020)
    assert t.horse_id.tolist() == ["b", "a"]
    with pytest.raises(ValueError):
        M.train_slice(f, 2027)
    with pytest.raises(ValueError):
        M.train_slice(f.assign(race_date=None), 2020)


def test_native_runtime_is_isolated_and_original_environment_unchanged():
    r = M.runtime()
    assert r["catboost"] == "1.2.10" and r["base_distributions_unchanged"]
    assert Path(r["catboost_native_path"]).is_relative_to(M.RUNTIME)
    assert M.CB_PARAMS["one_hot_max_size"] == 255 and M.CB_PARAMS["boosting_type"] == "Plain"
