"""Source protection and generated146-column reuse profiles; no native fitting."""

import copy

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_confirm196 import inputs as I


def rows(day, rid):
    f = pd.DataFrame({c: [0.0, 1.0] for c in I.C.NUMERIC})
    for c in I.C.CATEGORICAL:
        f[c] = pd.array(["known", None], dtype="string")
    f["race_id"] = rid
    f["horse_id"] = ["2023000001", "2023000002"]
    f["horse_number"] = [1, 2]
    f["race_date"] = pd.array([day] * 2, dtype="string")
    f["won"] = [True, False]
    f["finish_order"] = [1.0, 2.0]
    f["result_status"] = "finished"
    f["complete_results"] = f["race_ok"] = True
    f["field_size"] = 2
    return f


def profile():
    train = rows("2026-06-20", "202605010101")
    target = rows("2026-07-11", "202605020101")
    maps, observed = I.first_seen_maps(train)
    job = {"config": "FULL_SMALL", "fold": "h2_2026", "seed": 1}
    reg = {"registration_sha": "a" * 64, "selection_policy": {"source": "195"}}
    w = I.C.job_window(job)
    manifest = {
        "job": job,
        "config": "FULL_SMALL",
        "fold": "h2_2026",
        "seed": 1,
        "fit_role": "outer",
        "registration_sha": reg["registration_sha"],
        "numeric": list(I.C.NUMERIC),
        "categorical": list(I.C.CATEGORICAL),
        "features": list(I.C.FEATURES),
        "recipe": copy.deepcopy(I.C.RECIPE),
        "params": {**I.C.RECIPE["params"], "seed": 1},
        "objective_profile": I.C.O.PROFILE,
        **w,
        "rounds": 300,
        "actual_iterations": 300,
        "checkpoint_rounds": [300],
        "training_rows": len(train),
        "target_rows": len(target),
        "train_keys_sha": I.C.keys_sha(train),
        "target_keys_sha": I.C.keys_sha(target),
        "training_group_profile": I.C.O.group_profile(train),
        "target_group_profile": I.C.O.group_profile(target),
        "training_weights": I.C.uniform_profile(train, w["training_cutoff"]),
        "cat_maps": maps,
        "observed_categories": observed,
        "selection_binding": {"old_source_only": True},
        "rows_file_sha": I.DATA_SHA,
    }
    identity = {
        "registration_sha": reg["registration_sha"],
        "job": job,
        "rows_file_sha": I.DATA_SHA,
        "numeric": list(I.C.NUMERIC),
        "categorical": list(I.C.CATEGORICAL),
        "train_start_year": 2007,
        **w,
        "weight_definition": "uniform",
        "recipe": I.C.RECIPE,
        "objective_profile": I.C.O.PROFILE,
        "selection_binding": manifest["selection_binding"],
        "selection_policy": reg["selection_policy"],
        "requested_rounds": 300,
    }
    manifest["fit_identity"] = I.C.identity_sha(identity)
    return manifest, job, train, target, maps, observed, reg


def test_guard_is_strict_current_union_without_historical_fallback():
    assert I.merge_references([{"x": "same"}, {"x": "same", "y": "two"}]) == {
        "x": "same",
        "y": "two",
    }
    with pytest.raises(ValueError, match="CONFLICTING_CURRENT_SOURCE"):
        I.merge_references([{"runtime": "old"}, {"runtime": "new"}])


def test_146_float32_cells_unknown_and_missing_are_not_zero_filled():
    f = rows("2026-06-20", "202605010101")
    f.loc[1, I.C.NUMERIC[0]] = np.nan
    maps, observed = I.first_seen_maps(f)
    manifest = {
        "numeric": list(I.C.NUMERIC),
        "categorical": list(I.C.CATEGORICAL),
        "cat_maps": maps,
        "observed_categories": observed,
    }
    own = I.own_matrix(f, maps)
    shared = I.C.design_matrix(f, manifest)
    assert own.shape == (2, 146) and own.dtype == np.float32
    assert np.array_equal(own, shared, equal_nan=True)
    assert own[0, 0] == 0 and np.isnan(own[1, 0]) and np.isnan(own[1, 120:]).all()
    assert I.matrix_sha(own) == I.matrix_sha(shared)
    changed = f.copy()
    changed.loc[1, I.C.CATEGORICAL[0]] = "unseen"
    assert np.isnan(I.own_matrix(changed, maps)[1, 120])


def test_raw_profile_preserves_dtype_order_labels_and_zero():
    f = rows("2026-06-20", "202605010101")
    columns = list(dict.fromkeys(I.KEYS + list(I.C.FEATURES) + I.LABELS))
    a = I.raw_profile(f, columns)
    assert a["rows"] == 2 and a["columns"] == columns
    changed = f.copy()
    changed["won"] = [False, True]
    assert (
        I.raw_profile(changed, columns)["labels_sha_float64_le"]
        != a["labels_sha_float64_le"]
    )
    changed = f.copy()
    changed["horse_number"] = changed.horse_number.astype(float)
    assert I.raw_profile(changed, columns)["dtypes"] != a["dtypes"]


def test_complete_source_profile_retains_original_fit_identity():
    args = profile()
    before = copy.deepcopy(args[0])
    I.verify_profile(*args)
    assert args[0] == before


@pytest.mark.parametrize(
    "change",
    [
        "seed",
        "feature_order",
        "params",
        "rounds",
        "checkpoint",
        "train_keys",
        "target_keys",
        "maps",
        "uniform",
        "identity",
        "date",
    ],
)
def test_changed_training_or_target_contract_is_rejected(change):
    m, job, train, target, maps, observed, reg = profile()
    if change == "seed":
        m["seed"] = 2
    elif change == "feature_order":
        m["features"] = list(reversed(m["features"]))
    elif change == "params":
        m["params"]["num_leaves"] = 63
    elif change == "rounds":
        m["actual_iterations"] = 299
    elif change == "checkpoint":
        m["checkpoint_rounds"] = [150, 300]
    elif change == "train_keys":
        m["train_keys_sha"] = "bad"
    elif change == "target_keys":
        m["target_keys_sha"] = "bad"
    elif change == "maps":
        m["cat_maps"] = {}
    elif change == "uniform":
        m["training_weights"]["mean"] = 0.5
    elif change == "identity":
        m["fit_identity"] = "bad"
    else:
        train["race_date"] = "2026-07-12"
    with pytest.raises(ValueError, match="196_"):
        I.verify_profile(m, job, train, target, maps, observed, reg)
