"""Forward source identity and same-input evidence, with no fits or network."""

import pandas as pd
import pytest

from scripts.jrdb179_forward import runtime as R
from horseracing_training.jrdb_feature_cycle179.model import (
    BASELINE_FEATURES,
    BASELINE_CAT,
)


def test_only_unused_persistence_function_may_differ():
    a = "X=1\ndef build_features(x): return x\ndef compute_and_persist(x): return x\n"
    b = "X=1\ndef build_features(x): return x\ndef compute_and_persist(x): return x+1\n"
    assert R.source_semantics_equal(a, b)
    assert not R.source_semantics_equal(a, b.replace("X=1", "X=2"))
    assert not R.source_semantics_equal(
        a, b.replace("build_features(x): return x", "build_features(x): return x+1")
    )
    assert not R.source_semantics_equal(a, b + "\nY=2\n")


def test_same_input_parity_retains_missing_and_categories():
    frame = pd.DataFrame(
        {
            name: ["unknown", None] if name in BASELINE_CAT else [1.0, float("nan")]
            for name in BASELINE_FEATURES
        }
    )
    frame["race_id"] = ["202605050101"] * 2
    frame["horse_id"] = ["nk:2023100001", "2023100002"]
    frame["horse_number"] = [1, 2]
    evidence = R.baseline_parity(frame, frame.copy())
    assert evidence["category_equal"] and evidence["missing_mask_equal"]
    assert evidence["numeric_max_abs_diff"] == 0 and evidence["rows"] == 2
    changed = frame.copy()
    changed.loc[0, "age"] = 2
    with pytest.raises(ValueError, match="BASELINE_NUMERIC_DIFFERS"):
        R.baseline_parity(frame, changed)
    changed = frame.copy()
    changed.loc[1, "age"] = 0
    with pytest.raises(ValueError, match="BASELINE_MISSING_MASK_DIFFERS"):
        R.baseline_parity(frame, changed)
    changed = frame.copy()
    changed.loc[0, "sex"] = "other"
    with pytest.raises(ValueError, match="BASELINE_CATEGORY_DIFFERS"):
        R.baseline_parity(frame, changed)


def test_group_order_is_fixed_to_saved_recipe():
    assert R.GROUPS == ("T2", "M1") and R.RECIPE == "union-T2-M1"
