"""The only additional boundary after the pre-fit source-scope diagnosis."""
# ruff: noqa: E402 -- thread limits precede numerical imports.

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_data as fixtures  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "disagreement_scope_retry", HERE / "run_retry01.py"
)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_outside_target_number_duplicate_is_irrelevant_and_inside_guard_is_preserved():
    raw, components = fixtures.materials()
    extra = components.iloc[:2].copy()
    extra["race_id"] = "202505090901"
    extra["race_date"] = "2025-09-01"
    extra["horse_number"] = 1
    all_components = pd.concat([components, extra], ignore_index=True)
    assert all_components.duplicated(["race_id", "horse_number"]).any()
    scoped = R.scoped_components(raw, all_components)
    pd.testing.assert_frame_equal(scoped, components, check_exact=True)
    ready, ledger = R.D.prepare_predictors(raw, scoped)
    assert len(ready) == len(raw) and ledger.reason.eq("INCLUDED").all()
    bad = components.iloc[[0]].copy()
    bad["horse_id"] = "additional-inside-target"
    inside = R.scoped_components(raw, pd.concat([components, bad], ignore_index=True))
    with pytest.raises(ValueError, match="duplicate_component_identity"):
        R.D.prepare_predictors(raw, inside)
