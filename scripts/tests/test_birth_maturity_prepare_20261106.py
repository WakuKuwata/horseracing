"""Exact old-column preservation, minimal new schema and create-once materials."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/birth_maturity_20261106/prepare.py"
spec = importlib.util.spec_from_file_location("birth_maturity_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_append_keeps_original_bits_schema_and_does_not_fill_missing_dob(tmp_path):
    original = pd.DataFrame({"race_id": ["r", "r"], "horse_id": ["a", "unknown"], "race_date": ["2023-01-01"]*2,
        "old_float": [-0., np.nan], "old_int": [1, 2], "won": [True, False]})
    e = pd.DataFrame({"horse_id": ["a"], "birth_date": ["2020-01-01"], "first_observed_date": ["2022-01-01"]})
    result, graph = P.append_features(original, e)
    assert set(result) - set(original) == set(P.EXTRA + [P.F.LAST])
    assert result.old_float.to_numpy().tobytes() == original.old_float.to_numpy().tobytes()
    assert pd.isna(result.loc[1, P.EXTRA[0]])
    assert graph.attrs["feature_audit"]["known_rows"] == 1
    p = tmp_path / "input.parquet"
    P.save(p, result)
    pd.testing.assert_frame_equal(pd.read_parquet(p), result, check_exact=True)
    with pytest.raises(FileExistsError):
        P.save(p, result)


def test_signed_zero_changes_rejected():
    with pytest.raises(ValueError, match="bits"):
        P.assert_original_unchanged(pd.DataFrame({"x": [-0.]}), pd.DataFrame({"x": [0.]}))


def test_manifest_and_json_are_create_once_and_tampering_fails(tmp_path):
    p = tmp_path / "a.json"
    P.write(p, {"a": 1})
    assert P.read(p) == {"a": 1}
    with pytest.raises(FileExistsError):
        P.write(p, {})
    with pytest.raises(ValueError):
        P.verify_mapping({str(p): "0"*64})
