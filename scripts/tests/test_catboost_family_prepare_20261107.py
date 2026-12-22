"""Byte-preserved material copying and immutable provenance failure guards."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

P = Path(__file__).resolve().parents[1] / "roi_explore/catboost_family_20261107/prepare.py"
spec = importlib.util.spec_from_file_location("catboost_prepare_test", P)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_original_frame_including_nan_payload_signed_zero_and_dtype():
    f = pd.DataFrame({"x": [-0., np.nan], "y": pd.Series([1, 2], dtype="int64")})
    M.assert_original_unchanged(f, f.copy())
    with pytest.raises(ValueError, match="bits"):
        M.assert_original_unchanged(f, f.assign(x=[0., np.nan]))
    with pytest.raises(AssertionError):
        M.assert_original_unchanged(f, f.assign(y=f.y.astype(float)))


def test_create_once_json_and_manifest_tampering(tmp_path):
    p = tmp_path / "x.json"
    M.write(p, {"valid": True})
    assert M.read(p) == {"valid": True}
    with pytest.raises(FileExistsError):
        M.write(p, {})
    with pytest.raises(ValueError):
        M.verify_mapping({str(p): "0" * 64})


def test_runtime_receipt_cannot_hide_changed_site_file(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(M.M, "RUNTIME", runtime)
    monkeypatch.setattr(M.M, "assert_native", lambda: None)
    monkeypatch.setattr(M.M, "base_distributions_unchanged", lambda: True)
    M.write(runtime / "site-sha256.json", {str(runtime / "missing.so"): "0" * 64})
    with pytest.raises(ValueError):
        M.runtime_evidence()
