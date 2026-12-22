import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/opponent_next_20261106/prepare.py"
spec = importlib.util.spec_from_file_location("opponent_next_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def materials():
    r = pd.DataFrame({"race_id": ["R", "S"], "race_date": ["2020-01-01", "2020-01-20"], "track_type": ["芝", "芝"]})
    e = pd.DataFrame({"race_id": ["R", "R", "S"], "horse_id": ["h", "a", "a"], "entry_status": ["started"]*3})
    o = pd.DataFrame({"race_id": ["S"], "horse_id": ["a"], "race_date": ["2020-01-20"], "spdfig_z": [2.]})
    t = pd.DataFrame({"race_id": ["T"], "horse_id": ["h"], "race_date": ["2020-02-01"], "old": [-0.], "missing": [np.nan]})
    return P.F.build_links(r, e, o), t


def test_append_keeps_original_columns_order_dtypes_and_float_bits():
    links, original = materials()
    result, audit = P.append_features(original, links)
    P.assert_original_unchanged(original, result)
    assert result.columns.tolist() == [*original, *P.EXTRA, P.F.LAST]
    assert np.signbit(result.old.iloc[0])
    assert all(result[c].dtype == np.float64 for c in P.EXTRA)
    assert audit["opponent_R_observation_links_used"] == 1


def test_append_refuses_existing_model_or_provenance_column():
    links, original = materials()
    for name in [*P.EXTRA, P.F.LAST]:
        with pytest.raises(ValueError, match="overwrite"):
            P.append_features(original.assign(**{name: 999}), links)


def test_bit_verifier_rejects_signed_zero_change():
    with pytest.raises(ValueError, match="bits"):
        P.assert_original_unchanged(pd.DataFrame({"x": [-0.]}), pd.DataFrame({"x": [0.]}))


def test_parquet_roundtrip_preserves_links_and_appended_features(tmp_path):
    links, original = materials()
    result, _ = P.append_features(original, links)
    for name, frame in (("links", links), ("result", result)):
        path = tmp_path / f"{name}.parquet"
        P.save(path, frame)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path), check_exact=True)
        with pytest.raises(FileExistsError):
            P.save(path, frame)


def test_json_writes_are_create_once_and_disallow_nonfinite(tmp_path):
    path = tmp_path / "receipt.json"
    P.write(path, {"status": "PASS", "n": 0})
    assert P.read(path)["status"] == "PASS"
    with pytest.raises(FileExistsError):
        P.write(path, {})
    with pytest.raises(ValueError):
        P.write(tmp_path / "bad.json", {"invalid": float("nan")})
