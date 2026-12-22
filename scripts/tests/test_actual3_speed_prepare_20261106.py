import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/actual3_speed_20261106/prepare.py"
spec = importlib.util.spec_from_file_location("actual3_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def materials():
    r = pd.DataFrame({"race_id": ["R1", "R2"], "race_date": ["2020-01-01", "2020-01-20"], "track_type": ["芝", "ダ"]})
    e = pd.DataFrame({"race_id": ["R1", "R2"], "horse_id": ["h", "h"], "entry_status": ["started", "started"]})
    o = pd.DataFrame({"race_id": ["R1"], "horse_id": ["h"], "race_date": ["2020-01-01"], "spdfig_z": [2.]})
    t = pd.DataFrame({"race_id": ["T"], "horse_id": ["h"], "race_date": ["2020-02-01"], "old": [-0.], "missing": [np.nan]})
    return P.F.build_history(r, e, o), t


def test_append_keeps_original_columns_order_dtypes_and_float_bits():
    history, original = materials()
    result, audit = P.append_features(original, history)
    P.assert_original_unchanged(original, result)
    assert result.columns.tolist() == [*original, *P.EXTRA, P.F.LAST]
    assert np.signbit(result.old.iloc[0])
    assert all(result[c].dtype == np.float64 for c in P.EXTRA)
    assert audit["selected_actual_run_uses"] == 2 and audit["selected_finite_z_uses"] == 1


def test_append_refuses_existing_model_or_provenance_column():
    history, original = materials()
    for name in [*P.EXTRA, P.F.LAST]:
        with pytest.raises(ValueError, match="overwrite"):
            P.append_features(original.assign(**{name: 999}), history)


def test_bit_verifier_rejects_signed_zero_change():
    with pytest.raises(ValueError, match="bits"):
        P.assert_original_unchanged(pd.DataFrame({"x": [-0.]}), pd.DataFrame({"x": [0.]}))


def test_parquet_roundtrip_preserves_history_and_appended_features(tmp_path):
    history, original = materials()
    result, _ = P.append_features(original, history)
    for name, frame in (("history", history), ("result", result)):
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


def test_old_valid3_audit_separates_rounding_from_window_and_missingness_changes():
    old = pd.DataFrame({"variant_spdfig_recent3": [1., 1., 2., np.nan, 3.]})
    new = pd.DataFrame({"actual3_spdfig_mean": [1.+2e-16, 1.1, np.nan, 0., 3.]})
    audit = P.compare_recent3(old, new)
    assert audit["nan_mask_difference_rows"] == 2
    assert audit["old_finite_new_missing_rows"] == audit["old_missing_new_finite_rows"] == 1
    assert audit["finite_exact_difference_rows"] == 2
    assert audit["finite_difference_above_1e_minus12_rows"] == 1
    assert audit["maximum_finite_absolute_difference"] == pytest.approx(.1)


def test_small_complete_preparation_saves_history_summary_and_exact_observation_copy(tmp_path, monkeypatch):
    v, h = tmp_path / "V", tmp_path / "H"
    v.mkdir()
    h.mkdir()
    races = pd.DataFrame({"race_id": ["R1", "R2"], "race_date": ["2020-01-01", "2020-01-20"], "track_type": ["芝", "障"]})
    entries = pd.DataFrame({"race_id": ["R1", "R2"], "horse_id": ["h", "h"], "entry_status": ["started", "started"]})
    obs = pd.DataFrame({"race_id": ["R1"], "horse_id": ["h"], "race_date": ["2020-01-01"], "spdfig_z": [2.]})
    frame = pd.DataFrame({"race_id": ["T"], "horse_id": ["h"], "race_date": ["2020-02-01"], "variant_spdfig_recent3": [2.]})
    P.save(v / "observations-corrected.parquet", obs)
    P.save(v / "prepared-input.parquet", frame)
    for name, data in (("races", races), ("race_horses", entries), ("race_results", entries[P.KEYS])):
        P.save(h / f"history-{name}.parquet", data)
    P.write(h / "input-summary.json", {"prepared_sha256": {f"history-{name}.parquet": P.sha(h / f"history-{name}.parquet") for name in ("races", "race_horses", "race_results")}})
    monkeypatch.setattr(P, "V", v)
    monkeypatch.setattr(P, "HISTORY", h)
    monkeypatch.setattr(P, "COHORTS", {"long": ("prepared-input.parquet", 1, 1)})
    monkeypatch.setattr(P, "CONFIG", {**P.CONFIG, "observations": 1})
    monkeypatch.setattr(P, "source_paths", lambda: [])
    monkeypatch.setattr(P, "input_paths", lambda: [])
    monkeypatch.setattr(P, "verify_mapping", lambda *args, **kwargs: None)
    out = tmp_path / "out"
    P.prepare(out)
    summary = P.read(out / "input-summary.json")
    assert summary["history_races"] == 2 and summary["started_history_rows"] == 2
    assert summary["observations"] == 1 and summary["cohorts"]["long"]["rows"] == 1
    assert P.sha(out / "observations-corrected.parquet") == P.sha(v / "observations-corrected.parquet")
    assert P.read(out / "prepare-receipt.json")["status"] == "PASS"
