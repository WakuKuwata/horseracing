import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/jockey_horse_20261106/prepare.py"
spec = importlib.util.spec_from_file_location("jockey_horse_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def material():
    races = pd.DataFrame({"race_id": ["R1", "R2", "T"], "race_date": ["2020-01-01", "2020-01-20", "2020-02-01"]})
    entries = pd.DataFrame({"race_id": ["R1", "R2", "T"], "horse_id": ["h"]*3,
        "jockey_id": ["A", "B", "A"], "entry_status": ["started"]*3})
    original = pd.DataFrame({"race_id": ["T"], "horse_id": ["h"], "race_date": ["2020-02-01"],
        "jockey_change": [1.], "old_negative_zero": [-0.], "old_missing": [np.nan]})
    return races, entries, P.F.build_history(races, entries), original


def test_long_context_uses_exact_key_day_without_altering_model_input_schema():
    _, _, history, original = material()
    context, audit = P.build_context(original, history, "long")
    assert context.columns.tolist() == P.F.CONTEXT_COLUMNS
    assert context.jockey_id.iloc[0] == "A"
    assert context.rider_source.iloc[0] == "reconstructed_exact_history_entry"
    assert audit["exact_history_key_matches"] == 1 and audit["overlap_raw_rider_disagreements"] == 0
    result, _, strict = P.append_features(original, history, context)
    assert result.columns.tolist() == [*original, *P.EXTRA, P.F.LAST]
    assert "jockey_id" not in result
    P.assert_original_unchanged(original, result)
    assert np.signbit(result.old_negative_zero.iloc[0])
    assert all(result[c].dtype == np.float64 for c in P.EXTRA)
    assert strict.columns.tolist() == [*P.KEYS, "race_date", "strict_jockey_change", "old_jockey_change"]


def test_replay_saved_raw_rider_wins_over_history_assignment_and_is_not_filled():
    _, _, history, original = material()
    base = original.assign(jockey_id="C")
    context, audit = P.build_context(base, history, "judged389")
    assert context.jockey_id.iloc[0] == "C" and audit["overlap_raw_rider_disagreements"] == 1
    missing, audit = P.build_context(original.assign(jockey_id=None), history, "judged389")
    assert missing.jockey_id.isna().all() and audit["unknown_target_rider_rows"] == 1
    assert audit["overlap_raw_rider_disagreements"] == 1


def test_nearpost_target_outside_history_uses_original_capture():
    _, _, history, original = material()
    base = original.assign(race_id="future", race_date="2020-03-01", jockey_id="nk:00001")
    context, audit = P.build_context(base, history, "nearpost21")
    assert audit["target_rows_outside_history"] == 1 and context.jockey_id.iloc[0] == "nk:00001"
    assert context.rider_source.iloc[0] == "saved_raw_target"


def test_context_rejects_unmatched_long_wrong_day_or_missing_replay_rider():
    _, _, history, original = material()
    for base, cohort in [(original.assign(race_id="unknown"), "long"),
                         (original.assign(race_date="2020-02-02"), "long"),
                         (original, "judged389")]:
        with pytest.raises(ValueError):
            P.build_context(base, history, cohort)


def test_append_rejects_foreign_columns_and_context_key_or_day_misalignment():
    _, _, history, original = material()
    context, _ = P.build_context(original, history, "long")
    for name in [*P.EXTRA, P.F.LAST]:
        with pytest.raises(ValueError, match="overwrite"):
            P.append_features(original.assign(**{name: 99}), history, context)
    with pytest.raises(AssertionError):
        P.append_features(original, history, context.assign(horse_id="other"))
    with pytest.raises(ValueError, match="context day"):
        P.append_features(original, history, context.assign(race_date=pd.Timestamp("2020-02-02")))


def test_switch_audit_distinguishes_finite_difference_and_unknown_boundary():
    original = pd.DataFrame({"jockey_change": [1., 0., np.nan, 1.]})
    strict = pd.DataFrame({"strict_jockey_change": [0., 0., 1., np.nan]})
    audit = P.compare_switch(original, strict)
    assert audit["finite_difference_rows"] == 1 and audit["nan_mask_difference_rows"] == 2
    assert audit["old_finite_new_missing_rows"] == audit["old_missing_new_finite_rows"] == 1
    assert audit["old_model_column_unchanged"]


def test_float_bits_and_create_once_json_parquet_contracts(tmp_path):
    with pytest.raises(ValueError, match="bits"):
        P.assert_original_unchanged(pd.DataFrame({"x": [-0.]}), pd.DataFrame({"x": [0.]}))
    _, _, history, original = material()
    context, _ = P.build_context(original, history, "long")
    result, _, strict = P.append_features(original, history, context)
    for name, frame in [("history", history), ("context", context), ("result", result), ("strict", strict)]:
        path = tmp_path / f"{name}.parquet"
        P.save(path, frame)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path), check_exact=True)
        with pytest.raises(FileExistsError):
            P.save(path, frame)
    path = tmp_path / "one.json"
    P.write(path, {"status": "PASS"})
    with pytest.raises(FileExistsError):
        P.write(path, {})
    with pytest.raises(ValueError):
        P.write(tmp_path / "nan.json", {"n": float("nan")})


def test_small_complete_preparation_preserves_baseline_and_separate_rider_context(tmp_path, monkeypatch):
    races, entries, _, frame = material()
    v, h = tmp_path / "V", tmp_path / "H"
    v.mkdir()
    h.mkdir()
    obs = pd.DataFrame({"race_id": ["R1"], "horse_id": ["h"], "race_date": ["2020-01-01"], "spdfig_z": [2.]})
    P.save(v / "observations-corrected.parquet", obs)
    P.save(v / "prepared-input.parquet", frame)
    P.save(h / "history-races.parquet", races)
    P.save(h / "history-race_horses.parquet", entries)
    P.write(h / "input-summary.json", {"prepared_sha256": {name: P.sha(h / name) for name in ("history-races.parquet", "history-race_horses.parquet")}})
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
    assert summary["history_races"] == 3 and summary["started_history_rows"] == 3
    assert summary["cohorts"]["long"]["target_context_audit"]["exact_history_key_matches"] == 1
    assert P.sha(out / "observations-corrected.parquet") == P.sha(v / "observations-corrected.parquet")
    assert len(P.read(out / "prepare-output-sha256.json")) == 8
    assert P.read(out / "prepare-receipt.json")["status"] == "PASS"
