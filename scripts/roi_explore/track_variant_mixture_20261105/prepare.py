"""Transfer frozen race V into the original111 cells; change only five inputs."""
# ruff: noqa: E402 -- thread limits precede numerical imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for _package in ("db", "features", "training", "eval", "probability", "serving"):
    sys.path.insert(0, str(ROOT / _package / "src"))

import numpy as np
import pandas as pd
from horseracing_features import pace_features as pace
from horseracing_features import speed_figure_features as speed


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


old = module("mixture_variant_original_algorithm", HERE.parent / "track_variant_20261104/features.py")
OUT = ROOT / "artifacts/track-variant-mixture-20261105"
SOURCE111 = ROOT / "artifacts/111-ability-observation"
PREVIOUS = ROOT / "artifacts/track-variant-20261104"
DIAGNOSTIC = OUT / "diagnostic"
PLAN = ROOT / "docs/plan/track-variant-mixture-20261105.md"
KEYS = ["race_id", "horse_id"]
REPLACE_COLUMNS = list(speed.SPEED_FIGURE_COLUMNS)
BAD_RACES = ("202504040406", "202504040407")
BAD_OBSERVATION_RACE = "202504040407"
SNAPSHOT_SHA = "58397ba94dc685c6e49b509619fb447106702d869adebc38889b021f3be6859a"
FRAMES_SHA = "7dc539c4224fe4132c3892099f2c62790b47d1f3136fe8b79bbaeadd5c02ef11"
OUTPUTS = ("replacement-features.parquet", "observation-transfer.parquet", "prepare-protocol.json", "input-summary.json", "prepare-receipt.json", "prepare-receipt-sha256.json", "original-observation-date-aa.json")
CONFIG = {
    "replace_columns": REPLACE_COLUMNS, "matrix_rows": 958011, "observation_rows": 740386,
    "source111_snapshot_sha256": SNAPSHOT_SHA, "source111_frames_sha256": FRAMES_SHA,
    "transfer": "frozen previous race V seconds/km only; no corrected-z copying or nuisance refit",
    "metadata": ["race_id", "race_date", "venue_code", "surface", "going", "distance"],
    "missing": "only fixed bad407 fifteen original observations may lack V; fixed bad2 and nonflat V0",
    "adjustment": "t_adj=t+V*distance/1000; z=clip((original111_mu-t_adj)/original111_sd,+-5)",
    "zero": "original z bit-copy for exactly0 V; original reconstructed5 through same matrix assignment path",
    "retained": "all original111 observations, original cells, keys, order, index, categories, labels and non5 columns",
    "aggregation": "same static builder as bit-verified original061, strict prior calendar day",
    "new_db_queries": 0, "new_booster_fits": 0, "new_regression_fits": 0,
    "threads": 1,
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def save(path, frame):
    with Path(path).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def root_bindings(document):
    return [(ROOT / name).resolve() for name in document]


def verify_bindings(document):
    for name, expected in document.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError(f"Frozen material changed: {name}")


def source_paths():
    return [Path(__file__).resolve(), PLAN,
            ROOT / "scripts/tests/test_track_variant_mixture_prepare_20261105.py",
            Path(old.__file__).resolve(), Path(old.STATIC_BUILDER.__file__).resolve(),
            Path(speed.__file__).resolve(), Path(pace.__file__).resolve(),
            ROOT / "features/src/horseracing_features/loader.py", ROOT / "db/src/horseracing_db/enums.py"]


def raw_input_paths():
    paths = [SOURCE111 / "snapshot.pkl", SOURCE111 / "snapshot.json", SOURCE111 / "source-frames.pkl",
             PREVIOUS / "race-audit.parquet", PREVIOUS / "input-summary.json", PREVIOUS / "prepare-protocol.json",
             DIAGNOSTIC / "diagnostic-evidence-sha256.json"]
    paths += root_bindings(read(PREVIOUS / "prepare-protocol.json")["input_and_source_sha256"])
    paths += root_bindings(read(DIAGNOSTIC / "diagnostic-evidence-sha256.json"))
    paths += sorted(p for p in (OUT / "prepare-attempt01").rglob("*") if p.is_file())
    return sorted(set(paths))


def input_paths():
    return sorted(set(raw_input_paths() + [OUT / n for n in OUTPUTS]))


def float64_exact(left, right):
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    finite = ~np.isnan(a)
    np.testing.assert_array_equal(a[finite].view(np.uint64), b[finite].view(np.uint64))


def calendar(values):
    return old.STATIC_BUILDER.calendar(values)


def reconstruct_observations(frames):
    """Raw111 order, with neither known-bad race removed from the cell baseline."""
    baseline = speed._cell_baseline_before(speed._race_samples(frames))
    rr = frames.race_results[KEYS + ["result_status", "finish_time"]].copy()
    rr["time_s"] = pace._to_seconds(rr.finish_time)
    races = frames.races[["race_id", "race_date", *speed._CELL]].copy()
    races["race_date"] = pd.to_datetime(races.race_date)
    runs = rr.loc[rr.result_status.eq("finished") & rr.time_s.notna()].merge(races, on="race_id", how="left")
    runs = runs.merge(baseline, on=[*speed._CELL, "race_date"], how="left")
    runs["spdfig_z"] = np.clip((runs.cell_mean_before-runs.time_s)/runs.cell_std_before, -5, 5)
    return runs.loc[runs.spdfig_z.notna(), KEYS + ["race_date", "spdfig_z", "time_s", "cell_mean_before", "cell_std_before"]].reset_index(drop=True)


def compare_original_observations(actual, saved):
    """Only serialized date resolution is canonicalized, on comparison copies."""
    left, right = actual.copy(), saved.copy()
    a, b = pd.to_datetime(left.race_date), pd.to_datetime(right.race_date)
    np.testing.assert_array_equal(a.isna().to_numpy(), b.isna().to_numpy())
    if a.isna().any() or not a.eq(a.dt.normalize()).all() or not b.eq(b.dt.normalize()).all():
        raise ValueError("Original observation dates must be known midnight calendar days")
    ans, bns = a.to_numpy(dtype="datetime64[ns]"), b.to_numpy(dtype="datetime64[ns]")
    np.testing.assert_array_equal(ans, bns)
    left["race_date"], right["race_date"] = ans, bns
    pd.testing.assert_frame_equal(left, right, check_exact=True)
    for col in ("spdfig_z", "time_s", "cell_mean_before", "cell_std_before"):
        float64_exact(left[col], right[col])
    return {"status": "PASS", "rows": len(actual), "actual_date_dtype": str(actual.race_date.dtype),
            "saved_date_dtype": str(saved.race_date.dtype), "comparison_dtype": "datetime64[ns]",
            "nat_positions_equal": True, "nat_count": 0, "all_midnight": True, "all_ns_dates_exact": True,
            "all_other_column_dtypes_values_exact": True, "float64_numeric_finite_bits_nan_exact": True,
            "input_dataframes_unchanged": True}


def validate_original_history(frames):
    """Retain the two registered identities while rejecting any new ambiguity."""
    races, entries, results = frames.races, frames.race_horses, frames.race_results
    if races.race_id.isna().any() or races.race_id.duplicated().any():
        raise ValueError("Ambiguous original race identity")
    dates = calendar(races.race_date)
    if not dates.between("2007-01-01", "2026-08-23").all():
        raise ValueError("Unbounded original111 history")
    for frame in (entries, results):
        if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any() or not frame.race_id.isin(races.race_id).all():
            raise ValueError("Ambiguous original exact horse identity")
    bad_number = entries.horse_number.isna() | entries.duplicated(["race_id", "horse_number"], keep=False)
    if set(entries.loc[bad_number, "race_id"]) != set(BAD_RACES):
        raise ValueError("Unexpected duplicate/missing original horse number")
    appearances = pd.concat([entries[KEYS], results[KEYS]], ignore_index=True).drop_duplicates()
    appearances = appearances.merge(races[["race_id", "race_date"]], on="race_id", validate="many_to_one")
    if appearances.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Unexpected same horse/day")


def transfer_v(observations, races, race_audit):
    """No fitted quantities change. A V0 source run is copied bit for bit."""
    if observations.duplicated(KEYS).any() or races.race_id.duplicated().any() or race_audit.race_id.duplicated().any():
        raise ValueError("Ambiguous observation or V identity")
    result = observations.reset_index(drop=True).copy()
    numeric = result[["spdfig_z", "time_s", "cell_mean_before", "cell_std_before"]].to_numpy(float)
    if not np.isfinite(numeric).all() or result.cell_std_before.le(0).any() or result.spdfig_z.abs().gt(5).any():
        raise ValueError("Invalid original111 clock observation")
    original_dates = calendar(result.race_date)
    meta = races.set_index("race_id").reindex(result.race_id)
    if meta.race_date.isna().any() or not np.array_equal(original_dates.to_numpy(dtype="datetime64[ns]"), calendar(meta.race_date).to_numpy(dtype="datetime64[ns]")):
        raise ValueError("Observation/history metadata mismatch")
    source = race_audit.set_index("race_id").reindex(result.race_id)
    missing = source.race_date.isna().to_numpy()
    bad = result.race_id.isin(BAD_RACES).to_numpy()
    if (missing & ~bad).any():
        raise ValueError("Missing V for an unregistered original race")
    if int(missing.sum()) != 15 or set(result.loc[missing, "race_id"]) != {BAD_OBSERVATION_RACE}:
        raise ValueError("Expected exactly15 unmatched bad407 observations")
    known = ~missing
    for col in ("race_date", "venue_code", "going", "distance"):
        left, right = meta.loc[known, col], source.loc[known, col]
        if col == "race_date":
            a, b = calendar(left).to_numpy(dtype="datetime64[ns]"), calendar(right).to_numpy(dtype="datetime64[ns]")
        elif col == "distance":
            a, b = left.to_numpy(float), right.to_numpy(float)
        else:
            a, b = left.astype("string").fillna("<MISSING>").to_numpy(), right.astype("string").fillna("<MISSING>").to_numpy()
        if not np.array_equal(a, b):
            raise ValueError(f"V metadata mismatch: {col}")
    mapped_surface = meta.track_type.map(old.surface).reset_index(drop=True)
    a = mapped_surface.loc[known].fillna("<NONFLAT>").to_numpy()
    b = source.loc[known, "surface"].astype("string").fillna("<NONFLAT>").to_numpy()
    if not np.array_equal(a, b):
        raise ValueError("V metadata mismatch: surface")
    v = np.zeros(len(result), dtype=np.float64)
    v[known] = source.loc[known, "variant_fast_sec_per_km"].to_numpy(float)
    if not np.isfinite(v).all() or (np.abs(v) > 2.).any():
        raise ValueError("Frozen V outside fixed bounds")
    if (v[mapped_surface.isna().to_numpy()] != 0.).any():
        raise ValueError("Frozen nonflat V must be0")
    v[bad] = 0.
    for col in ("venue_code", "track_type", "going", "distance"):
        result[col] = meta[col].to_numpy()
    result["surface"] = mapped_surface.to_numpy()
    result["original_spdfig_z"] = result.spdfig_z.to_numpy(float)
    result["variant_fast_sec_per_km"] = v
    result["v_source_race_id"] = np.where(known, result.race_id, None)
    for col in ("race_date", "venue_code", "surface", "going", "distance"):
        result[f"v_source_{col}"] = source[col].to_numpy()
    result["v_source_found"] = known
    result["known_bad_race_zero"] = bad
    result["adjusted_time_s"] = result.time_s + v * result.distance / 1000.
    result["corrected_spdfig_z"] = result.original_spdfig_z.to_numpy(float)
    changed = v != 0.
    result.loc[changed, "corrected_spdfig_z"] = np.clip((result.loc[changed, "cell_mean_before"]-result.loc[changed, "adjusted_time_s"])/result.loc[changed, "cell_std_before"], -5., 5.)
    float64_exact(result.loc[~changed, "original_spdfig_z"], result.loc[~changed, "corrected_spdfig_z"])
    if not np.isfinite(result.corrected_spdfig_z).all() or result.corrected_spdfig_z.abs().gt(5).any():
        raise ValueError("Invalid transferred observations")
    return result


def replacement_features(observations, transfer, targets):
    original = old.STATIC_BUILDER.history_features(observations, targets)
    corrected = observations.copy()
    corrected["spdfig_z"] = transfer.corrected_spdfig_z.to_numpy(float)
    candidate = old.STATIC_BUILDER.history_features(corrected, targets)
    output = targets[KEYS + ["race_date"]].reset_index(drop=True).copy()
    for col in REPLACE_COLUMNS:
        output[f"original_{col}"] = original[col].to_numpy(np.float64)
        output[f"candidate_{col}"] = candidate[col].to_numpy(np.float64)
        np.testing.assert_array_equal(output[f"original_{col}"].isna(), output[f"candidate_{col}"].isna())
    float64_exact(output.original_asof_spdfig_count, output.candidate_asof_spdfig_count)
    np.testing.assert_array_equal(original.speed_last_observation_date, candidate.speed_last_observation_date)
    output["original_last_observation_day"] = original.speed_last_observation_date.to_numpy()
    output["candidate_last_observation_day"] = candidate.speed_last_observation_date.to_numpy()
    return output


def replace_matrix(original, replacements, *, zero=False):
    """Pure seam, including neutral's identical assignment and all invariants."""
    frame = original.frame
    if frame.duplicated(KEYS).any() or replacements.duplicated(KEYS).any():
        raise ValueError("Duplicate matrix/replacement identity")
    np.testing.assert_array_equal(frame[KEYS].to_numpy(), replacements[KEYS].to_numpy())
    np.testing.assert_array_equal(calendar(frame.race_date).to_numpy(dtype="datetime64[ns]"), calendar(replacements.race_date).to_numpy(dtype="datetime64[ns]"))
    result = frame.copy()
    for col in REPLACE_COLUMNS:
        if frame[col].dtype != np.dtype("float64"):
            raise ValueError("Original speed input must remain nativefloat64")
        float64_exact(frame[col], replacements[f"original_{col}"])
        values = replacements[f"{'original' if zero else 'candidate'}_{col}"].to_numpy(np.float64)
        if np.isinf(values).any():
            raise ValueError("Nonfinite replacement")
        np.testing.assert_array_equal(np.isnan(values), frame[col].isna())
        result[col] = values.copy()
    float64_exact(result.asof_spdfig_count, frame.asof_spdfig_count)
    if not result.index.identical(frame.index) or not result.dtypes.equals(frame.dtypes):
        raise ValueError("Original index/dtypes changed")
    pd.testing.assert_frame_equal(result.drop(columns=REPLACE_COLUMNS), frame.drop(columns=REPLACE_COLUMNS), check_exact=True)
    if zero:
        pd.testing.assert_frame_equal(result, frame, check_exact=True)
        for col in REPLACE_COLUMNS:
            float64_exact(result[col], frame[col])
    value = replace(original, frame=result)
    if value.feature_cols != original.feature_cols or value.categorical_cols != original.categorical_cols:
        raise ValueError("Feature/category lists changed")
    return value


def verify_prepared(out):
    out = Path(out).resolve()
    receipt_path = out / "prepare-receipt.json"
    if sha(receipt_path) != read(out / "prepare-receipt-sha256.json")["sha256"]:
        raise ValueError("Preparation receipt SHA differs")
    receipt = read(receipt_path)
    if receipt["config"] != CONFIG or receipt["status"] != "PASS":
        raise ValueError("Preparation recipe/status differs")
    for name, digest in receipt["hashes"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out) or sha(path) != digest:
            raise ValueError("Prepared replacement artifact changed")
    return receipt


def load_candidate_matrix(original, out=OUT, zero=False):
    out = Path(out).resolve()
    receipt = verify_prepared(out)
    if (len(original.frame) != CONFIG["matrix_rows"] or original.feature_cols != receipt["original_feature_cols"]
            or original.categorical_cols != receipt["original_categorical_cols"]):
        raise ValueError("Matrix identity/scope differs from frozen111")
    return replace_matrix(original, pd.read_parquet(out / "replacement-features.parquet"), zero=zero)


def prepare(out=OUT):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in OUTPUTS):
        raise FileExistsError("Preparation is createonce; preserve failures before any retry")
    started = time.monotonic()
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(source_paths() + raw_input_paths()))}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings,
          "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "threads": 1}})
    verify_bindings(read(DIAGNOSTIC / "diagnostic-evidence-sha256.json"))
    verify_bindings(read(PREVIOUS / "prepare-protocol.json")["input_and_source_sha256"])
    prior = read(PREVIOUS / "input-summary.json")
    if sha(PREVIOUS / "race-audit.parquet") != prior["prepared_sha256"]["race-audit.parquet"]:
        raise ValueError("Frozen race V changed")
    meta = read(SOURCE111 / "snapshot.json")
    if sha(SOURCE111 / "snapshot.pkl") != SNAPSHOT_SHA or meta["snapshot_sha256"] != SNAPSHOT_SHA or sha(SOURCE111 / "source-frames.pkl") != FRAMES_SHA or meta["source_frames_sha256"] != FRAMES_SHA:
        raise ValueError("Original111 pickle SHA differs")
    with (SOURCE111 / "snapshot.pkl").open("rb") as stream:
        matrix, eval_races = pickle.load(stream)
    with (SOURCE111 / "source-frames.pkl").open("rb") as stream:
        raw = pickle.load(stream)
    frames = replace(raw, horses=pd.DataFrame())
    del raw
    validate_original_history(frames)
    observations = reconstruct_observations(frames)
    date_aa = compare_original_observations(observations, pd.read_parquet(DIAGNOSTIC / "original111-observations.parquet"))
    write(out / "original-observation-date-aa.json", date_aa)
    if len(matrix.frame) != 958011 or len(eval_races) != 67923 or len(observations) != 740386:
        raise ValueError("Original111 population changed")
    transfer = transfer_v(observations, frames.races, pd.read_parquet(PREVIOUS / "race-audit.parquet"))
    expected_bad = pd.read_parquet(DIAGNOSTIC / "only-original111-observations.parquet")
    actual_bad = transfer.loc[~transfer.v_source_found, KEYS]
    pd.testing.assert_frame_equal(actual_bad.reset_index(drop=True), expected_bad[KEYS].reset_index(drop=True), check_exact=True)
    targets = matrix.frame[KEYS + ["race_date"]].reset_index(drop=True).copy()
    replacements = replacement_features(observations, transfer, targets)
    zero = replace_matrix(matrix, replacements, zero=True)
    candidate = replace_matrix(matrix, replacements)
    changed = {c: int(np.count_nonzero(~((matrix.frame[c].to_numpy() == candidate.frame[c].to_numpy()) | (matrix.frame[c].isna().to_numpy() & candidate.frame[c].isna().to_numpy())))) for c in REPLACE_COLUMNS}
    pd.testing.assert_frame_equal(zero.frame, matrix.frame, check_exact=True)
    save(out / "replacement-features.parquet", replacements)
    save(out / "observation-transfer.parquet", transfer)
    summary = {"status": "PASS", "matrix_rows": len(matrix.frame), "matrix_races": int(matrix.frame.race_id.nunique()),
               "observations": len(observations), "bad_observations_retained_v0": int(transfer.known_bad_race_zero.sum()),
               "changed_feature_cells": changed, "nonzero_v_observations": int(transfer.variant_fast_sec_per_km.ne(0).sum()),
               "changed_observations": int(transfer.corrected_spdfig_z.ne(transfer.original_spdfig_z).sum()),
               "original5_float64_nan_finite_bit_exact": True, "zero_full_matrix_bit_exact": True,
               "candidate_only_five_columns_changed": True, "original_count_missing_lastday_unchanged": True,
               "new_regression_fits": 0, "new_booster_fits": 0, "elapsed_seconds": time.monotonic()-started}
    summary["prepared_sha256"] = {name: sha(out / name) for name in ("replacement-features.parquet", "observation-transfer.parquet")}
    write(out / "input-summary.json", summary)
    verify_bindings(bindings)
    receipt = {"status": "PASS", "config": CONFIG, "original_feature_cols": matrix.feature_cols,
               "original_categorical_cols": matrix.categorical_cols,
               "hashes": {name: sha(out / name) for name in ("prepare-protocol.json", "input-summary.json", "replacement-features.parquet", "observation-transfer.parquet", "original-observation-date-aa.json")}}
    write(out / "prepare-receipt.json", receipt)
    write(out / "prepare-receipt-sha256.json", {"sha256": sha(out / "prepare-receipt.json")})
    loaded_zero = load_candidate_matrix(matrix, out, zero=True)
    loaded_candidate = load_candidate_matrix(matrix, out)
    pd.testing.assert_frame_equal(loaded_zero.frame, matrix.frame, check_exact=True)
    pd.testing.assert_frame_equal(loaded_candidate.frame, candidate.frame, check_exact=True)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
