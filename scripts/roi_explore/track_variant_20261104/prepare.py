"""Create-once saved-history preparation; no DB, model fit or outcome search."""
# ruff: noqa: E402 -- numerical threads must be fixed before importing NumPy.
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


features = module("track_variant_features", HERE / "features.py")
original = module("track_variant_original_prepare", HERE.parent / "speed_state_20261104/prepare.py")
OUT = ROOT / "artifacts/track-variant-20261104"
OLD = ROOT / "artifacts/speed-state-20261104"
PRICES = ROOT / "artifacts/157-verified-roi-comparison/snapshot-v2"
PLAN = ROOT / "docs/plan/track-variant-validation-20261104.md"
KEYS = features.KEYS
META = ["race_id", "race_date", "venue_code", "track_type", "distance"]
COHORTS = ("judged389", "nearpost21")
CONFIG = {
    "features": features.CONFIG, "source": "existing saved speed-state history and157 raw metadata only",
    "history_from": "2007-01-01", "history_through": "2026-10-30",
    "new_db_queries": 0, "new_external_requests": 0, "new_booster_fits": 0,
    "old_columns": "all original prepared/replay columns retained exactly; append variant static7 and last date",
    "class_metadata": "flat157 raw race_class/grade; no price used; exact date/venue/track/distance join",
    "unsupported_history": "nonflat retained with correction0; no additional observations or results",
    "provenance": "retrospective reconstruction from saved history, not captured contemporaneous features",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def save(path, frame):
    with Path(path).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def source_paths():
    return sorted(set([
        Path(__file__).resolve(), HERE / "features.py", PLAN,
        ROOT / "scripts/tests/test_track_variant_features_20261104.py",
        ROOT / "scripts/tests/test_track_variant_prepare_20261104.py",
        Path(features.STATIC_BUILDER.__file__).resolve(), *original.source_paths(),
    ]))


def input_paths():
    return [
        OLD / "prepare-protocol.json", OLD / "input-summary.json",
        *[OLD / f"history-{name}.parquet" for name in ("races", "race_horses", "race_results")],
        OLD / "observations.parquet", OLD / "prepared-input.parquet",
        *[OLD / f"replay-{c}.parquet" for c in COHORTS],
        PRICES / "raw.parquet", PRICES / "manifest.json",
    ]


def attach_class_metadata(races, raw):
    """Attach only non-price metadata; preserve history race membership/order."""
    needed = META + ["race_class", "grade"]
    missing = set(needed) - set(raw)
    if missing:
        raise ValueError(f"Missing saved class metadata: {sorted(missing)}")
    data = raw[needed].copy()
    data["race_date"] = features._calendar(data.race_date)
    if data.groupby("race_id")[needed[1:]].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Inconsistent saved race metadata")
    data = data.drop_duplicates("race_id").set_index("race_id")
    out = races.reset_index(drop=True).copy()
    out["race_date"] = features._calendar(out.race_date)
    mask = out.track_type.map(features.surface).isin(features.SURFACES)
    if not out.loc[mask, "race_id"].isin(data.index).all():
        raise ValueError("Flat history race missing from saved157 metadata")
    aligned = data.reindex(out.loc[mask, "race_id"])
    for col in META[1:]:
        left = out.loc[mask, col]
        right = aligned[col]
        if col == "race_date":
            a, b = left.to_numpy(dtype="datetime64[ns]"), right.to_numpy(dtype="datetime64[ns]")
        elif col == "distance":
            a, b = left.to_numpy(float), right.to_numpy(float)
        else:
            a, b = left.astype("string").to_numpy(), right.astype("string").to_numpy()
        if not np.array_equal(a, b):
            raise ValueError(f"History/class metadata mismatch: {col}")
    out["original_history_race_class"] = out.race_class
    out["grade"] = None
    out.loc[mask, "race_class"] = aligned.race_class.to_numpy()
    out.loc[mask, "grade"] = aligned.grade.to_numpy()
    pd.testing.assert_frame_equal(out.drop(columns=["race_class", "grade", "original_history_race_class"]),
                                  races.reset_index(drop=True).assign(race_date=features._calendar(races.race_date).to_numpy()).drop(columns="race_class"), check_exact=True)
    return out


def enrich_original_observations(frames, saved):
    """Recompute the original arithmetic and retain its un-clipped clock inputs."""
    speed = original.original.speed
    samples = speed._race_samples(frames)
    baseline = speed._cell_baseline_before(samples)
    races = frames.races[["race_id", "race_date", *speed._CELL]].copy()
    races["race_date"] = features._calendar(races.race_date)
    rr = frames.race_results[[*KEYS, "result_status", "finish_time"]].copy()
    rr["time_s"] = original.original.pace._to_seconds(rr.finish_time)
    runs = rr.loc[rr.result_status.eq("finished") & rr.time_s.notna()].merge(races, on="race_id", validate="many_to_one")
    runs = runs.merge(baseline, on=[*speed._CELL, "race_date"], how="left", validate="many_to_one")
    runs["spdfig_z"] = np.clip((runs.cell_mean_before-runs.time_s)/runs.cell_std_before, -5, 5)
    runs = runs.loc[runs.spdfig_z.notna()].reset_index(drop=True)
    current = runs[KEYS + ["race_date", "spdfig_z"]]
    pd.testing.assert_frame_equal(current, saved.reset_index(drop=True), check_exact=True)
    np.testing.assert_array_equal(current.spdfig_z.to_numpy(np.float32), saved.spdfig_z.to_numpy(np.float32))
    return runs[KEYS + ["race_date", "spdfig_z", "time_s", "cell_mean_before", "cell_std_before", "result_status"]]


def append_features(frame, corrected):
    new = features.history_features(corrected, frame)
    if set(features.EXTRA + ["variant_last_observation_date"]) & set(frame):
        raise ValueError("Variant columns already present")
    np.testing.assert_array_equal(new[KEYS].to_numpy(), frame[KEYS].to_numpy())
    out = frame.reset_index(drop=True).copy()
    for col in features.EXTRA + ["variant_last_observation_date"]:
        out[col] = new[col].to_numpy()
    pd.testing.assert_frame_equal(out[frame.columns], frame.reset_index(drop=True), check_exact=True)
    np.testing.assert_array_equal(out.variant_spdfig_count, out.asof_spdfig_count)
    np.testing.assert_array_equal(out.variant_spdfig_age_days, out.asof_spdfig_age_days)
    np.testing.assert_array_equal(out.variant_last_observation_date, out.speed_last_observation_date)
    return out


def assert_original_static(observations, frame):
    """A/A all seven old summaries before evaluating corrected observations."""
    neutral = features.history_features(observations, frame)
    for old, new in zip(features.STATIC_BUILDER.STATIC, features.EXTRA, strict=True):
        np.testing.assert_array_equal(neutral[new].to_numpy(float), frame[old].to_numpy(float))
        np.testing.assert_array_equal(neutral[new].to_numpy(np.float32), frame[old].to_numpy(np.float32))
    np.testing.assert_array_equal(neutral.variant_last_observation_date, frame.speed_last_observation_date)


def load_saved_history():
    summary = read(OLD / "input-summary.json")
    for name in [f"history-{n}.parquet" for n in ("races", "race_horses", "race_results")] + ["observations.parquet", "prepared-input.parquet"] + [f"replay-{c}.parquet" for c in COHORTS]:
        if sha(OLD / name) != summary["prepared_sha256"][name]:
            raise ValueError(f"Saved speed-state material changed: {name}")
    price_manifest = read(PRICES / "manifest.json")
    if sha(PRICES / "raw.parquet") != price_manifest["tables"]["raw"]["sha256"]:
        raise ValueError("Saved157 metadata source changed")
    frames = original.original.Frames(**{
        name: pd.read_parquet(OLD / f"history-{name}.parquet")
        for name in ("races", "race_horses", "race_results")
    })
    original.validate_frames(frames)
    features.validate_history(frames.races, frames.race_horses)
    if not frames.races.race_date.between("2007-01-01", "2026-10-30").all():
        raise ValueError("Unbounded history")
    return frames


def prepare(out=OUT):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(source_paths() + input_paths()))}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings})
    frames = load_saved_history()
    saved = pd.read_parquet(OLD / "observations.parquet")
    enriched = enrich_original_observations(frames, saved)
    raw = pd.read_parquet(PRICES / "raw.parquet", columns=META + ["race_class", "grade"])
    races = attach_class_metadata(frames.races, raw)
    corrected, runs, race_audit, coefficients = features.build_variant(enriched, races, frames.race_horses)
    for name, value in [("observations-original", enriched), ("observations-corrected", corrected),
                        ("run-audit", runs), ("race-audit", race_audit), ("day-coefficients", coefficients),
                        ("history-class-metadata", races)]:
        save(out / f"{name}.parquet", value)
    cohorts = {}
    for cohort, name in [("long", "prepared-input.parquet"), *[(c, f"replay-{c}.parquet") for c in COHORTS]]:
        frame = pd.read_parquet(OLD / name)
        assert_original_static(enriched, frame)
        result = append_features(frame, corrected)
        save(out / name, result)
        cohorts[cohort] = {"rows": len(result), "races": int(result.race_id.nunique()),
                           "old_columns_bit_unchanged": True, "original_static7_float64_float32_bit_equal": True,
                           "nonmissing": {col: int(result[col].notna().sum()) for col in features.EXTRA}}
    for name, expected in bindings.items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Source/input changed during prepare: {name}")
    summary = {"status": "PASS", "config": CONFIG, "original_observations_bit_equal": True,
               "observations": len(corrected), "pool_keys_and_count_unchanged": True,
               "donor_races": int(race_audit.donor_eligible.sum()),
               "nonzero_variant_races": int(race_audit.variant_fast_sec_per_km.ne(0).sum()),
               "variant_clip_races": int(race_audit.variant_fast_sec_per_km.abs().eq(features.VARIANT_CLIP).sum()),
               "unknown_flat_class_races": int((race_audit.surface.isin(features.SURFACES) & race_audit.canonical_class.isna()).sum()),
               "insufficient_prior_member_races": int((race_audit.surface.isin(features.SURFACES) & race_audit.n_xy.lt(features.MIN_MEMBERS)).sum()),
               "insufficient_other_donor_flat_races": int((race_audit.surface.isin(features.SURFACES) & race_audit.other_races.lt(features.MIN_OTHER)).sum()),
               "original_z_clip_observations": int(runs.original_spdfig_z.abs().eq(5).sum()),
               "corrected_z_clip_observations": int(runs.spdfig_z.abs().eq(5).sum()),
               "changed_observations": int(runs.spdfig_z.ne(runs.original_spdfig_z).sum()),
               "cohorts": cohorts,
               "prepared_sha256": {p.name: sha(p) for p in sorted(out.glob("*.parquet"))}}
    write(out / "input-summary.json", summary)
    print(json.dumps({"status": "PREPARED", "observations": len(corrected), "cohorts": cohorts}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
