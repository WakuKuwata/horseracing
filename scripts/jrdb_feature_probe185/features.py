"""Join independently audited P16 and T12 without changing existing native cells."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.runner import _eligible

from scripts.jrdb_feature_probe181 import features as old_features
from scripts.jrdb_feature_probe182 import runner as old_runner

ROOT = Path(__file__).resolve().parents[2]
P_FEATURES = old_features.P_FEATURES
T_FEATURES = old_features.T_FEATURES
PARENT_PATHS = (
    "artifacts/jrdb-feature-probe181/dataset/manifest.json",
    "artifacts/jrdb-feature-probe181/reviews/terminal.json",
    "artifacts/jrdb-feature-probe182/dataset/manifest.json",
    "artifacts/jrdb-feature-probe182/reviews/terminal.json",
    "artifacts/jrdb-feature-probe182/training/registration.json",
)
read, require, file_sha = old_runner.read, old_runner.require, old_runner.file_sha


def combine(past, workout):
    """Refuse reordered keys/cells; no join or imputation can conceal a mismatch."""
    base = [c for c in past if c not in P_FEATURES]
    require(len(base) == 144, "BASE_SCHEMA_CHANGED")
    require(set(workout) == set(base) | set(T_FEATURES), "T_SCHEMA_CHANGED")
    require(set(past) == set(base) | set(P_FEATURES), "P_SCHEMA_CHANGED")
    require(past[base].equals(workout[base]), "P_T_NATIVE_CELLS_DIFFER")
    require(not past.duplicated(old_features.KEYS).any(), "DUPLICATE_NATIVE_KEYS")
    result = workout.copy()
    for name in P_FEATURES:
        result[name] = past[name].copy()
    require(result[list(workout)].equals(workout), "WORKOUT_CELLS_CHANGED")
    require(
        result[list(P_FEATURES)].equals(past[list(P_FEATURES)]), "PAST_CELLS_CHANGED"
    )
    require(
        _eligible(result)[base].equals(_eligible(workout)[base]), "ELIGIBLE_CHANGED"
    )
    age = result.jrdb181_p_days_since_source_race.dropna()
    require(age.ge(7).all(), "SED_LAG_CHANGED")
    count = result.jrdb181_p_eligible_source_count_max3.dropna()
    require(count.between(0, 3).all(), "SED_COUNT_CHANGED")
    return result


def prepare(out):
    parent = read(ROOT / PARENT_PATHS[0])
    require(
        file_sha(ROOT / PARENT_PATHS[0])
        == "ad3eb5be57c533bf6eeea2e7b1d3aa5f6c88c44a067a747e62da754ce9d9328b",
        "PARENT_DATA_PROOF_CHANGED",
    )
    require(
        file_sha(ROOT / PARENT_PATHS[1])
        == "0524cc877804fcc24fd48d17bf121fe2a1ba0032043f21618b638ab29c8b2c13",
        "PARENT_AUDIT_CHANGED",
    )
    require(parent["status"] == "DATA_READY", "PARENT_NOT_READY")
    for path in (PARENT_PATHS[1], PARENT_PATHS[3]):
        require(read(ROOT / path)["status"] == "PASS", "PARENT_AUDIT_REQUIRED")
    reg = old_runner.validate_registration(ROOT / PARENT_PATHS[4])
    require(
        file_sha(ROOT / PARENT_PATHS[2]) == reg["dataset_manifest_file_sha"],
        "T_DATA_PROOF_CHANGED",
    )
    require(
        reg["registration_sha"]
        == "02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9",
        "PARENT_REGISTRATION_CHANGED",
    )
    require(
        all(file_sha(p) == h for p, h in reg["code_hashes"].items()),
        "PARENT_SOURCE_CHANGED",
    )
    p_info, t_info = parent["files"]["P"], reg["dataset"]["C112"]
    for info in (p_info, t_info):
        require(file_sha(info["path"]) == info["file_sha"], "PARENT_DATA_CHANGED")
    past, workout = pd.read_parquet(p_info["path"]), pd.read_parquet(t_info["path"])
    frame = combine(past, workout)
    store = ArtifactStore(out)
    path = store.write_parquet("featuresPT.parquet", frame)
    require(pd.read_parquet(path).equals(frame), "PERSISTED_DATA_CHANGED")
    info = {
        "path": str(path),
        "file_sha": file_sha(path),
        "rows": len(frame),
        "numeric": list(P_FEATURES),
        "categorical": [],
    }
    value = {
        "status": "DATA_READY",
        "experiment": "185",
        "base_rows": len(frame),
        "columns": len(frame.columns),
        "eligible_rows": len(_eligible(frame)),
        "feature_count": 128,
        "base_and_existing112_cells_identical": True,
        "P16_cells_identical": True,
        "eligible_population_identical": True,
        "minimum_sed_lag_days": 7,
        "historical_point_in_time_proven": False,
        "historical_revised": True,
        "automatic_adoption": False,
        "parents": {str(ROOT / p): file_sha(ROOT / p) for p in PARENT_PATHS},
        "parent_data": {"P": p_info, "T": t_info},
        "dataset": {"P128": info, "PW128": info},
        "additional_any_rows": int(frame[list(P_FEATURES)].notna().any(axis=1).sum()),
        "annual_coverage": {},
        "HTTP": 0,
        "database_connections": 0,
        "fits": 0,
    }
    for year, part in frame.groupby(pd.to_datetime(frame.race_date).dt.year):
        value["annual_coverage"][str(year)] = {
            "rows": len(part),
            "any_P": int(part[list(P_FEATURES)].notna().any(axis=1).sum()),
            "nonmissing": {c: int(part[c].notna().sum()) for c in P_FEATURES},
        }
    value["manifest_sha"] = identity_sha(value)
    manifest = store.write_json("manifest.json", value)
    return manifest, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path, value = prepare(args.out)
    print(
        {
            "status": value["status"],
            "path": str(path),
            "rows": value["base_rows"],
            "feature_count": value["feature_count"],
        }
    )


if __name__ == "__main__":
    main()
