"""Append-only, going-only canonical view of the sealed 193 research dataset.

Raw receipts, the original 210-column dataset and all models remain untouched.
The only changed inputs are the 165 independently source-verified going aliases.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

from . import canonical

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-update195"
PARENT = ROOT / "artifacts/jrdb-refresh193/dataset/manifest.json"
PARENT_SHA = "cfc997bef9c3cc0bf9ea4ccd2909bd4858695e771b379cf99f2222345034a285"
DATA_SHA = "ba0ec5dfe14b59520815ae2094a33e388ce1cc211338800fb9e2e0d9ab7c219f"
SOURCE_PROOF = ROOT / "artifacts/jrdb-diagnosis194/reviews/going-source-proof.json"
SOURCE_PROOF_SHA = "0108db5e8ad569697a6422ff2bbaf06aa52f80a399a6fca3fecefea4b43d6659"
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
DEFINITION = {
    "version": "jrdb195-canonical-going-only-dataset-v1",
    "canonical_input": canonical.DEFINITION,
    "canonical_input_schema_sha": canonical.SCHEMA_SHA,
    "parent": "sealed193 same 938460 rows, 210 columns, order and dtypes",
    "change": "only going aliases 稍重→稍 and 不良→不; 165 rows, 13 entire races",
    "unchanged": "all other 209 columns, labels, odds, source eligibility and model weights",
    "source": "existing definite going_norm aliases; JRDB SED native code and JRA original agreement",
    "trace": "immutable parent raw going plus keyed going-changes.parquet and transform version",
    "quote": "速報SED記載単勝オッズ（確定未証明）",
    "latest_formal_past_source_allowed": False,
    "latest_weight_training_allowed": False,
    "historical_point_in_time_proven": False,
    "automatic_adoption": False,
}


def identity(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


SCHEMA_SHA = identity(DEFINITION)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def required_code_paths():
    return tuple(
        sorted(
            str(p)
            for p in (
                Path(__file__).resolve(),
                Path(canonical.__file__).resolve(),
                ROOT / "live/src/horseracing_live/source_exclusive180.py",
            )
        )
    )


def project(parent, source_proof):
    """Pure projection and complete per-race source agreement, usable in tests."""
    output, trace = canonical.project_frame(parent)
    other = [c for c in parent if c != "going"]
    pd.testing.assert_frame_equal(output[other], parent[other], check_exact=True)
    require(
        output.columns.equals(parent.columns) and output.dtypes.equals(parent.dtypes),
        "195_SCHEMA_CHANGED",
    )
    positions = trace.row_position.to_numpy(dtype=int)
    keyed = parent.iloc[positions][KEYS].reset_index(drop=True)
    keyed = pd.concat([keyed, trace.reset_index(drop=True)], axis=1)
    affected = {v["race_id"]: v for v in source_proof["affected"]}
    require(
        len(affected) == len(source_proof["affected"]), "195_SOURCE_RACES_DUPLICATE"
    )
    mask = parent.race_id.isin(affected)
    require(
        mask.to_numpy().nonzero()[0].tolist() == positions.tolist(),
        "195_CHANGED_ROWS_NOT_ENTIRE_SOURCE_VERIFIED_RACES",
    )
    for rid, rows in keyed.groupby("race_id", sort=False):
        item = affected[rid]
        require(
            len(rows) == item["actual_horses"]
            and rows.raw_value.eq(item["JRA_raw_going"]).all()
            and rows.canonical_value.eq(item["JRDB_native_going"]).all(),
            "195_GOING_SOURCE_VALUE_OR_FIELD_DIFFERS",
        )
    require(set(keyed.race_id) == set(affected), "195_SOURCE_RACE_SET_DIFFERS")
    return output, keyed


def _write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(
            value, stream, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False
        )
        stream.write("\n")


def require_latest_change_scope(trace):
    """Validate dates without changing the parent's StringDtype key column."""
    require(
        pd.to_datetime(trace.race_date, errors="raise").eq(pd.Timestamp("2026-11-15")).all(),
        "195_NONLATEST_INPUT_CHANGED",
    )


def prepare(out):
    """Materialize once, after review/GO; no HTTP, database, fit or old write."""
    destination = Path(out).resolve()
    require(
        destination.is_relative_to(BASE.resolve()) and not destination.exists(),
        "195_NEW_OWNED_DESTINATION_REQUIRED",
    )
    started = dt.datetime.now(dt.UTC).isoformat()
    refs = {str(PARENT): PARENT_SHA, str(SOURCE_PROOF): SOURCE_PROOF_SHA}
    for p, digest in refs.items():
        require(file_sha(p) == digest, "195_SOURCE_DOCUMENT_CHANGED")
    parent = json.loads(PARENT.read_bytes())
    require(
        parent["status"] == "DATA_READY" and parent["dataset"]["file_sha"] == DATA_SHA,
        "195_PARENT_DATASET_REQUIRED",
    )
    data_path = Path(parent["dataset"]["path"])
    refs[str(data_path)] = DATA_SHA
    require(file_sha(data_path) == DATA_SHA, "195_PARENT_DATASET_CHANGED")
    # Pin originals, not their historical producer code at today's mutable path.
    # Root's explicit runtime-migration ledger binds old producer bytes to CAS.
    for item in parent["source_proofs"]:
        refs[item["path"]] = item["file_sha"]
    source_proof = json.loads(SOURCE_PROOF.read_bytes())
    for p, digest in source_proof["physical_references"].items():
        if "/artifacts/" in p:
            if p in refs:
                require(refs[p] == digest, "195_CONFLICTING_SOURCE_PIN")
            refs[p] = digest
    pins = {p: file_sha(p) for p in required_code_paths()}
    require(
        all(file_sha(p) == h for p, h in refs.items()), "195_ORIGINAL_SOURCE_CHANGED"
    )
    old = pd.read_parquet(data_path)
    require(old.shape == (938460, 210), "195_PARENT_POPULATION_DIFFERS")
    rows, trace = project(old, source_proof)
    require(
        len(trace) == 165
        and trace.race_id.nunique() == 13
        and trace.raw_value.value_counts().to_dict() == {"稍重": 115, "不良": 50},
        "195_VERIFIED_CHANGE_COUNTS_DIFFER",
    )
    require_latest_change_scope(trace)
    destination.mkdir(parents=True, exist_ok=False)
    rows.to_parquet(destination / "rows.parquet", index=False)
    trace.to_parquet(destination / "going-changes.parquet", index=False)
    outputs = {}
    for key, name, frame in (
        ("dataset", "rows.parquet", rows),
        ("going_changes", "going-changes.parquet", trace),
    ):
        path = destination / name
        outputs[key] = {
            "path": str(path),
            "file_sha": file_sha(path),
            "rows": len(frame),
            "columns": len(frame.columns),
        }
    # Check the serialized product as well as the in-memory projection.
    persisted = pd.read_parquet(destination / "rows.parquet")
    pd.testing.assert_frame_equal(persisted, rows, check_exact=True)
    audit = {
        "status": "GOING_ONLY_CANONICAL_PROJECTION_PASS",
        "canonical_input_version": canonical.VERSION,
        "canonical_input_schema_sha": canonical.SCHEMA_SHA,
        "parent_manifest": {"path": str(PARENT), "file_sha": PARENT_SHA},
        "source_proof": {"path": str(SOURCE_PROOF), "file_sha": SOURCE_PROOF_SHA},
        "original_dataset": parent["dataset"],
        **outputs,
        "changed_rows": 165,
        "changed_races": 13,
        "all_other_209_columns_cells_dtypes_order_identical": True,
        "all_training_inputs_through_20261101_identical": True,
        "raw_receipts_and_old193_dataset_preserved": True,
        "producer_code_hashes": pins,
        "HTTP": 0,
        "database_connections": 0,
        "fits": 0,
        "old_artifact_writes": 0,
    }
    audit["audit_sha"] = identity(audit)
    audit_path = destination / "canonical-audit.json"
    _write_json(audit_path, audit)
    require(
        all(file_sha(p) == h for p, h in refs.items()),
        "195_INPUT_CHANGED_DURING_PROJECTION",
    )
    require(
        all(file_sha(p) == h for p, h in pins.items()),
        "195_CODE_CHANGED_DURING_PROJECTION",
    )
    value = {
        "status": "DATA_READY",
        "experiment": "195",
        "definition": DEFINITION,
        "schema_sha": SCHEMA_SHA,
        "canonical_input_version": canonical.VERSION,
        "canonical_input_schema_sha": canonical.SCHEMA_SHA,
        "code_hashes": pins,
        "input_files": refs,
        **outputs,
        "parent193_manifest_path": str(PARENT),
        "parent193_manifest_file_sha": PARENT_SHA,
        "parent193_dataset": parent["dataset"],
        "source_proofs": [
            {"path": str(PARENT), "file_sha": PARENT_SHA},
            {"path": str(SOURCE_PROOF), "file_sha": SOURCE_PROOF_SHA},
            {"path": str(audit_path), "file_sha": file_sha(audit_path)},
            outputs["going_changes"],
        ],
        "rows": len(rows),
        "columns": len(rows.columns),
        "eligible_rows": parent["eligible_rows"],
        "latest_rows": parent["latest_rows"],
        "latest_races": parent["latest_races"],
        "all_other_209_columns_cells_dtypes_order_identical": True,
        "changed_rows": len(trace),
        "changed_races": trace.race_id.nunique(),
        "latest_weight_training_allowed": False,
        "latest_formal_past_source_allowed": False,
        "historical_point_in_time_proven": False,
        "automatic_adoption": False,
        "started_at": started,
        "observed_at": dt.datetime.now(dt.UTC).isoformat(),
        "HTTP": 0,
        "database_connections": 0,
        "fits": 0,
        "old_artifact_writes": 0,
    }
    value["manifest_sha"] = identity(value)
    _write_json(destination / "manifest.json", value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    value = prepare(args.out)
    print(
        json.dumps({"status": value["status"], "manifest_sha": value["manifest_sha"]})
    )


if __name__ == "__main__":
    main()
