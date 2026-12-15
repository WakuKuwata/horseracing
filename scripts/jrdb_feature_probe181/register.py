"""Fix a separate 181 experiment after data qualification, without production changes."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
from horseracing_eval import bootstrap, metrics
from horseracing_eval import source_exclusive180 as serving_contract
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180 import runner as incumbent
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

from . import cycle, evaluate, features, runner

ROOT = Path(__file__).resolve().parents[2]


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    value = json.loads(Path(path).read_bytes())
    require(isinstance(value, dict), "OBJECT_REQUIRED")
    return value


def production_snapshot():
    config, policy = ROOT / "config/source-exclusive-model180.json", ROOT / "config/source-operations.json"
    value = read(config)
    require(value.get("status") == "ACTIVE", "PRODUCTION_NOT_ACTIVE")
    quality = read(value["quality_path"])
    serving_contract.validate_activation(
        value, policy=serving_contract.load_policy(policy), quality=quality,
        quality_file_sha=incumbent.file_sha(value["quality_path"]),
        day=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date(),
    )
    require(all(incumbent.file_sha(p) == h for p, h in value["code_hashes"].items()), "PRODUCTION_PIN_CHANGED")
    return {
        "config_path": str(config), "config_file_sha": incumbent.file_sha(config),
        "policy_path": str(policy), "policy_file_sha": incumbent.file_sha(policy),
        "activation_sha": value["activation_sha"], "code_hashes": value["code_hashes"],
    }


def register(*, dataset_root, output_root, baseline_registration):
    root, destination = Path(dataset_root).absolute(), Path(output_root).absolute()
    old = incumbent.validate_registration(baseline_registration)
    proof = read(root / "manifest.json")
    require(
        proof.get("status") == "DATA_READY"
        and proof.get("source_contract_sha") == CONTRACT_SHA
        and proof.get("source_contract_version") == VERSION
        and proof.get("schema_sha") == features.SCHEMA_SHA
        and proof.get("script_sha") == incumbent.file_sha(features.__file__)
        and proof.get("base_file_sha") == old["rows_file_sha"]
        and isinstance(proof.get("base_rows"), int)
        and proof.get("legacy_mapping_reads") == 0
        and proof.get("legacy_derived_shard_reads") == 0
        and proof.get("HTTP") == proof.get("database_reads") == proof.get("database_writes") == proof.get("fits") == 0,
        "QUALIFIED_DATASET_REQUIRED",
    )
    require(incumbent.file_sha(root / "lineage.json") == proof["lineage_sha"] and incumbent.file_sha(root / "raw-source-audit.json") == proof["raw_source_audit_sha"], "DATASET_PROOF_CHANGED")
    base = pd.read_parquet(old["rows_path"])
    require(len(base) == proof["base_rows"], "BASE_ROW_COUNT_CHANGED")
    data = proof["files"]
    for group, extra, categorical in (("P", features.P_FEATURES, ()), ("T", features.T_FEATURES, features.T_CATEGORICAL)):
        info = data[group]
        require(incumbent.file_sha(info["path"]) == info["file_sha"] and info["rows"] == len(base), "DATASET_BYTES_OR_ROWS_CHANGED")
        frame = pd.read_parquet(info["path"])
        require(frame[list(base)].equals(base), "BASE_COLUMNS_CHANGED")
        require(set(frame) == set(base) | set(extra) and info["numeric"] == [x for x in extra if x not in categorical] and info["categorical"] == list(categorical), "ADDITION_SCHEMA_CHANGED")
        require(incumbent._eligible(frame)[list(base)].equals(incumbent._eligible(base)), "ELIGIBLE_POPULATION_CHANGED")
        del frame
    del base
    # Saved baseline receipts are pinned before candidate performances are read.
    refs = {}
    old_root = Path(old["artifact_root"])
    for head, years, seeds in (("win77", range(2021, 2026), 3), ("win77", [2026], 15), ("win100", [2026], 15)):
        for year in years:
            for seed in range(1, seeds + 1):
                key = f"{head}/year={year}/seed={seed}"
                path = old_root / ("completed/" + key + ".json")
                done = read(path)
                require(done["status"] == "COMPLETED" and done["registration_sha"] == old["registration_sha"] and done["receipt_sha"] == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"}), "BASELINE_RECEIPT_NOT_READY")
                require(all(incumbent.file_sha(old_root / p) == h for p, h in done["files"].items()), "BASELINE_BYTES_CHANGED")
                refs[key] = incumbent.file_sha(path)
    sources = dict(old["code_hashes"])
    for module in (features, runner, evaluate, cycle, bootstrap, metrics):
        path = str(Path(module.__file__).resolve())
        sources[path] = incumbent.file_sha(path)
    sources[str(Path(__file__).resolve())] = incumbent.file_sha(__file__)
    value = {
        "experiment_contract_version": "jrdb-feature-probe181-v1",
        "source_contract_version": VERSION, "source_contract_sha": CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "artifact_root": str(destination), "dataset": data,
        "dataset_manifest_path": str(root / "manifest.json"),
        "dataset_manifest_file_sha": incumbent.file_sha(root / "manifest.json"),
        "feature_schema_sha": features.SCHEMA_SHA,
        "runtime": incumbent.runtime(), "params": incumbent.FIXED_PARAMS,
        "rounds": runner.ROUNDS, "limits": runner.LIMITS, "stages": runner.STAGES,
        "smoke_reserved_starts": runner.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": runner.SMOKE_RESERVED_SECONDS,
        "evaluation_gate": evaluate.GATE,
        "baseline": {"registration_path": str(Path(baseline_registration).absolute()),
                     "registration_file_sha": incumbent.file_sha(baseline_registration),
                     "registration_sha": old["registration_sha"], "receipts": refs},
        "production_snapshot": production_snapshot(), "code_hashes": sources,
        "historical_revised": True, "historical_point_in_time_proven": False,
        "prospective_improvement_proven": False, "automatic_adoption": False,
        "HTTP": 0, "database_connections": 0, "database_writes": 0,
    }
    value["registration_sha"] = identity_sha(value)
    path = ArtifactStore(destination).write_json("registration.json", value)
    runner.validate_registration(path)
    return path, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-registration", type=Path, required=True)
    args = parser.parse_args()
    path, value = register(dataset_root=args.dataset_root, output_root=args.out,
                           baseline_registration=args.baseline_registration)
    print(json.dumps({"status": "REGISTERED", "path": str(path), "registration_sha": value["registration_sha"],
                      "maximum_new_fits": 48, "baseline_seed_receipts": len(value["baseline"]["receipts"])}))


if __name__ == "__main__":
    main()
