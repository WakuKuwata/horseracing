"""Preregister one P16 extension and one fixed age-weighting alternative."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from horseracing_eval import bootstrap, metrics
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

from scripts.jrdb_feature_probe181.register import production_snapshot
from scripts.jrdb_feature_probe182 import evaluate as old_eval, runner as old_runner
from scripts.jrdb_morning184 import common as morning

from . import cycle, evaluate, features, runner

ROOT = features.ROOT


def register(dataset_root, output_root):
    manifest_path = Path(dataset_root).absolute() / "manifest.json"
    proof = runner.sealed(runner.read(manifest_path), "manifest_sha")
    runner.require(
        proof["status"] == "DATA_READY" and proof["feature_count"] == 128,
        "QUALIFIED_DATASET_REQUIRED",
    )
    old_path = ROOT / features.PARENT_PATHS[4]
    old = old_runner.validate_registration(old_path)
    refs = {}
    for year in range(2021, 2027):
        for seed in range(1, (15 if year == 2026 else 3) + 1):
            job = {"arm": "C112", "year": year, "seed": seed}
            done = old_runner.completed_job(old, job, replay=False)
            runner.require(done is not None, "BASELINE_RECEIPT_REQUIRED")
            key = old_runner.job_id(job)
            path = Path(old["artifact_root"]) / ("completed/" + key + ".json")
            refs[key] = runner.file_sha(path)
    auto_settings = ROOT / "config/jrdb-morning184.json"
    automatic, _, _ = morning.load_settings(auto_settings)
    sources = dict(old["code_hashes"])
    for module in (features, runner, evaluate, cycle, bootstrap, metrics, old_eval):
        path = str(Path(module.__file__).resolve())
        sources[path] = runner.file_sha(path)
    sources[str(Path(__file__).resolve())] = runner.file_sha(__file__)
    value = {
        "experiment_contract_version": "jrdb-feature-probe185-v1",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "artifact_root": str(Path(output_root).absolute()),
        "dataset": proof["dataset"],
        "dataset_manifest_path": str(manifest_path),
        "dataset_manifest_file_sha": runner.file_sha(manifest_path),
        "runtime": old["runtime"],
        "params": old["params"],
        "rounds": runner.ROUNDS,
        "limits": runner.LIMITS,
        "stages": runner.STAGES,
        "smoke_reserved_starts": runner.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": runner.SMOKE_RESERVED_SECONDS,
        "weighting": {
            "P128": "none",
            "PW128": "exp2_age_days_half_life_1826.25_mean_one",
        },
        "weight_definition": runner.WEIGHT_DEFINITION,
        "evaluation_gate": evaluate.GATE,
        "baseline": {
            "registration_path": str(old_path),
            "registration_file_sha": runner.file_sha(old_path),
            "registration_sha": old["registration_sha"],
            "receipts": refs,
        },
        "production_snapshot": production_snapshot(),
        "morning_snapshot": {
            "settings_path": str(auto_settings),
            "settings_file_sha": runner.file_sha(auto_settings),
            "code_hashes": automatic["code_hashes"],
        },
        "parent_anchors": proof["parents"],
        "code_hashes": sources,
        "historical_revised": True,
        "historical_point_in_time_proven": False,
        "unseen_holdout": False,
        "multiplicity_adjusted_for_prior_research": False,
        "prospective_improvement_proven": False,
        "automatic_adoption": False,
        "HTTP": 0,
        "database_connections": 0,
        "database_writes": 0,
    }
    value["registration_sha"] = identity_sha(value)
    path = ArtifactStore(output_root).write_json("registration.json", value)
    runner.validate_registration(path)
    return path, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path, reg = register(args.dataset_root, args.out)
    print(
        {
            "status": "REGISTERED",
            "path": str(path),
            "registration_sha": reg["registration_sha"],
            "maximum_actual_fits": 39,
            "baseline_receipts": len(reg["baseline"]["receipts"]),
        }
    )


if __name__ == "__main__":
    main()
