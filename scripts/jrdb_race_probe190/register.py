"""Freeze three race-objective/relative-feature hypotheses before any new fit or selection."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_eval import bootstrap, metrics
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.runner import _eligible

from scripts.jrdb_feature_probe181.register import production_snapshot
from scripts.jrdb_feature_probe182 import runner as R182
from scripts.jrdb_feature_probe185 import runner as R185
from scripts.jrdb_morning184 import common as morning

from . import cycle, evaluate, features, objective, runner

ROOT = Path(__file__).resolve().parents[2]
PARENT_SHAS = {
    "native112": "02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9",
    "P128": "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585",
    "promotion_lineage186": "3fd9e841d7f9ddee66480fc901d862fdb38ec95e3476eec5f774cb3bc3ee7586",
}


def parent_references(path, module, arms, years=range(2021, 2027)):
    old = module.validate_registration(path)
    refs = {}
    for arm in arms:
        for year in years:
            for seed in range(1, (15 if year == 2026 else 3) + 1):
                job = {"arm": arm, "year": year, "seed": seed}
                done = module.completed_job(old, job, replay=False)
                runner.require(done is not None, "PARENT_MODEL_MISSING")
                key = module.job_id(job)
                receipt = Path(old["artifact_root"]) / f"completed/{key}.json"
                refs[key] = runner.file_sha(receipt)
    return old, {
        "registration_path": str(path),
        "registration_file_sha": runner.file_sha(path),
        "registration_sha": old["registration_sha"],
        "receipts": refs,
    }


def validate_population(frame, parent):
    runner.require(
        len(parent.columns) == 172
        and list(frame) == list(parent) + list(features.R_NUM)
        and frame[list(parent)].equals(parent)
        and _eligible(frame)[list(parent)].equals(_eligible(parent)),
        "EXISTING_CELLS_CHANGED",
    )
    runner.require(
        len(frame) == 937475 and len(_eligible(frame)) == 895515, "POPULATION_CHANGED"
    )


def register(dataset_root, output_root):
    manifest_path = runner.regular(Path(dataset_root).absolute() / "manifest.json")
    proof = runner.sealed(runner.read(manifest_path), "manifest_sha")
    runner.require(
        proof["status"] == "DATA_READY" and proof["schema_sha"] == features.SCHEMA_SHA,
        "QUALIFIED_DATA_REQUIRED",
    )
    runner.require(
        set(proof["code_hashes"]) == features.required_code_paths()
        and all(runner.file_sha(p) == h for p, h in proof["code_hashes"].items()),
        "DATA_BUILDER_SOURCE_CHANGED",
    )
    for field in ("roster", "peer_inputs"):
        runner.require(
            runner.file_sha(runner.regular(proof[field]["path"]))
            == proof[field]["file_sha"],
            "FROZEN_PEER_INPUT_CHANGED",
        )
    runner.require(
        runner.file_sha(runner.regular(proof["raw_source_audit_path"]))
        == proof["raw_source_audit_file_sha"],
        "RAW_SOURCE_AUDIT_CHANGED",
    )
    common = proof["dataset"]
    runner.require(
        runner.file_sha(runner.regular(common["path"])) == common["file_sha"],
        "DATASET_CHANGED",
    )
    frame = pd.read_parquet(common["path"])
    runner.require(
        len(frame.columns) == 172 + len(features.R_NUM)
        and set(features.R_NUM) <= set(frame),
        "FEATURE_DATASET_SCHEMA_CHANGED",
    )
    data = {
        arm: {
            **common,
            "numeric": list(runner.RECIPES[arm]["numeric"]),
            "categorical": list(runner.RECIPES[arm]["categorical"]),
        }
        for arm in runner.ARMS
    }
    old182, baseline = parent_references(
        ROOT / "artifacts/jrdb-feature-probe182/training/registration.json",
        R182,
        ["C112"],
    )
    old185, blend = parent_references(
        ROOT / "artifacts/jrdb-feature-probe185/training/registration.json",
        R185,
        ["P128"],
    )
    runner.require(
        baseline["registration_sha"] == PARENT_SHAS["native112"]
        and blend["registration_sha"] == PARENT_SHAS["P128"],
        "PARENT_REGISTRATION_CHANGED",
    )
    parent_data = old185["dataset"]["P128"]
    runner.require(
        runner.file_sha(parent_data["path"]) == parent_data["file_sha"],
        "PARENT_DATA_CHANGED",
    )
    parent = pd.read_parquet(parent_data["path"])
    validate_population(frame, parent)
    auto_path = ROOT / "config/jrdb-morning184.json"
    automatic, current, _ = morning.load_settings(auto_path)
    runner.require(
        current.get("deployment_release") == "source-adoption187",
        "CURRENT_B50_RELEASE_REQUIRED",
    )
    descriptor = current["jrdb_b50_adoption"]
    promotion_path = runner.regular(descriptor["promotion_path"])
    runner.require(
        runner.file_sha(promotion_path) == descriptor["promotion_file_sha"],
        "CURRENT_B50_PROMOTION_CHANGED",
    )
    promotion = runner.sealed(runner.read(promotion_path), "promotion_sha")
    runner.require(
        promotion["model_version"] == "mev-ens15-native187-b50-v1"
        and promotion["weights"] == {"win112": 0.5, "win128": 0.5}
        and promotion["parent128_registration_sha"] == blend["registration_sha"]
        and promotion["registration_sha"] == PARENT_SHAS["promotion_lineage186"]
        and promotion["parent112_adoption"] == current["jrdb112_adoption"],
        "CURRENT_B50_PARENT_BINDING_CHANGED",
    )
    parent112 = runner.sealed(
        runner.read(current["jrdb112_adoption"]["promotion_path"]), "promotion_sha"
    )
    runner.require(
        parent112["registration_sha"] == baseline["registration_sha"],
        "CURRENT112_PARENT_BINDING_CHANGED",
    )
    sources = {**old182["code_hashes"], **old185["code_hashes"], **proof["code_hashes"]}
    for module in (features, objective, runner, evaluate, cycle, bootstrap, metrics):
        path = str(Path(module.__file__).resolve())
        sources[path] = runner.file_sha(path)
    sources[str(Path(__file__).resolve())] = runner.file_sha(__file__)
    value = {
        "experiment_contract_version": "jrdb-race-probe190-v1",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "artifact_root": str(Path(output_root).absolute()),
        "dataset": data,
        "dataset_manifest_path": str(manifest_path),
        "dataset_manifest_file_sha": runner.file_sha(manifest_path),
        "runtime": old185["runtime"],
        "params": runner.FIXED_PARAMS,
        "rounds": runner.ROUNDS,
        "conditional_objective_profile": objective.PROFILE,
        "recipes": runner.RECIPES,
        "limits": runner.LIMITS,
        "stages": runner.STAGES,
        "weight_definition": runner.WEIGHT_DEFINITION,
        "smoke_reserved_starts": runner.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": runner.SMOKE_RESERVED_SECONDS,
        "evaluation_gate": evaluate.GATE,
        "blend_definitions": evaluate.BLENDS,
        "control_definition": evaluate.CONTROL_DEFINITION,
        "baseline": baseline,
        "blend_parent": blend,
        "promotion_lineage186_registration_sha": PARENT_SHAS["promotion_lineage186"],
        "feature_definition": proof["definition"],
        "feature_schema_sha": features.SCHEMA_SHA,
        "peer_roster": proof["roster"],
        "peer_inputs": proof["peer_inputs"],
        "raw_source_audit_path": proof["raw_source_audit_path"],
        "raw_source_audit_file_sha": proof["raw_source_audit_file_sha"],
        "current_b50_promotion": descriptor,
        "production_snapshot": production_snapshot(),
        "morning_snapshot": {
            "settings_path": str(auto_path),
            "settings_file_sha": runner.file_sha(auto_path),
            "code_hashes": automatic["code_hashes"],
        },
        "code_hashes": sources,
        "historical_revised": True,
        "unseen_holdout": False,
        "multiplicity_adjusted_for_prior_research": False,
        "historical_point_in_time_proven": False,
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
    path, value = register(args.dataset_root, args.out)
    print(
        {
            "status": "REGISTERED",
            "path": str(path),
            "registration_sha": value["registration_sha"],
            "screen_new_fits": 27,
            "maximum_actual_fits": 48,
            "maximum_charged_starts": 54,
        }
    )


if __name__ == "__main__":
    main()
