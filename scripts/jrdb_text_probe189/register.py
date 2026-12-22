"""Freeze five text189 parent hypotheses and six train-only projection years."""

from __future__ import annotations

import argparse
import datetime as dt
import json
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
from scripts.jrdb_feature_probe186 import runner as R186
from scripts.jrdb_morning184 import common as morning

from . import cycle, evaluate, features, runner, transforms

ROOT = Path(__file__).resolve().parents[2]
PARENT_SHAS = {
    "native112": "02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9",
    "P128": "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585",
    "regularized": "3fd9e841d7f9ddee66480fc901d862fdb38ec95e3476eec5f774cb3bc3ee7586",
}


def parent_references(path, module, arms):
    old = module.validate_registration(path)
    refs = {}
    for arm in arms:
        for year in range(2021, 2027):
            for seed in range(1, (15 if year == 2026 else 3) + 1):
                job = {"arm": arm, "year": year, "seed": seed}
                runner.require(module.completed_job(old, job, replay=False) is not None,
                               "PARENT_MODEL_MISSING")
                key = module.job_id(job)
                receipt = Path(old["artifact_root"]) / f"completed/{key}.json"
                refs[key] = runner.file_sha(receipt)
    return old, {
        "registration_path": str(path), "registration_file_sha": runner.file_sha(path),
        "registration_sha": old["registration_sha"], "receipts": refs,
    }


def transform_references(manifest_path, year_paths):
    runner.require(set(year_paths) == set(map(str, range(2021, 2027))),
                   "ALL_SIX_TRANSFORM_YEARS_REQUIRED")
    refs, files = {}, {}
    for year in range(2021, 2027):
        path = runner.regular(year_paths[str(year)])
        digest = runner.file_sha(path)
        proof = runner.sealed(runner.read(path), "manifest_sha")
        runner.require(proof["year"] == year and proof["methods"] == list(transforms.METHODS),
                       "TRANSFORM_YEAR_METHODS_CHANGED")
        transforms.load_year(path, expected_file_sha=digest, dataset_manifest_path=manifest_path)
        refs[str(year)] = {"manifest_path": str(path), "file_sha": digest}
        files[str(path)] = digest
        for block in [proof["keys"], *proof["files"].values(), *proof["receipts"].values()]:
            files[block["path"]] = block["file_sha"]
        for block in proof["receipts"].values():
            receipt = runner.read(block["path"])
            for name in ("estimator", "projections"):
                files[receipt[name + "_path"]] = receipt[name + "_file_sha"]
        files[proof["embedding_manifest_path"]] = proof["embedding_manifest_file_sha"]
    return refs, files


def register(dataset_root, output_root, year_paths):
    manifest_path = runner.regular(Path(dataset_root).absolute() / "manifest.json")
    proof = runner.sealed(runner.read(manifest_path), "manifest_sha")
    runner.require(proof["status"] == "DATA_READY" and proof["schema_sha"] == features.SCHEMA_SHA,
                   "QUALIFIED_DATA_REQUIRED")
    runner.require(set(proof["code_hashes"]) == features.required_code_paths()
                   and all(runner.file_sha(p) == h for p, h in proof["code_hashes"].items()),
                   "DATA_BUILDER_SOURCE_CHANGED")
    for block in (proof["dataset"], proof["documents"], proof["lineage"]):
        runner.require(runner.file_sha(runner.regular(block["path"])) == block["file_sha"],
                       "DATASET_CHANGED")
    common = proof["dataset"]
    frame = pd.read_parquet(common["path"])
    runner.require(len(frame.columns) == 177 and set(features.META_NUM + (features.TEXT_SHA,)) <= set(frame),
                   "FEATURE_DATASET_SCHEMA_CHANGED")
    data = {
        arm: {**common, "numeric": list(runner.RECIPES[arm]["numeric"]),
              "categorical": list(runner.RECIPES[arm]["categorical"])}
        for arm in runner.ARMS
    }
    old182, baseline = parent_references(
        ROOT / "artifacts/jrdb-feature-probe182/training/registration.json", R182, ["C112"]
    )
    old185, blend = parent_references(
        ROOT / "artifacts/jrdb-feature-probe185/training/registration.json", R185, ["P128"]
    )
    old186 = R186.validate_registration(ROOT / "artifacts/jrdb-feature-probe186/training/registration.json")
    runner.require(baseline["registration_sha"] == PARENT_SHAS["native112"]
                   and blend["registration_sha"] == PARENT_SHAS["P128"]
                   and old186["registration_sha"] == PARENT_SHAS["regularized"],
                   "PARENT_REGISTRATION_CHANGED")
    parent_data = old185["dataset"]["P128"]
    runner.require(runner.file_sha(parent_data["path"]) == parent_data["file_sha"], "PARENT_DATA_CHANGED")
    parent = pd.read_parquet(parent_data["path"])
    runner.require(frame[list(parent)].equals(parent)
                   and _eligible(frame)[list(parent)].equals(_eligible(parent)), "EXISTING_CELLS_CHANGED")
    runner.require(len(frame) == 937475 and len(_eligible(frame)) == 895515, "POPULATION_CHANGED")
    text_refs, artifact_files = transform_references(manifest_path, year_paths)
    auto_path = ROOT / "config/jrdb-morning184.json"
    automatic, current, _ = morning.load_settings(auto_path)
    runner.require(current.get("deployment_release") == "source-adoption187", "CURRENT_B50_RELEASE_REQUIRED")
    descriptor = current["jrdb_b50_adoption"]
    promotion_path = runner.regular(descriptor["promotion_path"])
    runner.require(runner.file_sha(promotion_path) == descriptor["promotion_file_sha"],
                   "CURRENT_B50_PROMOTION_CHANGED")
    promotion = runner.sealed(runner.read(promotion_path), "promotion_sha")
    runner.require(
        promotion["model_version"] == "mev-ens15-native187-b50-v1"
        and promotion["weights"] == {"win112": 0.5, "win128": 0.5}
        and promotion["parent128_registration_sha"] == blend["registration_sha"]
        and promotion["registration_sha"] == old186["registration_sha"]
        and promotion["parent112_adoption"] == current["jrdb112_adoption"],
        "CURRENT_B50_PARENT_BINDING_CHANGED",
    )
    parent112 = runner.sealed(runner.read(current["jrdb112_adoption"]["promotion_path"]), "promotion_sha")
    runner.require(parent112["registration_sha"] == baseline["registration_sha"],
                   "CURRENT112_PARENT_BINDING_CHANGED")
    sources = {**old182["code_hashes"], **old185["code_hashes"], **old186["code_hashes"], **proof["code_hashes"]}
    for module in (features, transforms, runner, evaluate, cycle, bootstrap, metrics):
        path = str(Path(module.__file__).resolve())
        sources[path] = runner.file_sha(path)
    sources[str(Path(__file__).resolve())] = runner.file_sha(__file__)
    value = {
        "experiment_contract_version": "jrdb-text-probe189-v1",
        "source_contract_version": VERSION, "source_contract_sha": CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "artifact_root": str(Path(output_root).absolute()), "dataset": data,
        "dataset_manifest_path": str(manifest_path), "dataset_manifest_file_sha": runner.file_sha(manifest_path),
        "runtime": old185["runtime"], "params": runner.FIXED_PARAMS, "rounds": runner.ROUNDS,
        "recipes": runner.RECIPES, "limits": runner.LIMITS, "stages": runner.STAGES,
        "weight_definition": runner.WEIGHT_DEFINITION,
        "smoke_reserved_starts": runner.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": runner.SMOKE_RESERVED_SECONDS,
        "evaluation_gate": evaluate.GATE, "blend_definitions": evaluate.BLENDS,
        "control_definition": evaluate.CONTROL_DEFINITION,
        "baseline": baseline, "blend_parent": blend, "current_b50_promotion": descriptor,
        "transforms": text_refs, "transform_artifact_files": artifact_files,
        "text_source_definition": proof["definition"], "text_schema_sha": features.SCHEMA_SHA,
        "production_snapshot": production_snapshot(),
        "morning_snapshot": {"settings_path": str(auto_path), "settings_file_sha": runner.file_sha(auto_path),
                             "code_hashes": automatic["code_hashes"]},
        "code_hashes": sources, "historical_revised": True, "unseen_holdout": False,
        "multiplicity_adjusted_for_prior_research": False, "historical_point_in_time_proven": False,
        "complete_anonymization_proven": False, "prospective_improvement_proven": False,
        "automatic_adoption": False, "HTTP": 0, "database_connections": 0, "database_writes": 0,
    }
    value["registration_sha"] = identity_sha(value)
    path = ArtifactStore(output_root).write_json("registration.json", value)
    runner.validate_registration(path)
    return path, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transforms", type=Path, required=True,
                        help="JSON object mapping each year2021–2026 to its frozen transform manifest path")
    args = parser.parse_args()
    year_paths = json.loads(runner.regular(args.transforms).read_bytes())
    path, value = register(args.dataset_root, args.out, year_paths)
    print(json.dumps({"status": "REGISTERED", "path": str(path),
                      "registration_sha": value["registration_sha"], "screen_new_fits": 45,
                      "maximum_actual_fits": 87, "maximum_charged_starts": 93}))


if __name__ == "__main__":
    main()
