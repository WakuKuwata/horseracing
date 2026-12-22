"""Register three fixed192 hypotheses and immutable current-CLR parents before fits."""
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
from scripts.jrdb_morning184 import common as morning
from scripts.jrdb_production191 import model as adopted
from scripts.jrdb_race_probe190 import objective, runner as R190
from scripts.jrdb_race_probe190.register import parent_references

from . import cycle, evaluate, features, smoke, runner as R

ROOT = Path(__file__).resolve().parents[2]
PARENT_SHAS = {
    "native112": "02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9",
    "CLR": "b9bb520ac8d0ae906e5843c3451fa68f83504cb87a83ac7a25ab6e2f3298fa1d",
}


def validate_population(frame, parent):
    R.require(
        len(parent.columns) == 190
        and list(frame) == list(parent) + list(features.W_NUM) + list(features.OPP_NUM)
        and frame[list(parent)].equals(parent)
        and _eligible(frame)[list(parent)].equals(_eligible(parent)),
        "EXISTING190_CELLS_CHANGED",
    )
    R.require(len(frame) == 937475 and len(_eligible(frame)) == 895515, "POPULATION_CHANGED")


def register(dataset_root, output_root):
    manifest_path = R.regular(Path(dataset_root).absolute() / "manifest.json")
    proof = R.sealed(R.read(manifest_path), "manifest_sha")
    R.require(
        proof["status"] == "DATA_READY" and proof["schema_sha"] == features.SCHEMA_SHA
        and identity_sha(proof["definition"]) == identity_sha(features.DEFINITION),
        "QUALIFIED_DATA_REQUIRED",
    )
    R.require(
        set(proof["code_hashes"]) == features.required_code_paths()
        and all(R.file_sha(p) == h for p, h in proof["code_hashes"].items()),
        "DATA_BUILDER_SOURCE_CHANGED",
    )
    common = proof["dataset"]
    R.require(R.file_sha(R.regular(common["path"])) == common["file_sha"], "DATASET_CHANGED")
    for field in ("raw_source_audit", "opponent_events", "formal_labels"):
        ref = proof[field]
        R.require(R.file_sha(R.regular(ref["path"])) == ref["file_sha"], "FEATURE_LINEAGE_CHANGED")
    frame = pd.read_parquet(common["path"])
    old182, baseline = parent_references(
        ROOT / "artifacts/jrdb-feature-probe182/training/registration.json", R182,
        ["C112"], years=range(2020, 2027),
    )
    old190, control = parent_references(
        ROOT / "artifacts/jrdb-race-probe190/training/registration.json", R190,
        ["CLR"], years=range(2021, 2027),
    )
    R.require(baseline["registration_sha"] == PARENT_SHAS["native112"]
              and control["registration_sha"] == PARENT_SHAS["CLR"], "PARENT_REGISTRATION_CHANGED")
    parent_data = old190["dataset"]["CLR"]
    R.require(R.file_sha(parent_data["path"]) == parent_data["file_sha"], "PARENT_DATA_CHANGED")
    validate_population(frame, pd.read_parquet(parent_data["path"]))
    auto_path = ROOT / "config/jrdb-morning184.json"
    automatic, current, _ = morning.load_settings(auto_path)
    R.require(current.get("deployment_release") == "source-adoption191", "CURRENT_CLR191_RELEASE_REQUIRED")
    descriptor = current["jrdb_clr_adoption"]
    promotion = adopted.validate_promotion(descriptor)
    R.require(promotion["model_version"] == adopted.MODEL_VERSION
              and promotion["registration_sha"] == control["registration_sha"]
              and promotion["weights"] == {"win112": .5, "winCLR": .5}
              and promotion["parent112_adoption"] == current["jrdb112_adoption"],
              "CURRENT_CLR_PARENT_BINDING_CHANGED")
    guard_path = ROOT / "artifacts/jrdb-clr-probe192/before-research.json"
    guard = R.sealed(R.read(guard_path), "guard_sha")
    R.require(all(R.file_sha(p) == h for p, h in guard["pins"].items()), "PRESERVED_ORIGINAL_CHANGED")
    sources = {**old182["code_hashes"], **old190["code_hashes"], **proof["code_hashes"]}
    for module in (features, objective, R, evaluate, cycle, smoke, bootstrap, metrics):
        path = str(Path(module.__file__).resolve())
        sources[path] = R.file_sha(path)
    sources[str(Path(__file__).resolve())] = R.file_sha(__file__)
    data = {arm: {**common, "numeric": list(R.RECIPES[arm]["numeric"]),
                  "categorical": list(R.RECIPES[arm]["categorical"])} for arm in R.ARMS}
    value = {
        "experiment_contract_version": "jrdb-clr-probe192-v1",
        "source_contract_version": VERSION, "source_contract_sha": CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "artifact_root": str(Path(output_root).absolute()),
        "dataset": data, "dataset_manifest_path": str(manifest_path),
        "dataset_manifest_file_sha": R.file_sha(manifest_path),
        "runtime": old190["runtime"], "params": R.FIXED_PARAMS, "rounds": R.ROUNDS,
        "conditional_objective_profile": objective.PROFILE,
        "round_policy": R.ROUND_POLICY, "recipes": R.RECIPES, "limits": R.LIMITS,
        "stages": R.STAGES, "weight_definition": R.WEIGHT_DEFINITION,
        "smoke_reserved_starts": R.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": R.SMOKE_RESERVED_SECONDS,
        "evaluation_gate": evaluate.GATE, "blend_definitions": evaluate.BLENDS,
        "control_definition": evaluate.CONTROL_DEFINITION,
        "baseline": baseline, "blend_parent": control,
        "feature_definition": proof["definition"], "feature_schema_sha": features.SCHEMA_SHA,
        "feature_source_audit": proof["raw_source_audit"], "opponent_events": proof["opponent_events"],
        "formal_labels": proof["formal_labels"],
        "current_clr_promotion": descriptor,
        "production_snapshot": production_snapshot(),
        "morning_snapshot": {"settings_path": str(auto_path), "settings_file_sha": R.file_sha(auto_path),
                             "code_hashes": automatic["code_hashes"]},
        "before_research_path": str(guard_path),
        "before_research_file_sha": R.file_sha(guard_path),
        "before_research_guard_sha": guard["guard_sha"],
        "code_hashes": sources, "historical_revised": True, "unseen_holdout": False,
        "multiplicity_adjusted_for_this_family": True,
        "multiplicity_adjusted_for_prior_research": False,
        "historical_point_in_time_proven": False, "prospective_improvement_proven": False,
        "automatic_adoption": False, "HTTP": 0, "database_connections": 0, "database_writes": 0,
    }
    value["registration_sha"] = identity_sha(value)
    path = ArtifactStore(output_root).write_json("registration.json", value)
    R.validate_registration(path)
    return path, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path, value = register(args.dataset_root, args.out)
    print({"status": "REGISTERED", "path": str(path), "registration_sha": value["registration_sha"]})


if __name__ == "__main__":
    main()
