"""Freeze193 data, code, dated training windows and existing production parents."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_eval import bootstrap, metrics
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

from scripts.jrdb_feature_probe181.register import production_snapshot
from scripts.jrdb_feature_probe182 import runner as R182
from scripts.jrdb_morning184 import common as morning
from scripts.jrdb_production191 import model as adopted
from scripts.jrdb_race_probe190 import objective, runner as R190
from scripts.jrdb_race_probe190.register import parent_references

ROOT = Path(__file__).resolve().parents[2]
SAFE_ROOT = ROOT / "artifacts/jrdb-refresh193"


def merge_code_hashes(*mappings):
    result = {}
    for mapping in mappings:
        for path, digest in mapping.items():
            if path in result and result[path] != digest:
                raise ValueError("193_SOURCE_PIN_COLLISION")
            result[path] = digest
    return result


def register(dataset_root, output_root):
    from . import capture, cycle, dataset, evaluate as E, runner as R

    manifest_path = R.regular(Path(dataset_root).absolute() / "manifest.json")
    proof = R.sealed(R.read(manifest_path), "manifest_sha")
    R.require(proof["status"] == "DATA_READY", "193_QUALIFIED_DATA_REQUIRED")
    common = proof["dataset"]
    R.require(
        R.file_sha(R.regular(common["path"])) == common["file_sha"],
        "193_DATASET_CHANGED",
    )
    R.require(
        proof["code_hashes"]
        and all(R.file_sha(p) == h for p, h in proof["code_hashes"].items()),
        "193_DATA_BUILDER_CHANGED",
    )
    source_proofs = proof["source_proofs"]
    R.require(
        isinstance(source_proofs, list) and len(source_proofs) >= 3,
        "193_SOURCE_PROOFS_REQUIRED",
    )
    for item in source_proofs:
        R.require(
            R.file_sha(R.regular(item["path"])) == item["file_sha"],
            "193_SOURCE_PROOF_CHANGED",
        )
    frame = pd.read_parquet(common["path"])
    parent_manifest_path = ROOT / "artifacts/jrdb-clr-probe192/dataset/manifest.json"
    parent_manifest = R.sealed(R.read(parent_manifest_path), "manifest_sha")
    parent_path = Path(parent_manifest["dataset"]["path"])
    R.require(
        R.file_sha(parent_path) == parent_manifest["dataset"]["file_sha"],
        "193_PARENT192_CHANGED",
    )
    parent = pd.read_parquet(parent_path)
    R.require(
        len(parent) == 937475
        and len(parent.columns) == 210
        and list(frame) == list(parent)
        and frame.iloc[: len(parent)]
        .reset_index(drop=True)
        .equals(parent.reset_index(drop=True))
        and len(frame) > len(parent),
        "193_OLD192_CELLS_OR_ORDER_CHANGED",
    )
    old182, baseline = parent_references(
        ROOT / "artifacts/jrdb-feature-probe182/training/registration.json",
        R182,
        ["C112"],
        years=[2026],
    )
    old190, control = parent_references(
        ROOT / "artifacts/jrdb-race-probe190/training/registration.json",
        R190,
        ["CLR"],
        years=[2026],
    )
    auto_path = ROOT / "config/jrdb-morning184.json"
    automatic, current, _ = morning.load_settings(auto_path)
    R.require(
        current["deployment_release"] == "source-adoption191", "193_CURRENT191_REQUIRED"
    )
    descriptor = current["jrdb_clr_adoption"]
    promotion = adopted.validate_promotion(descriptor)
    R.require(
        promotion["model_version"] == adopted.MODEL_VERSION
        and promotion["registration_sha"] == control["registration_sha"]
        and promotion["weights"] == {"win112": 0.5, "winCLR": 0.5}
        and promotion["parent112_adoption"] == current["jrdb112_adoption"],
        "193_CURRENT_PARENTS_DIFFER",
    )
    guard_path = SAFE_ROOT / "before-research.json"
    guard = R.sealed(R.read(guard_path), "guard_sha")
    R.require(
        guard["count"] == len(guard["protected_files"]) == 16677
        and all(R.file_sha(p) == h for p, h in guard["protected_files"].items()),
        "193_OLD_RESEARCH_OR_PRODUCTION_CHANGED",
    )
    sources = merge_code_hashes(
        old182["code_hashes"], old190["code_hashes"], proof["code_hashes"]
    )
    for module in (capture, cycle, dataset, E, R, objective, bootstrap, metrics):
        path = str(Path(module.__file__).resolve())
        sources[path] = R.file_sha(path)
    sources[str(Path(__file__).resolve())] = R.file_sha(__file__)
    data = {
        arm: {
            **common,
            "numeric": list(R.RECIPES[arm]["numeric"]),
            "categorical": list(R.RECIPES[arm]["categorical"]),
        }
        for arm in R.ARMS
    }
    value = {
        "experiment_contract_version": "jrdb-refresh193-v1",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "artifact_root": str(Path(output_root).absolute()),
        "dataset": data,
        "dataset_manifest_path": str(manifest_path),
        "dataset_manifest_file_sha": R.file_sha(manifest_path),
        "source_proofs": source_proofs,
        "feature_definition": proof["definition"],
        "feature_schema_sha": proof["schema_sha"],
        "runtime": R.runtime(),
        "params": R.FIXED_PARAMS,
        "rounds": R.ROUNDS,
        "conditional_objective_profile": objective.PROFILE,
        "round_policy": R.ROUND_POLICY,
        "recipes": R.RECIPES,
        "limits": R.LIMITS,
        "cohorts": R.COHORTS,
        "weight_definition": R.WEIGHT_DEFINITION,
        "smoke_reserved_starts": R.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": R.SMOKE_RESERVED_SECONDS,
        "evaluation_gate": E.GATE,
        "blend_definitions": E.BLENDS,
        "control_definition": E.CONTROL_DEFINITION,
        "baseline": baseline,
        "blend_parent": control,
        "current_clr_promotion": descriptor,
        "production_snapshot": production_snapshot(),
        "morning_snapshot": {
            "settings_path": str(auto_path),
            "settings_file_sha": R.file_sha(auto_path),
            "code_hashes": automatic["code_hashes"],
        },
        "before_research_path": str(guard_path),
        "before_research_file_sha": R.file_sha(guard_path),
        "before_research_guard_sha": guard["guard_sha"],
        "code_hashes": sources,
        "historical_revised": True,
        "unseen_holdout": False,
        "historical_point_in_time_proven": False,
        "prospective_improvement_proven": False,
        "multiplicity_adjusted_for_this_family": True,
        "multiplicity_adjusted_for_prior_research": False,
        "automatic_adoption": False,
        "HTTP": 0,
        "database_connections": 0,
        "database_writes": 0,
        "latest_quote_status": E.GATE["latest_quote"],
        "latest_input_and_score_provisional": True,
    }
    value["registration_sha"] = identity_sha(value)
    path = ArtifactStore(output_root, owner_root=ROOT).write_json(
        "registration.json", value
    )
    R.validate_registration(path)
    return path, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=SAFE_ROOT / "dataset")
    parser.add_argument("--out", type=Path, default=SAFE_ROOT / "training")
    args = parser.parse_args()
    path, value = register(args.dataset_root, args.out)
    print(
        {
            "status": "REGISTERED",
            "path": str(path),
            "registration_sha": value["registration_sha"],
        }
    )


if __name__ == "__main__":
    main()
