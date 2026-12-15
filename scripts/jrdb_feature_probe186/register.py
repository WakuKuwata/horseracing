"""Freeze eight hypotheses before any new fit or performance selection."""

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

from . import cycle, evaluate, features, runner

ROOT = Path(__file__).resolve().parents[2]


def parent_references(path, arm, years=range(2021, 2027)):
    module = R182 if arm == "C112" else R185
    old = module.validate_registration(path)
    refs = {}
    for year in years:
        for seed in range(1, (15 if year == 2026 else 3) + 1):
            job = {"arm": arm, "year": year, "seed": seed}
            done = module.completed_job(old, job, replay=False)
            runner.require(done is not None, "PARENT_MODEL_MISSING")
            key = module.job_id(job)
            receipt = Path(old["artifact_root"]) / ("completed/" + key + ".json")
            refs[key] = runner.file_sha(receipt)
    return old, {
        "registration_path": str(path),
        "registration_file_sha": runner.file_sha(path),
        "registration_sha": old["registration_sha"],
        "receipts": refs,
    }


def register(dataset_root, output_root):
    manifest_path = Path(dataset_root).absolute() / "manifest.json"
    proof = runner.sealed(runner.read(manifest_path), "manifest_sha")
    runner.require(proof["status"] == "DATA_READY", "QUALIFIED_DATA_REQUIRED")
    decoder_paths = {str(p) for p in features.DECODER_DEPENDENCY_PATHS}
    decoder_hashes = proof["decoder_dependency_hashes"]
    runner.require(
        set(decoder_hashes) == decoder_paths
        and all(runner.file_sha(p) == h for p, h in decoder_hashes.items())
        and proof["script_sha"] == runner.file_sha(features.__file__),
        "DATA_DECODER_SOURCE_CHANGED",
    )
    data = proof["dataset"]
    runner.require(set(data) == set(runner.ARMS), "DATA_ARMS_CHANGED")
    one = next(iter(data.values()))
    frame = pd.read_parquet(one["path"])
    for arm in runner.ARMS:
        item = data[arm]
        recipe = runner.RECIPES[arm]
        runner.require(
            item["path"] == one["path"]
            and item["file_sha"] == one["file_sha"]
            and runner.file_sha(item["path"]) == item["file_sha"]
            and item["numeric"] == recipe["numeric"]
            and item["categorical"] == recipe["categorical"],
            "DATA_RECIPE_CHANGED",
        )
    old182, baseline = parent_references(
        ROOT / "artifacts/jrdb-feature-probe182/training/registration.json", "C112"
    )
    old185, blend = parent_references(
        ROOT / "artifacts/jrdb-feature-probe185/training/registration.json", "P128"
    )
    runner.require(
        old182["registration_sha"]
        == "02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9"
        and old185["registration_sha"]
        == "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585",
        "PARENT_REGISTRATION_CHANGED",
    )
    parent_data = old185["dataset"]["P128"]
    runner.require(
        runner.file_sha(parent_data["path"]) == parent_data["file_sha"],
        "PARENT_DATA_CHANGED",
    )
    parent = pd.read_parquet(parent_data["path"])
    runner.require(
        frame[list(parent)].equals(parent)
        and _eligible(frame)[list(parent)].equals(_eligible(parent)),
        "EXISTING_CELLS_CHANGED",
    )
    runner.require(
        len(frame) == 937475 and len(_eligible(frame)) == 895515, "POPULATION_CHANGED"
    )
    auto_path = ROOT / "config/jrdb-morning184.json"
    automatic, _, _ = morning.load_settings(auto_path)
    sources = dict(old185["code_hashes"])
    sources.update(decoder_hashes)
    for module in (features, runner, evaluate, cycle, bootstrap, metrics):
        path = str(Path(module.__file__).resolve())
        sources[path] = runner.file_sha(path)
    sources[str(Path(__file__).resolve())] = runner.file_sha(__file__)
    value = {
        "experiment_contract_version": "jrdb-feature-probe186-v1",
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
        "recipes": runner.RECIPES,
        "limits": runner.LIMITS,
        "stages": runner.STAGES,
        "weight_definition": runner.WEIGHT_DEFINITION,
        "smoke_reserved_starts": runner.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": runner.SMOKE_RESERVED_SECONDS,
        "evaluation_gate": evaluate.GATE,
        "blend_definitions": evaluate.BLENDS,
        "baseline": baseline,
        "blend_parent": blend,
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
            "fit_patterns": 6,
            "blend_patterns": 2,
            "maximum_actual_fits": 75,
        }
    )


if __name__ == "__main__":
    main()
