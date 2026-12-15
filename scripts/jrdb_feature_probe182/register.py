"""Qualify the existing T1 data and freeze a new, isolated 112-column trial."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_eval import bootstrap, metrics
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180 import runner as incumbent
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

from scripts.jrdb_feature_probe181 import evaluate as prior_evaluate
from scripts.jrdb_feature_probe181 import features, register as prior_register, scoring_bridge
from . import cycle, evaluate, runner

ROOT = Path(__file__).resolve().parents[2]
require = runner.require
read = runner.read
file_sha = runner.file_sha
ANCHORS = {
    "artifacts/jrdb-feature-probe181/dataset/manifest.json": "ad3eb5be57c533bf6eeea2e7b1d3aa5f6c88c44a067a747e62da754ce9d9328b",
    "artifacts/jrdb-feature-probe181/reviews/terminal.json": "0524cc877804fcc24fd48d17bf121fe2a1ba0032043f21618b638ab29c8b2c13",
    "artifacts/jrdb-feature-probe181/training/registration.json": "9ee5a7186f42218253687672df15d1b44a17900da62482face24c1d3e1489858",
}


def qualify(baseline_registration):
    old = incumbent.validate_registration(baseline_registration)
    for relative, digest in ANCHORS.items():
        require(file_sha(ROOT / relative) == digest, "PARENT_QUALIFICATION_CHANGED")
    parent_reg = read(ROOT / "artifacts/jrdb-feature-probe181/training/registration.json")
    require(parent_reg["registration_sha"] == "24cdb2a2d68e9290c76daf6bb50ab88ae6087e65d402f9bf0bd129e83f3d757c"
            and parent_reg["registration_sha"] == identity_sha({k: v for k, v in parent_reg.items() if k != "registration_sha"}), "PARENT_REGISTRATION_CHANGED")
    require(all(file_sha(p) == h for p, h in parent_reg["code_hashes"].items()), "PARENT_CODE_CHANGED")
    parent = read(ROOT / "artifacts/jrdb-feature-probe181/dataset/manifest.json")
    terminal = read(ROOT / "artifacts/jrdb-feature-probe181/reviews/terminal.json")
    require(parent["status"] == "DATA_READY" and terminal["status"] == "PASS", "PARENT_NOT_QUALIFIED")
    require(parent["source_contract_sha"] == CONTRACT_SHA and parent["source_contract_version"] == VERSION
            and parent["base_file_sha"] == old["rows_file_sha"]
            and parent["script_sha"] == file_sha(features.__file__), "PARENT_SOURCE_CHANGED")
    for name, key in (("lineage.json", "lineage_sha"), ("raw-source-audit.json", "raw_source_audit_sha")):
        require(file_sha(ROOT / "artifacts/jrdb-feature-probe181/dataset" / name) == parent[key], "PARENT_PROOF_CHANGED")
    info = parent["files"]["T"]
    require(file_sha(info["path"]) == info["file_sha"] and info["numeric"] == list(runner.T_NUM)
            and info["categorical"] == list(runner.T_CAT), "T_DATA_CHANGED")
    base = pd.read_parquet(old["rows_path"])
    frame = pd.read_parquet(info["path"])
    require(len(base) == len(frame) == parent["base_rows"] == info["rows"], "ROW_COUNT_CHANGED")
    require(frame[list(base)].equals(base), "BASE_COLUMNS_CHANGED")
    extras = list(runner.T_NUM + runner.T_CAT)
    require(set(frame) == set(base) | set(extras), "DATA_COLUMNS_CHANGED")
    names = list(runner.BASELINE_NUM + runner.T_NUM + runner.BASELINE_CAT + runner.T_CAT)
    require(len(names) == len(set(names)) == 112
            and [x for x in names if x not in extras] == list(runner.BASELINE_NUM + runner.BASELINE_CAT), "FEATURE_ORDER_CHANGED")
    eligible_base, eligible_new = incumbent._eligible(base), incumbent._eligible(frame)
    require(eligible_new[list(base)].equals(eligible_base), "ELIGIBLE_POPULATION_CHANGED")
    all_na = [c for c in extras if frame[c].isna().all()]
    require(set(all_na) == {"jrdb179_course", "jrdb179_work_state", "jrdb179_paired_class"}, "UNKNOWN_SCHEMA_CHANGED")
    proof = {
        "status": "DATA_READY", "experiment": "182", "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA, "base_path": old["rows_path"], "base_file_sha": old["rows_file_sha"],
        "rows": len(frame), "base_columns": len(base.columns), "base_columns_identical": True,
        "eligible_rows": len(eligible_base), "eligible_population_identical": True,
        "numeric": list(runner.BASELINE_NUM + runner.T_NUM), "categorical": list(runner.BASELINE_CAT + runner.T_CAT),
        "feature_count": 112, "all_missing_additions": all_na,
        "additional_any_rows": int(frame[extras].notna().any(axis=1).sum()),
        "dataset": {"C112": info}, "parent_anchors": {str(ROOT / p): h for p, h in ANCHORS.items()},
        "HTTP": 0, "database_reads": 0, "database_writes": 0, "fits": 0,
        "historical_point_in_time_proven": False, "automatic_adoption": False,
    }
    proof["manifest_sha"] = identity_sha(proof)
    path = ArtifactStore(ROOT / "artifacts/jrdb-feature-probe182/dataset").write_json("manifest.json", proof)
    return old, path, proof


def register(*, baseline_registration, output_root):
    old, manifest_path, proof = qualify(baseline_registration)
    refs = {}
    old_root = Path(old["artifact_root"])
    for head, years, seeds in (("win100", range(2019, 2026), 3), ("win100", [2026], 15), ("win77", [2026], 15)):
        for year in years:
            for seed in range(1, seeds + 1):
                key = f"{head}/year={year}/seed={seed}"
                path = old_root / ("completed/" + key + ".json")
                done = read(path)
                require(done["status"] == "COMPLETED" and done["registration_sha"] == old["registration_sha"]
                        and done["job"] == {"head": head, "year": year, "seed": seed}
                        and done["receipt_sha"] == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"}), "BASELINE_RECEIPT_INVALID")
                require(all(file_sha(old_root / p) == h for p, h in done["files"].items()), "BASELINE_BYTES_CHANGED")
                refs[key] = file_sha(path)
    sources = dict(old["code_hashes"])
    sources.update(read(ROOT / "artifacts/jrdb-feature-probe181/training/registration.json")["code_hashes"])
    for module in (features, prior_evaluate, prior_register, scoring_bridge, runner, evaluate, cycle, bootstrap, metrics):
        path = str(Path(module.__file__).resolve())
        sources[path] = file_sha(path)
    sources[str(Path(__file__).resolve())] = file_sha(__file__)
    value = {
        "experiment_contract_version": "jrdb-feature-probe182-v1", "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA, "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "artifact_root": str(Path(output_root).absolute()), "dataset": proof["dataset"],
        "dataset_manifest_path": str(manifest_path), "dataset_manifest_file_sha": file_sha(manifest_path),
        "runtime": incumbent.runtime(), "params": incumbent.FIXED_PARAMS, "rounds": runner.ROUNDS,
        "limits": runner.LIMITS, "stages": runner.STAGES, "smoke_reserved_starts": runner.SMOKE_RESERVED_STARTS,
        "smoke_reserved_seconds": runner.SMOKE_RESERVED_SECONDS, "evaluation_gate": evaluate.GATE,
        "baseline": {"registration_path": str(Path(baseline_registration).absolute()),
                     "registration_file_sha": file_sha(baseline_registration), "registration_sha": old["registration_sha"], "receipts": refs},
        "production_snapshot": prior_register.production_snapshot(), "code_hashes": sources,
        "historical_revised": True, "historical_point_in_time_proven": False,
        "prospective_improvement_proven": False, "automatic_adoption": False,
        "HTTP": 0, "database_connections": 0, "database_writes": 0,
    }
    value["registration_sha"] = identity_sha(value)
    path = ArtifactStore(output_root).write_json("registration.json", value)
    runner.validate_registration(path)
    return path, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-registration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path, value = register(baseline_registration=args.baseline_registration, output_root=args.out)
    print({"status": "REGISTERED", "path": str(path), "registration_sha": value["registration_sha"], "baseline_receipts": len(value["baseline"]["receipts"])})


if __name__ == "__main__":
    main()
