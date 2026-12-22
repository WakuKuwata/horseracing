"""Register the post-input-fix four-config trial and historical parent routing."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from scripts.jrdb_feature_probe181.register import production_snapshot
from scripts.jrdb_morning184 import common as morning

from . import dataset as D, evaluate as E, runner as R

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-update195"
SOURCE_SUPPLEMENT_SHA = "6ef5e5db50ff2bfa75960f4d9e38ace2474aa325f3b0eb5c5df1ff62b5b696a7"


def descriptor(path):
    path = R.regular(Path(path).resolve())
    return {"path": str(path), "file_sha": R.file_sha(path)}


def routed_parents(proof):
    """Expose existing15 year-start parents for h2 supplemental control only."""
    saved = copy.deepcopy(proof["saved_parents"])
    for kind in ("112", "business_clr"):
        original = saved["h2_2026"][kind]
        complete = saved["latest"][kind]
        R.require(len(original) == 3 and len(complete) == 15 and original == complete[:3],
                  "H2_ROUTING_PREFIX_OR_SAVED_PARENT_CHANGED")
        R.require(all(x["training_cutoff"] == "2025-12-31" for x in complete),
                  "H2_YEAR_START_CONTROL_CUTOFF_CHANGED")
        saved["h2_2026"][kind] = copy.deepcopy(complete)
    R.require(len(saved["h2_2026"]["standard_clr"]) == 3, "H2_STANDARD_SEED_SET_CHANGED")
    known = {identity_sha(x) for x in proof["descriptor_map"].values()}
    R.require(len(known) == proof["distinct_parents"] == 54, "EXACT54_PARENT_DESCRIPTORS_REQUIRED")
    for role in saved.values():
        for parents in role.values():
            R.require([x["seed"] for x in parents] == list(range(1, len(parents)+1))
                      and all(identity_sha(x) in known for x in parents), "ROUTING_INVENTED_PARENT")
    return saved


def before_training_guard(plan_path, deployment_proofs):
    plan = R.sealed(R.read(plan_path), "plan_sha")
    oldpath = BASE / "before-research.json"
    old = R.sealed(R.read(oldpath), "guard_sha")
    R.require(R.file_sha(oldpath) == plan["before_guard_file_sha"], "PRE_MIGRATION_GUARD_CHANGED")
    allowed = {str(ROOT / p) for p in (
        "live/src/horseracing_live/source_exclusive180.py",
        "config/source-exclusive-model180.json", "config/jrdb-morning184.json")}
    R.require(set(plan["existing_paths"]) == allowed, "MUTATION_ALLOWLIST_CHANGED")
    expected, mutations = dict(old["protected_files"]), {}
    for path, change in plan["existing_paths"].items():
        before, after = change["before"], change["after"]
        R.require(expected[path] == before["file_sha"]
                  and R.file_sha(before["path"]) == before["file_sha"]
                  and R.file_sha(after["path"]) == after["file_sha"]
                  and R.file_sha(path) == after["file_sha"], "AUTHORIZED_INPUT_FIX_NOT_INSTALLED")
        expected[path] = after["file_sha"]
        mutations[path] = change
    supplement_path = BASE / "before-research-additional-inputs.json"
    R.require(R.file_sha(supplement_path) == SOURCE_SUPPLEMENT_SHA,
              "SOURCE_SUPPLEMENT_PHYSICAL_PIN_CHANGED")
    supplement = R.sealed(R.read(supplement_path), "supplement_sha")
    R.require(supplement["parent_guard_file_sha"] == R.file_sha(oldpath)
              and supplement["parent_guard_sha"] == old["guard_sha"]
              and len(supplement["additional_files"]) == 1
              and set(supplement["additional_files"]).isdisjoint(expected),
              "REGISTERED_SOURCE_EDGE_CHANGED")
    expected.update(supplement["additional_files"])
    for item in old["historical_runtime_snapshots"].values():
        expected[item["snapshot_path"]] = item["snapshot_sha"]
    proof_refs = [descriptor(plan_path), descriptor(supplement_path), *map(descriptor, deployment_proofs)]
    for item in proof_refs:
        expected[item["path"]] = item["file_sha"]
    for path, digest in expected.items():
        R.require(R.file_sha(path) == digest, "POST_FIX_PROTECTED_INPUT_CHANGED")
    value = {
        "status": "AFTER_AUTHORIZED_INPUT_FIX_BEFORE_NEW_TRAINING",
        "captured_at": dt.datetime.now(dt.UTC).isoformat(), "protected_files": expected,
        "count": len(expected), "authorized_mutations": mutations,
        "original_guard": descriptor(oldpath), "original_guard_sha": old["guard_sha"],
        "historical_runtime_snapshots": old["historical_runtime_snapshots"],
        "input_fix_proofs": proof_refs, "new_fits_started": 0,
    }
    value["guard_sha"] = identity_sha(value)
    path = ArtifactStore(BASE).write_json("before-training.json", value)
    return path


def register(dataset_root, output_root, reuse_path, guard_path, plan_path, deployment_proofs):
    from . import canonical, cycle

    manifest_path = R.regular(Path(dataset_root).resolve() / "manifest.json")
    manifest = R.sealed(R.read(manifest_path), "manifest_sha")
    R.require(manifest["status"] == "DATA_READY"
              and manifest["changed_rows"] == 165 and manifest["changed_races"] == 13
              and manifest["all_other_209_columns_cells_dtypes_order_identical"] is True,
              "CANONICAL_DATASET_REQUIRED")
    common = manifest["dataset"]
    R.require(R.file_sha(common["path"]) == common["file_sha"], "CANONICAL_DATA_BYTES_CHANGED")
    reuse_path = R.regular(reuse_path)
    reuse = R.sealed(R.read(reuse_path), "reuse_sha")
    R.require(reuse["status"] == "PASS" and reuse["distinct_parents"] == 54
              and reuse["all_old_parent_training_data_exact"] is True
              and reuse["dataset_manifest_file_sha"] == R.file_sha(manifest_path),
              "SAVED_TRAINING_EQUIVALENCE_REQUIRED")
    saved = routed_parents(reuse)
    store = ArtifactStore(Path(output_root).resolve())
    routing = {
        "status": "EXACT54_PARENT_ROUTING_WITH_MATCHED3_AND_H2_SUPPLEMENTAL15",
        "training_reuse_proof": descriptor(reuse_path), "saved_parents": saved,
        "transformation": "h2 year-start112/CLR use same complete15 descriptors as latest; main usesfirst3; standard193broad remains3",
        "new_parents_or_fits": 0,
    }
    routing["routing_sha"] = identity_sha(routing)
    routing_path = store.write_json("saved-parent-routing.json", routing)
    parents = {}
    for item in reuse["descriptor_map"].values():
        for name in ("registration", "receipt", "manifest", "model"):
            path, digest = item[name + "_path"], item[name + "_file_sha"]
            R.require(R.file_sha(path) == digest, "SAVED_PARENT_PHYSICAL_INPUT_CHANGED")
            parents[path] = digest
    sources = {}
    for item in reuse["descriptor_map"].values():
        oldreg = R.sealed(R.read(item["registration_path"]), "registration_sha")
        for path, digest in oldreg["code_hashes"].items():
            R.require(path not in sources or sources[path] == digest, "OLD_CORE_PIN_COLLISION")
            R.require(R.file_sha(path) == digest, "OLD_TRAINING_CORE_CHANGED")
            sources[path] = digest
    sources.update(manifest["code_hashes"])
    for module in (R, E, D, canonical, cycle, R.O, E.scoring):
        path = str(Path(module.__file__).resolve())
        sources[path] = R.file_sha(path)
    for path in Path(__file__).parent.glob("*.py"):
        sources[str(path.resolve())] = R.file_sha(path)
    guard = R.sealed(R.read(guard_path), "guard_sha")
    R.require(guard["status"] == "AFTER_AUTHORIZED_INPUT_FIX_BEFORE_NEW_TRAINING"
              and all(R.file_sha(p) == h for p, h in guard["protected_files"].items()),
              "POST_INPUT_FIX_GUARD_REQUIRED")
    auto_path = ROOT / "config/jrdb-morning184.json"
    automatic, config, _ = morning.load_settings(auto_path)
    R.require(config["deployment_release"] == "source-adoption191"
              and config.get("input_normalization195", {}).get("canonical_schema_sha") == canonical.SCHEMA_SHA,
              "CANONICAL_CURRENT191_REQUIRED")
    proof_paths = [*manifest["source_proofs"], descriptor(reuse_path), descriptor(routing_path),
                   descriptor(plan_path), *map(descriptor, deployment_proofs)]
    for path in (BASE / "reviews").glob("*.json"):
        proof_paths.append(descriptor(path))
    proofs = {x["path"]: {"path": x["path"], "file_sha": x["file_sha"]} for x in proof_paths}
    parent_refs = [{"path": p, "file_sha": h} for p, h in sorted(parents.items())]
    value = {
        "experiment_contract_version": "jrdb-clr-update195-v1",
        "source_contract_version": VERSION, "source_contract_sha": CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(), "artifact_root": str(store.root),
        "dataset": {c: {**common, "numeric": list(R.RECIPES[c]["numeric"]), "categorical": []} for c in R.ARMS},
        "dataset_manifest_path": str(manifest_path), "dataset_manifest_file_sha": R.file_sha(manifest_path),
        "source_proofs": list(proofs.values()), "parent_snapshots": parent_refs,
        "reuse_proof": descriptor(reuse_path), "saved_parent_routing": descriptor(routing_path),
        "saved_parents": saved, "feature_definition": manifest["definition"],
        "feature_schema_sha": identity_sha({"canonical": manifest["schema_sha"], "features": R.BASELINE_NUM + R.P_NUM + R.R_NUM + R.BASELINE_CAT}),
        "runtime": R.runtime(), "params": R.FIXED_PARAMS, "rounds": R.ROUNDS,
        "conditional_objective_profile": R.O.PROFILE, "configs": list(R.CONFIGS), "fit_arms": list(R.ARMS),
        "recipes": R.RECIPES, "folds": R.FOLDS, "stages": R.STAGES, "limits": R.LIMITS,
        "weight_definition": R.WEIGHT_DEFINITION, "smoke_reserved_starts": 6, "smoke_reserved_seconds": 120,
        "evaluation_gate": E.GATE, "blend_definitions": E.BLENDS,
        "control_definition": E.CONTROL_DEFINITION, "selection_policy": E.SELECTION_POLICY,
        "before_research_path": str(Path(guard_path).resolve()), "before_research_file_sha": R.file_sha(guard_path),
        "before_research_guard_sha": guard["guard_sha"], "production_snapshot": production_snapshot(),
        "morning_snapshot": {"settings_path": str(auto_path), "settings_file_sha": R.file_sha(auto_path), "code_hashes": automatic["code_hashes"]},
        "current_clr_promotion": config["jrdb_clr_adoption"], "input_fix_plan": descriptor(plan_path),
        "code_hashes": sources, "historical_revised": True, "unseen_holdout": False,
        "historical_point_in_time_proven": False, "automatic_adoption": False,
        "latest_quote_status": E.GATE["latest_quote"], "latest_input_and_score_provisional": True,
        "HTTP": 0, "database_connections": 0, "database_writes": 0,
    }
    value["registration_sha"] = identity_sha(value)
    path = store.write_json("registration.json", value)
    R.validate_registration(path)
    return path, value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("guard", "register"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--deployment-proof", action="append", required=True, type=Path)
    parser.add_argument("--dataset-root", default=BASE / "dataset", type=Path)
    parser.add_argument("--reuse-proof", default=BASE / "reviews/training-reuse-v2.json", type=Path)
    parser.add_argument("--guard", default=BASE / "before-training.json", type=Path)
    parser.add_argument("--out", default=BASE / "training", type=Path)
    args = parser.parse_args()
    if args.action == "guard":
        path = before_training_guard(args.plan, args.deployment_proof)
        print({"status": "POST_FIX_GUARD_READY", "path": str(path)})
    else:
        path, value = register(args.dataset_root, args.out, args.reuse_proof, args.guard,
                               args.plan, args.deployment_proof)
        print({"status": "REGISTERED", "path": str(path), "registration_sha": value["registration_sha"]})


if __name__ == "__main__":
    main()
