"""Freeze inputs and source code for one posthoc15-seed follow-up, without adoption."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
from pathlib import Path

from . import common as C


def validate_unit_evidence(paths):
    C.require(bool(paths), "UNIT_EVIDENCE_REQUIRED")
    for path in paths:
        unit = C.sealed(C.read(path), "evidence_sha")
        C.require(unit.get("status") == "PASS"
                  and type(unit.get("actual_native_fit_operations")) is int
                  and unit["actual_native_fit_operations"] == 0
                  and isinstance(unit.get("physical_references"), dict)
                  and bool(unit["physical_references"]), "INVALID_UNIT_EVIDENCE")
        for p, h in unit["physical_references"].items():
            C.require(C.sha(p) == h, "UNIT_SOURCE_OR_LOG_CHANGED")


def register(input_proof, unit_proofs):
    proof = C.sealed(C.read(input_proof), "input_sha")
    C.require(proof["status"] == "PASS", "INPUT_REUSE_PROOF_REQUIRED")
    parent = C.sealed(C.read(C.OLD_REG), "registration_sha")
    sources = dict(parent["code_hashes"])
    for p in Path(__file__).parent.glob("*.py"):
        sources[str(p.resolve())] = C.sha(p)
    refs = [C.descriptor(input_proof), *[C.descriptor(p) for p in unit_proofs]]
    validate_unit_evidence(unit_proofs)
    value = {
        "experiment_contract_version": C.CONTRACT,
        "source_contract_version": C.VERSION, "source_contract_sha": C.CONTRACT_SHA,
        "created_at": dt.datetime.now(dt.UTC).isoformat(), "artifact_root": str(C.TRAIN),
        "parent_registration": C.descriptor(C.OLD_REG),
        "dataset": proof["dataset"], "dataset_manifest": proof["dataset_manifest"],
        "reused_small": proof["reused_small"], "fixed_parents": proof["fixed_parents"],
        "guard": proof["guard"], "input_proof": C.descriptor(input_proof),
        "runtime": C.runtime(), "recipe": C.RECIPE, "rounds": C.ROUNDS,
        "folds": C.FOLDS, "limits": C.LIMITS, "comparison_profile": C.COMPARISON_PROFILE,
        "evaluation_gate": C.GATE, "reserved_starts": 0,
        "source_proofs": refs, "code_hashes": sources,
        "production_snapshot": copy.deepcopy(parent["production_snapshot"]),
        "morning_snapshot": copy.deepcopy(parent["morning_snapshot"]),
        "historical_revised": True, "unseen_holdout": False,
        "historical_point_in_time_proven": False, "posthoc_recipe_followup": True,
        "automatic_adoption": False, "HTTP": 0, "database_connections": 0,
        "database_writes": 0,
    }
    C.production_matches(value)
    C.check_guard(value)
    store = C.ArtifactStore(C.TRAIN)
    reg = C.write_sealed(store, "registration.json", value, "registration_sha")
    C.validate_registration(store.path("registration.json"))
    return reg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-proof", required=True, type=Path)
    parser.add_argument("--unit-proof", action="append", required=True, type=Path)
    args = parser.parse_args()
    reg = register(args.input_proof, args.unit_proof)
    print({"status": "REGISTERED", "registration_sha": reg["registration_sha"]})


if __name__ == "__main__":
    main()
