"""Explicit production adoption and reversible activation of the saved JRDB head."""

from __future__ import annotations

import argparse
import datetime as dt
import json

from horseracing_eval import independent_heads
from horseracing_eval import jrdb_adoption179 as contract

from scripts.jrdb179_forward.common import ART, ROOT, read, require, sha
from scripts.jrdb179_forward.runtime import (
    DEFAULT_RUNTIME,
    RECIPE,
    prepare_runtime,
    verify_runtime,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

OUT = ROOT / "artifacts/jrdb-production179"
PROPOSAL = OUT / "activation-proposed.json"


def prepare():
    store = ArtifactStore(OUT, owner_root=ROOT)
    original = read(ART / "operations/registration.json")
    batch = ART / "batches" / original["batch_id"] / "fits"
    members = []
    for seed in range(1, 16):
        receipt = read(batch / f"completed/{RECIPE}/year=2026/seed={seed}.json")
        directory = batch / receipt["output"]
        manifest = read(directory / "manifest.json")
        require(
            manifest["recipe"] == RECIPE
            and manifest["seed"] == seed
            and manifest["year"] == 2026
            and manifest["training_cutoff"] < "2026-01-01",
            "SAVED_MODEL_PROFILE_CHANGED",
        )
        members.append(
            {
                "seed": seed,
                "directory": str(directory),
                "manifest_sha": sha(directory / "manifest.json"),
                "model_sha": sha(directory / "model.txt"),
            }
        )
    descriptor = {
        "schema_version": 1,
        "version": contract.VERSION,
        "year": 2026,
        "training_registration_sha": original["registration_sha"],
        "recipe": RECIPE,
        "groups": ["T2", "M1"],
        "seeds": list(range(1, 16)),
        "members": members,
        "inference_from": "2026-11-09",
        "inference_through": "2026-12-31",
        "new_fits": 0,
    }
    manifest_path = store.write_json("models/ensemble_2026.json", descriptor)
    runtime = prepare_runtime() if not DEFAULT_RUNTIME.is_file() else verify_runtime()
    decision = {
        "schema_version": 1,
        "enabled": True,
        "version": contract.VERSION,
        "fallback_version": contract.FALLBACK_VERSION,
        "runtime_path": str(DEFAULT_RUNTIME),
        "runtime_file_sha": sha(DEFAULT_RUNTIME),
        "runtime_registration_sha": runtime["operational_registration_sha"],
        "model_manifest_path": str(manifest_path),
        "model_manifest_sha": sha(manifest_path),
        "authorized_at": dt.datetime.now(dt.UTC).isoformat(),
        "authorization": {
            "basis": "USER_EXPLICIT_EXCEPTION",
            "instruction": "本番採用したい",
            "historical_union_nll": 1.922936306819791,
            "historical_v5_nll": 1.9247071753398228,
            "statistical_support": False,
            "prospective_validation": "pending",
            "horizon_completed": False,
            "formal_175_compatibility": False,
            "minimum_300_points_confirmed": False,
            "input_policy": "ORIGINAL_0900_SEAL_OR_REAL_V5_FALLBACK",
        },
    }
    decision["activation_sha"] = contract.digest(decision)
    store.write_json(PROPOSAL, decision)
    require(
        contract.load_activation(PROPOSAL) == decision, "ACTIVATION_PROPOSAL_INVALID"
    )
    return {
        "status": "PREPARED_PRODUCTION_ADOPTION",
        "version": contract.VERSION,
        "proposal_path": str(PROPOSAL),
        "activation_sha": decision["activation_sha"],
    }


def activate():
    decision = contract.load_activation(PROPOSAL)
    require(decision is not None, "VALIDATED_PROPOSAL_REQUIRED")
    verify_runtime(decision["runtime_path"])
    require(not contract.DEFAULT_ACTIVATION.is_symlink(), "ACTIVATION_SYMLINK_REFUSED")
    if contract.DEFAULT_ACTIVATION.exists():
        previous = read(contract.DEFAULT_ACTIVATION)
        if previous == decision:
            return {"status": "ALREADY_ACTIVE", "version": contract.VERSION}
        ArtifactStore(OUT, owner_root=ROOT).write_json(
            f"activation-history/{contract.digest(previous)}.json", previous
        )
    independent_heads.atomic_write(contract.DEFAULT_ACTIVATION, decision)
    require(contract.load_activation() == decision, "ACTIVATION_PUBLISH_FAILED")
    return {
        "status": "ADOPTED_WITH_V5_INPUT_FALLBACK",
        "version": contract.VERSION,
        "fallback_version": contract.FALLBACK_VERSION,
        "activation_sha": decision["activation_sha"],
    }


def rollback():
    previous = read(contract.DEFAULT_ACTIVATION)
    ArtifactStore(OUT, owner_root=ROOT).write_json(
        f"activation-history/{contract.digest(previous)}.json", previous
    )
    disabled = {**previous, "enabled": False}
    disabled.pop("activation_sha", None)
    disabled["activation_sha"] = contract.digest(disabled)
    independent_heads.atomic_write(contract.DEFAULT_ACTIVATION, disabled)
    require(contract.load_activation() is None, "ROLLBACK_FAILED")
    return {"status": "V5_RESTORED", "version": contract.FALLBACK_VERSION}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "activate", "status", "rollback")
    )
    args = parser.parse_args(argv)
    from horseracing_db.source_guard180 import cli_gate

    refused = cli_gate('adopt179', args, argv=argv)
    if refused is not None:
        return refused
    if args.command == "prepare":
        result = prepare()
    elif args.command == "activate":
        result = activate()
    elif args.command == "rollback":
        result = rollback()
    else:
        decision = contract.load_activation()
        result = {
            "status": "ADOPTED_WITH_V5_INPUT_FALLBACK" if decision else "V5",
            "preferred_model_version": contract.VERSION
            if decision
            else contract.FALLBACK_VERSION,
            "effective_model_requires_original_input": bool(decision),
        }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
