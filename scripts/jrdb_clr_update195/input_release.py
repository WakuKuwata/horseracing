"""Prepare and verify a three-path going-input release; never install or control services.

The existing live bridge is reviewed separately. This module only writes private
new artifacts. Deployment requires a separate reviewed helper and explicit root GO.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from . import canonical

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-update195"
LIVE = ROOT / "live/src/horseracing_live/source_exclusive180.py"
CONFIG = ROOT / "config/source-exclusive-model180.json"
SETTINGS = ROOT / "config/jrdb-morning184.json"
CANONICAL = Path(canonical.__file__).resolve()
ALLOWED = (LIVE, CONFIG, SETTINGS)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def identity(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def read(path):
    def unique(pairs):
        value = {}
        for k, v in pairs:
            require(k not in value, "INPUT195_DUPLICATE_JSON_KEY")
            value[k] = v
        return value

    value = json.loads(
        Path(path).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "INPUT195_NONFINITE_JSON"),
    )
    require(isinstance(value, dict), "INPUT195_OBJECT_REQUIRED")
    return value


def sha(path):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "INPUT195_REGULAR_FILE_REQUIRED",
    )
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sealed(value, key):
    require(
        value.get(key) == identity({k: v for k, v in value.items() if k != key}),
        "INPUT195_SEAL_CHANGED",
    )
    return value


def seal(value, key):
    value = {k: v for k, v in value.items() if k != key}
    return {**value, key: identity(value)}


def private_bytes(path, raw, mode=0o600):
    path = Path(path).absolute()
    require(
        path.is_relative_to(BASE)
        and ".." not in path.parts
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "INPUT195_OUTPUT_OUTSIDE_OWNER",
    )
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return path


def private_json(path, value):
    return private_bytes(
        path,
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n",
    )


def compose(
    old, settings, *, live_path, canonical_path, live_sha, canonical_sha, trace
):
    """Pure construction: only input-code pins, explicit trace and semantic seals change."""
    sealed(old, "activation_sha")
    sealed(settings, "settings_sha")
    require(
        old["deployment_release"] == "source-adoption191"
        and len(old["code_hashes"]) == 112
        and len(settings["code_hashes"]) == 84,
        "INPUT195_CURRENT191_REQUIRED",
    )
    require(
        settings["inference_code_hashes"] == old["code_hashes"]
        and live_path in old["code_hashes"]
        and canonical_path not in old["code_hashes"]
        and canonical_path not in settings["code_hashes"],
        "INPUT195_PIN_BASELINE_INVALID",
    )
    new = copy.deepcopy(old)
    new.pop("activation_sha")
    new["code_hashes"][live_path] = live_sha
    new["code_hashes"][canonical_path] = canonical_sha
    new["input_normalization195"] = copy.deepcopy(trace)
    new = seal(new, "activation_sha")
    automatic = copy.deepcopy(settings)
    automatic.pop("settings_sha")
    automatic["inference_code_hashes"] = copy.deepcopy(new["code_hashes"])
    if live_path in automatic["code_hashes"]:
        automatic["code_hashes"][live_path] = live_sha
    automatic["code_hashes"][canonical_path] = canonical_sha
    automatic["input_normalization195"] = copy.deepcopy(trace)
    automatic = seal(automatic, "settings_sha")
    verify_invariants(
        old,
        settings,
        new,
        automatic,
        live_path=live_path,
        canonical_path=canonical_path,
    )
    return new, automatic


def verify_invariants(old, settings, new, automatic, *, live_path, canonical_path):
    require(
        {k: v for k, v in old.items() if k not in ("activation_sha", "code_hashes")}
        == {
            k: v
            for k, v in new.items()
            if k not in ("activation_sha", "code_hashes", "input_normalization195")
        },
        "INPUT195_MODEL_OR_ADOPTION_CHANGED",
    )
    require(
        {
            k: v
            for k, v in settings.items()
            if k not in ("settings_sha", "code_hashes", "inference_code_hashes")
        }
        == {
            k: v
            for k, v in automatic.items()
            if k
            not in (
                "settings_sha",
                "code_hashes",
                "inference_code_hashes",
                "input_normalization195",
            )
        },
        "INPUT195_AUTOMATION_SCHEDULE_CHANGED",
    )
    require(
        set(new["code_hashes"]) == set(old["code_hashes"]) | {canonical_path}
        and len(new["code_hashes"]) == 113
        and {
            k: v
            for k, v in new["code_hashes"].items()
            if k not in (live_path, canonical_path)
        }
        == {k: v for k, v in old["code_hashes"].items() if k != live_path},
        "INPUT195_INFERENCE_PIN_SCOPE_CHANGED",
    )
    require(
        set(automatic["code_hashes"]) == set(settings["code_hashes"]) | {canonical_path}
        and len(automatic["code_hashes"]) == 85
        and {
            k: v
            for k, v in automatic["code_hashes"].items()
            if k not in (live_path, canonical_path)
        }
        == {k: v for k, v in settings["code_hashes"].items() if k != live_path},
        "INPUT195_AUTOMATION_PIN_SCOPE_CHANGED",
    )
    require(
        automatic["inference_code_hashes"] == new["code_hashes"]
        and new["input_normalization195"] == automatic["input_normalization195"],
        "INPUT195_MODEL_SETTINGS_PINS_DIFFER",
    )
    sealed(new, "activation_sha")
    sealed(automatic, "settings_sha")


def validate_candidates(out, activation, installed, dryrun):
    from scripts.jrdb_morning184 import common as M
    from horseracing_eval import source_exclusive180 as V

    staged, config, policy = M.load_settings(dryrun)
    require(
        config == activation and staged == read(dryrun),
        "INPUT195_STAGED_SETTINGS_DIFFER",
    )
    body_installed = {k: v for k, v in installed.items() if k != "settings_sha"}
    body_dry = {k: v for k, v in staged.items() if k != "settings_sha"}
    changed = [
        k
        for k in set(body_installed) | set(body_dry)
        if body_installed.get(k) != body_dry.get(k)
    ]
    require(changed == ["model_config_path"], "INPUT195_DRYRUN_PATH_SCOPE_CHANGED")
    original_read = M.read

    def read_overlay(path):
        return (
            copy.deepcopy(activation)
            if Path(path).absolute() == CONFIG
            else original_read(path)
        )

    with patch.object(M, "read", read_overlay):
        final, config2, policy2 = M.load_settings(out / "automation-settings.json")
    require(
        final == installed and config2 == activation and policy2 == policy,
        "INPUT195_INSTALLED_SETTINGS_OVERLAY_DIFFERS",
    )
    quality = read(activation["quality_path"])
    require(
        sha(activation["quality_path"]) == activation["quality_file_sha"],
        "INPUT195_QUALITY_CHANGED",
    )
    day = dt.datetime.now(ZoneInfo("Asia/Tokyo")).date()
    V.validate_activation(
        activation,
        policy=policy,
        quality=quality,
        quality_file_sha=activation["quality_file_sha"],
        day=day,
    )
    return {
        "status": "PASS",
        "staged_C_load_settings": "PASS",
        "installed_settings_readonly_one_config_path_overlay": "PASS",
        "installed_settings_validation_requires_postinstall_no_overlay": True,
        "only_unsealed_settings_difference": "model_config_path",
        "activation_quality191_chain": "PASS",
        "day": day.isoformat(),
        "global_writes": 0,
        "HTTP": 0,
        "database_connections": 0,
    }


def prepare(output):
    out = Path(output).absolute()
    require(
        out.is_relative_to(BASE) and out != BASE and not out.exists(),
        "INPUT195_NEW_RELEASE_DIRECTORY_REQUIRED",
    )
    guardpath = BASE / "before-research.json"
    guard = sealed(read(guardpath), "guard_sha")
    require(
        guard["count"] == len(guard["protected_files"]) == 17920
        and guard["snapshot_count"]
        == len(guard["historical_runtime_snapshots"])
        == 177,
        "INPUT195_BEFORE_GUARD_CHANGED",
    )
    require(
        sha(CONFIG) == guard["protected_files"][str(CONFIG)]
        and sha(SETTINGS) == guard["protected_files"][str(SETTINGS)],
        "INPUT195_CONFIG_CHANGED_BEFORE_PREPARATION",
    )
    old, settings = (
        sealed(read(CONFIG), "activation_sha"),
        sealed(read(SETTINGS), "settings_sha"),
    )
    live_sha, canonical_sha = sha(LIVE), sha(CANONICAL)
    require(
        live_sha != guard["protected_files"][str(LIVE)],
        "INPUT195_LIVE_BRIDGE_NOT_CHANGED",
    )
    for path, digest in guard["protected_files"].items():
        if path != str(LIVE):
            require(sha(path) == digest, "INPUT195_UNAUTHORIZED_BASELINE_CHANGE")
    for path, item in guard["historical_runtime_snapshots"].items():
        require(
            sha(item["snapshot_path"])
            == item["snapshot_sha"]
            == item["original_sha"]
            == guard["protected_files"][path],
            "INPUT195_RUNTIME_CAS_CHANGED",
        )
    out.mkdir(mode=0o700)
    before = {}
    after = {}
    for path in ALLOWED:
        item = guard["historical_runtime_snapshots"][str(path)]
        source = Path(item["snapshot_path"])
        target = out / "before" / path.relative_to(ROOT)
        private_bytes(target, source.read_bytes())
        before[str(path)] = {
            "path": str(target),
            "file_sha": sha(target),
            "mode": path.stat().st_mode & 0o777,
        }
    private_bytes(out / "after" / LIVE.relative_to(ROOT), LIVE.read_bytes())
    contract = seal(
        {
            "schema_version": "jrdb-input-normalization195-v1",
            "prepared_at": dt.datetime.now(dt.UTC).isoformat(),
            "authorization": "USER_AUTHORIZED_GOING_INPUT_CORRECTION",
            "definition": canonical.DEFINITION,
            "canonical_schema_sha": canonical.SCHEMA_SHA,
            "canonical_path": str(CANONICAL),
            "canonical_file_sha": canonical_sha,
            "live_bridge_path": str(LIVE),
            "live_bridge_before_sha": before[str(LIVE)]["file_sha"],
            "live_bridge_after_sha": live_sha,
            "raw_receipts_preserved": True,
            "model_weights_changed": False,
            "model_promotion_changed": False,
            "schedules_changed": False,
            "new_fits": 0,
            "global_config_writes": 0,
            "HTTP": 0,
            "database_connections": 0,
        },
        "contract_sha",
    )
    contractpath = private_json(out / "normalization-contract.json", contract)
    trace = {
        "schema_version": "jrdb-input-normalization195-v1",
        "contract_path": str(contractpath),
        "contract_file_sha": sha(contractpath),
        "contract_sha": contract["contract_sha"],
        "canonical_version": canonical.VERSION,
        "canonical_schema_sha": canonical.SCHEMA_SHA,
        "raw_receipts_preserved": True,
    }
    new, automatic = compose(
        old,
        settings,
        live_path=str(LIVE),
        canonical_path=str(CANONICAL),
        live_sha=live_sha,
        canonical_sha=canonical_sha,
        trace=trace,
    )
    activationpath = private_json(out / "activation.json", new)
    installedpath = private_json(out / "automation-settings.json", automatic)
    dry = copy.deepcopy(automatic)
    dry["model_config_path"] = str(activationpath)
    dry = seal(dry, "settings_sha")
    drypath = private_json(out / "automation-settings-dryrun.json", dry)
    private_bytes(out / "after" / CONFIG.relative_to(ROOT), activationpath.read_bytes())
    private_bytes(
        out / "after" / SETTINGS.relative_to(ROOT), installedpath.read_bytes()
    )
    for path in ALLOWED:
        target = out / "after" / path.relative_to(ROOT)
        after[str(path)] = {
            "path": str(target),
            "file_sha": sha(target),
            "mode": before[str(path)]["mode"],
        }
    for key, path in new["code_hashes"].items():
        require(sha(key) == path, "INPUT195_NEW_SOURCE_PIN_CHANGED")
    proof = validate_candidates(out, new, automatic, drypath)
    proofpath = private_json(
        out / "candidate-validation.json", seal(proof, "review_sha")
    )
    mutation = seal(
        {
            "status": "STAGED_NOT_INSTALLED",
            "before_guard_path": str(guardpath),
            "before_guard_file_sha": sha(guardpath),
            "before_guard_sha": guard["guard_sha"],
            "allowed_existing_paths": [str(p) for p in ALLOWED],
            "before": before,
            "after": after,
            "new_source_path": str(CANONICAL),
            "new_source_file_sha": canonical_sha,
            "unchanged_existing_files": 17917,
            "global_config_writes": 0,
            "new_fits": 0,
        },
        "mutation_sha",
    )
    mutationpath = private_json(out / "mutation-ledger.json", mutation)
    rollback = seal(
        {
            "status": "REVIEWABLE_ROLLBACK_NOT_EXECUTED",
            "targets": {str(p): before[str(p)] for p in ALLOWED},
            "allowed_current_hashes": {
                str(p): [before[str(p)]["file_sha"], after[str(p)]["file_sha"]]
                for p in ALLOWED
            },
            "services_must_stop_worker_first": True,
            "require_jobs0": True,
            "owned_process_identity_required": True,
            "restore_original_scheduler_plist_without_edits": True,
            "restart_exact_three_before_environments": True,
            "unknown_started_children_refuse_recovery": True,
            "leave_new_unreferenced_canonical_module_as_immutable_evidence": True,
            "policy_or_model_or_database_writes_allowed": False,
        },
        "rollback_sha",
    )
    rollbackpath = private_json(out / "rollback-plan.json", rollback)
    plan = seal(
        {
            "status": "REVIEWABLE_INPUT_RELEASE_NOT_INSTALLED",
            "before_guard_path": str(guardpath),
            "before_guard_file_sha": sha(guardpath),
            "activation_path": str(activationpath),
            "activation_file_sha": sha(activationpath),
            "settings_path": str(installedpath),
            "settings_file_sha": sha(installedpath),
            "dryrun_settings_path": str(drypath),
            "dryrun_settings_file_sha": sha(drypath),
            "normalization_contract_path": str(contractpath),
            "normalization_contract_file_sha": sha(contractpath),
            "mutation_ledger_path": str(mutationpath),
            "mutation_ledger_file_sha": sha(mutationpath),
            "rollback_plan_path": str(rollbackpath),
            "rollback_plan_file_sha": sha(rollbackpath),
            "validation_path": str(proofpath),
            "validation_file_sha": sha(proofpath),
            "existing_paths": {
                str(p): {"before": before[str(p)], "after": after[str(p)]}
                for p in ALLOWED
            },
            "inference_pins": 113,
            "automation_pins": 85,
            "same_model_release": "source-adoption191",
            "model_weight_objects_retained": 81,
            "model_promotion_changed": False,
            "quality_changed": False,
            "clock_schedules_changed": False,
            "require_independent_peer_review": True,
            "require_root_go_before_install_or_restart": True,
            "source_code_hashes": {
                str(Path(__file__).resolve()): sha(__file__),
                str(CANONICAL): canonical_sha,
                str(LIVE): live_sha,
            },
            "new_fits": 0,
            "external_HTTP": 0,
            "database_writes": 0,
        },
        "plan_sha",
    )
    planpath = private_json(out / "deployment-plan.json", plan)
    return planpath, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path, plan = prepare(args.out)
    print(
        json.dumps(
            {
                "status": plan["status"],
                "path": str(path),
                "file_sha": sha(path),
                "inference_pins": 113,
                "automation_pins": 85,
            }
        )
    )


if __name__ == "__main__":
    main()
