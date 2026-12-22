"""Reserve a shared annual slot for the actual all-seed mixture."""

from __future__ import annotations

import copy
import datetime as dt
import fcntl
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys

from . import contract as C
from small_gain_budget import _atomic_write, _hash, _json_bytes, _read_ledger

POLICY = C.ROOT / "specs/112-small-gain-adoption/policy.json"
LEDGER = C.ROOT / "artifacts/small-gain-policy/confirmation-ledger.json"
PLAN = C.ROOT / "docs/plan/forecast-adoption-20261107.md"
SOURCE_MODELS = {
    "control": (
        "mix-129-nj6",
        "28f39715a9c1dba13755ee44f3a439099d5aaffd94685ac11e4d23166b388471",
    ),
    "candidate": (
        "mix-136-u12-20261107",
        "c0241d5383bc4869fbacf1e092355dd4dea06bfbe975ae28db8d425837a1ef43",
    ),
}


def reserve(manifest, *, actual_now=None):
    """Keep the schema1 shared budget without a single-seed config."""
    actual_now = actual_now or dt.datetime.now(dt.timezone.utc)
    policy = C.read_json(POLICY)
    confirm = policy["confirmation"]
    if (
        confirm["max_submissions_per_year"],
        confirm["bootstrap_b"],
        confirm["bootstrap_alpha"],
    ) != (8, 4000, 0.0125):
        raise ValueError("shared_confirmation_policy_changed")
    if confirm["annual_one_sided_alpha"] != 0.05 or confirm["required_seed_count"] != 3:
        raise ValueError("shared_alpha_or_seed_policy_changed")
    if manifest["deployment"] != {
        "kind": "fixed_all_seed_mixture",
        "seeds": [42, 43, 44],
        "member_count": 12,
    }:
        raise ValueError("not_the_registered_all_seed_deployment")
    if manifest["confirmation_kind"] != "fixed_all_seed_ensemble_v1":
        raise ValueError("wrong_confirmation_kind")
    for name in (
        "bundle_manifest_sha256",
        "anchor_model_sha256",
        "protocol_payload_sha256",
    ):
        if re.fullmatch(r"[0-9a-f]{64}", str(manifest.get(name, ""))) is None:
            raise ValueError("invalid_registration_digest")
    if manifest["eval_window"] != {
        "from": "2026-11-08",
        "to": "2027-02-07",
        "min_eval_days": 24,
    }:
        raise ValueError("fixed_confirmation_window_changed")
    start = dt.date.fromisoformat(manifest["eval_window"]["from"])
    frozen = dt.datetime.fromisoformat(manifest["frozen_at"])
    if (
        frozen.tzinfo is None
        or frozen > actual_now
        or start <= actual_now.astimezone(C.JST).date()
        or start <= actual_now.date()
        or start <= dt.date.fromisoformat(manifest["selection_used_through"])
    ):
        raise ValueError("reservation_must_precede_future_JST_window")
    policy_hash = _hash(policy)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.with_name(LEDGER.name + ".lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        ledger = _read_ledger(LEDGER, policy_hash)
        entries = ledger["reservations"]
        # Lost final publication may recover exactly the same journal, never a new slot.
        same = [
            entry
            for entry in entries
            if entry["registration_sha256"] == _hash(manifest)
        ]
        if same:
            if len(same) != 1 or same[0]["manifest"] != manifest:
                raise ValueError("ambiguous_existing_reservation")
            return {
                "ledger": str(LEDGER.relative_to(C.ROOT)),
                "policy_sha256": policy_hash,
                "manifest_sha256": _hash(manifest),
                "year": same[0]["year"],
                "slot": same[0]["slot"],
                "reserved_at": same[0]["reserved_at"],
            }
        if any(
            entry["bundle_id"] == manifest["bundle_id"]
            or entry["bundle_manifest_sha256"] == manifest["bundle_manifest_sha256"]
            for entry in entries
        ):
            raise ValueError("bundle_already_reserved_no_new_slot")
        slot = sum(entry["year"] == start.year for entry in entries) + 1
        if slot > 8:
            raise ValueError("shared_annual_budget_exhausted")
        entry = {
            "bundle_id": manifest["bundle_id"],
            "bundle_manifest_sha256": manifest["bundle_manifest_sha256"],
            "registration_sha256": _hash(manifest),
            "year": start.year,
            "slot": slot,
            "reserved_at": actual_now.isoformat(),
            "manifest": copy.deepcopy(manifest),
        }
        entries.append(entry)
        _atomic_write(LEDGER, _json_bytes(ledger) + b"\n")
        return {
            "ledger": str(LEDGER.relative_to(C.ROOT)),
            "policy_sha256": policy_hash,
            "manifest_sha256": _hash(manifest),
            "year": start.year,
            "slot": slot,
            "reserved_at": actual_now.isoformat(),
        }


def source_paths():
    paths = [
        PLAN,
        POLICY,
        C.ROOT / "scripts/small_gain_budget.py",
        C.ROOT / "scripts/accuracy_batch_common.py",
        C.ROOT / "specs/133-prospective-paired-comparison/preregistration.json",
        C.ROOT / "specs/136-eight-model-candidate/prospective-plan.md",
        C.ROOT / "specs/136-eight-model-candidate/configuration-rule-amendment.json",
    ]
    paths.extend(Path(__file__).parent.glob("*.py"))
    for name in ("db", "eval", "features", "probability", "training", "serving"):
        paths.extend((C.ROOT / name / "src").rglob("*.py"))
    for name in ("contract.py", "retry01.py"):
        paths.append(
            C.ROOT / "scripts/roi_explore/highhit_forward_capture_20261107" / name
        )
    return sorted(set(paths))


def proposal():
    current = dt.datetime.now(dt.timezone.utc)
    if current.astimezone(C.JST).date() >= dt.date(2026, 11, 8):
        raise ValueError("fixed_start_no_longer_future_do_not_silently_move_window")
    models = {}
    for arm, (version, bundle_sha) in SOURCE_MODELS.items():
        original = C.ROOT / "artifacts/model_versions" / version
        destination = C.STUDY / "models" / arm
        if C.sha(original / "bundle.json") != bundle_sha:
            raise ValueError("source_bundle_changed")
        shutil.copytree(original, destination)
        models[arm] = {
            "model_version": version,
            "package_dir": str(destination.relative_to(C.ROOT)),
            "bundle_sha256": bundle_sha,
        }
        original_files = {
            str(p.relative_to(original)): C.sha(p)
            for p in original.rglob("*")
            if p.is_file()
        }
        if original_files != {
            str(p.relative_to(destination)): C.sha(p)
            for p in destination.rglob("*")
            if p.is_file()
        }:
            raise ValueError("immutable_package_copy_differs")
    input_path = (
        C.ROOT
        / "artifacts/135-mixture-reproducibility/recent-owned-54586a4bf86c/inputs.pkl"
    )
    with input_path.open("rb") as stream:
        stage = pickle.load(stream)["lambdas"]
    if any(
        value["fit_through"] != "2025-12-28" or value["fallback"]
        for value in stage.values()
    ):
        raise ValueError("unexpected_fixed_stage_provenance")
    stage_path = C.STUDY / "fixed-stage.json"
    C.publish(
        stage_path,
        {
            "source_sha256": C.sha(input_path),
            "regimes": stage,
            "carry_to_2027": "unchanged shared 2026 stage; no refit",
        },
    )
    runtime = C.STUDY / "runtime"
    original_hashes = {}
    paths = [stage_path]
    for original in source_paths():
        relative = original.relative_to(C.ROOT)
        original_hashes[str(relative)] = C.sha(original)
        target = runtime / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        if C.sha(target) != original_hashes[str(relative)]:
            raise ValueError("frozen_source_copy_differs")
        paths.append(target)
    for arm in models.values():
        paths.extend(p for p in C.resolve(arm["package_dir"]).rglob("*") if p.is_file())
    bindings = {
        str(path.relative_to(C.ROOT)): C.sha(path) for path in sorted(set(paths))
    }
    policy = C.read_json(POLICY)
    payload = {
        "kind": C.KIND,
        "schema_version": 1,
        "study_id": "forecast-adoption-20261107",
        "workspace_root": str(C.ROOT),
        "frozen_source_root": str(runtime.relative_to(C.ROOT)),
        "source_origin_sha256": original_hashes,
        "runtime_versions": C.runtime_versions(),
        "frozen_at": current.isoformat(),
        "selection_used_through": "2026-11-07",
        "window": {"from": "2026-11-08", "to": "2027-02-07", "min_eval_days": 24},
        "bootstrap": {"b": 4000, "alpha": 0.0125, "seed": 20261108, "unit": "race_day"},
        "primary_regime": "preweight",
        "secondary_regime": "full",
        "arms": models,
        "deployment": {"kind": "fixed_all_seed_mixture", "seeds": [42, 43, 44]},
        "stage": {
            "path": str(stage_path.relative_to(C.ROOT)),
            "sha256": C.sha(stage_path),
            "fit_through": "2025-12-28",
            "fixed_across_years": True,
        },
        "coefficient_policy": {
            "valid_year": 2026,
            "grace_years": 1,
            "fixed_through": "2027-02-07",
        },
        "capture": {
            "margin_seconds": 300,
            "max_clock_skew_seconds": 5,
            "must_match_active_control": True,
            "no_target_result_values": True,
        },
        "coverage": {
            "minimum_race_fraction": 0.8,
            "scope": "all scheduled races known to app DB in registered window",
            "unknown_schedule_blocks_adoption": True,
        },
        "records_root": str((C.STUDY / "records").relative_to(C.ROOT)),
        "final_receipt": str((C.STUDY / "final/decision.json").relative_to(C.ROOT)),
        "guards": {
            name: policy["gate_template"][name]
            for name in (
                "top_noninferior",
                "calibration",
                "subgroup_guard",
                "recent_guard",
            )
        },
        "source_and_artifact_sha256": bindings,
        "supersession": {
            "136_future_start_only": "new reserved future comparison overlaps 133",
            "136_coefficient_year": "fixed 2026 coefficients; existing one-year grace",
            "133_original_unchanged": True,
            "reuse_past_records": False,
        },
        "activation": {
            "automatic": False,
            "require_historical_recent_guards": True,
            "require_serving_lambda_contract": True,
            "require_normal_promotion_checks": True,
        },
        "seed_noise": {
            "scope": "fixed serialized ensemble conditional inference",
            "single_model_sd_transferred": False,
        },
    }
    manifest = {
        "bundle_id": payload["study_id"],
        "bundle_manifest_sha256": models["candidate"]["bundle_sha256"],
        "anchor_model_sha256": models["control"]["bundle_sha256"],
        "confirmation_kind": "fixed_all_seed_ensemble_v1",
        "deployment": {
            "kind": "fixed_all_seed_mixture",
            "seeds": [42, 43, 44],
            "member_count": 12,
        },
        "selection_used_through": payload["selection_used_through"],
        "frozen_at": payload["frozen_at"],
        "eval_window": payload["window"],
        "primary_regime": "preweight",
        "power_plan_ref": str(PLAN.relative_to(C.ROOT)),
        "protocol_payload_sha256": _hash(payload),
    }
    return {"payload": payload, "manifest": manifest}


def prepare():
    C.STUDY.mkdir(parents=True, exist_ok=True)
    with (C.STUDY / ".prepare.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if C.REGISTRATION.exists():
            raise FileExistsError("registration_exists_no_overwrite_or_new_slot")
        journal = C.STUDY / "preparation.json"
        if journal.exists():
            prepared = C.read_json(journal)
            for name, expected in prepared["payload"][
                "source_and_artifact_sha256"
            ].items():
                if C.sha(C.resolve(name)) != expected:
                    raise ValueError("prepared_dependency_changed_no_implicit_rebuild")
            if (
                _hash(prepared["payload"])
                != prepared["manifest"]["protocol_payload_sha256"]
            ):
                raise ValueError("prepared_payload_changed")
        else:
            prepared = proposal()
            C.publish(journal, prepared)
        environment = dict(os.environ)
        environment["HORSERACING_FORECAST_WORKSPACE"] = str(C.ROOT)
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            environment[name] = "1"
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from scripts.roi_explore.forecast_adoption_20261107 "
                    "import contract as c; "
                    "r=c.read_json(c.STUDY/'preparation.json')['payload']; "
                    "c.assert_runtime(r); c.load_models(r); "
                    "c.stages(r); c.assert_runtime(r); "
                    "print({'frozen_runtime_native_load': 'PASS', "
                    "'target_result_values_read': False})"
                ),
            ],
            cwd=C.resolve(prepared["payload"]["frozen_source_root"]),
            env=environment,
            check=True,
        )
        reservation = reserve(prepared["manifest"])
        registration = {
            **prepared["payload"],
            "reservation_manifest": prepared["manifest"],
            "reservation": reservation,
        }
        C.publish(C.REGISTRATION, registration)
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from scripts.roi_explore.forecast_adoption_20261107 "
                    "import contract as c; c.load_registration(); "
                    "print({'frozen_registration_validation': 'PASS'})"
                ),
            ],
            cwd=C.resolve(registration["frozen_source_root"]),
            env=environment,
            check=True,
        )
        return registration


if __name__ == "__main__":
    result = prepare()
    print(
        {
            "status": "FUTURE_TRIAL_RESERVED",
            "window": result["window"],
            "budget_year": result["reservation"]["year"],
            "slot": result["reservation"]["slot"],
            "results_read": False,
            "active_changed": False,
        }
    )
