"""Compile a read-only model registration for the fixed YEAR_END_RATE25 shadow."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/jrdb-clr-shadow199.json"
BASE = ROOT / "artifacts/jrdb-clr-shadow199"
SCHEMA = "jrdb-clr-shadow199-config-v1"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def regular(path):
    p = Path(path).absolute()
    require(
        p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)),
        "SHADOW_REGULAR_FILE_REQUIRED",
    )
    return p


def sha(path):
    with regular(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected=None, seal=None):
    p = regular(path)
    require(expected is None or sha(p) == expected, "SHADOW_FILE_CHANGED")

    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, "SHADOW_DUPLICATE_JSON_KEY")
            result[k] = v
        return result

    value = json.loads(
        p.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "SHADOW_NONFINITE_JSON"),
    )
    require(isinstance(value, dict), "SHADOW_JSON_OBJECT_REQUIRED")
    if seal:
        require(
            value.get(seal)
            == identity_sha({k: v for k, v in value.items() if k != seal}),
            "SHADOW_SEAL_CHANGED",
        )
    return value


def descriptor(path):
    p = regular(path)
    return {"path": str(p), "file_sha": sha(p)}


def compile_config(*, root=ROOT, output=CONFIG):
    root, output = Path(root).absolute(), Path(output).absolute()
    source = root / "artifacts/jrdb-clr-yearend198"
    regpath, donepath, reportpath = (
        source / n
        for n in ("registration.json", "training-complete.json", "report.json")
    )
    reg = read(regpath)
    done = read(donepath, seal="complete_sha")
    report = read(reportpath, seal="report_sha")
    require(
        done["status"] == "COMPLETE"
        and done["registration_file_sha"] == sha(regpath)
        and report["status"] == "SCORED"
        and report["training_registration_file_sha"] == sha(regpath)
        and report["training_complete_file_sha"] == sha(donepath),
        "SHADOW_198_COMPLETION_REQUIRED",
    )
    require(
        report["total_compared_conditions"] == 15
        and report["small_native_target_calls"] == 75
        and report["automatic_adoption"] is False
        and report["unseen_holdout"] is False,
        "SHADOW_198_SCOPE_CHANGED",
    )
    models = []
    for seed in range(1, 16):
        if seed <= 3:
            item = reg["reused"][seed - 1]
            require(item["seed"] == seed, "SHADOW_REUSED_SEED_CHANGED")
            mp, bp = Path(item["manifest"]["path"]), Path(item["model"]["path"])
            m = read(mp, item["manifest"]["file_sha"], "manifest_sha")
            require(sha(bp) == item["model"]["file_sha"], "SHADOW_MODEL_CHANGED")
        else:
            item = done["fits"][seed - 4]
            require(item["seed"] == seed, "SHADOW_NEW_SEED_CHANGED")
            mp, bp = (
                source / f"fits/seed={seed}/manifest.json",
                source / f"fits/seed={seed}/model.txt",
            )
            m = read(mp, item["manifest_file_sha"], "manifest_sha")
            require(
                m["registration_file_sha"] == sha(regpath)
                and sha(bp) == item["model_sha"],
                "SHADOW_MODEL_CHANGED",
            )
        require(
            m["training_cutoff"] == "2025-12-31"
            and m["training_rows"] == 857267
            and m["rounds"] == m["actual_iterations"] == 300
            and len(m["features"]) == 146
            and m["params"]["seed"] == seed
            and m["params"]["num_leaves"] == 31
            and m["params"]["min_data_in_leaf"] == 2000
            and m["params"]["lambda_l2"] == 50,
            "SHADOW_YEAR_END_SMALL_PROFILE_CHANGED",
        )
        require(
            all(m[k] == v for k, v in reg["inputs"].items())
            and sha(bp) == m["model_sha"],
            "SHADOW_INPUT_PROFILE_CHANGED",
        )
        require(
            report["physical_references"].get(str(mp)) == sha(mp)
            and report["physical_references"].get(str(bp)) == sha(bp),
            "SHADOW_198_PROOF_MISSING",
        )
        models.append(
            {
                "seed": seed,
                "manifest": descriptor(mp),
                "model": descriptor(bp),
                "manifest_sha": m["manifest_sha"],
            }
        )
    activation_path = root / "config/source-exclusive-model180.json"
    activation = read(activation_path, seal="activation_sha")
    promotions = {}
    for key in ("jrdb112_adoption", "jrdb_clr_adoption"):
        ref = activation[key]
        value = read(ref["promotion_path"], ref["promotion_file_sha"], "promotion_sha")
        promotions[key] = value
    clr = promotions["jrdb_clr_adoption"]
    require(
        clr["model_version"] == "mev-ens15-native191-clr-v1"
        and len(clr["model_shas"]) == 15
        and len(promotions["jrdb112_adoption"]["model_shas"]) == 15,
        "SHADOW_FIXED_PRODUCTION_CHANGED",
    )
    refs = {str(p): sha(p) for p in (regpath, donepath, reportpath, Path(__file__))}
    for item in models:
        for key in ("manifest", "model"):
            refs[item[key]["path"]] = item[key]["file_sha"]
    for key in promotions:
        ref = activation[key]
        refs[ref["promotion_path"]] = ref["promotion_file_sha"]
    proof = {
        "status": "MODEL_REGISTRATION_COMPILED",
        "schema_version": "jrdb-clr-shadow199-registration-v1",
        "compiled_at": dt.datetime.now(dt.UTC).isoformat(),
        "source198_registration": descriptor(regpath),
        "source198_completion": descriptor(donepath),
        "source198_report": descriptor(reportpath),
        "model_count": 15,
        "models": models,
        "new_fits": 0,
        "native_model_loads": 0,
        "physical_references": refs,
    }
    proof["registration_sha"] = identity_sha(proof)
    proof_path = root / "artifacts/jrdb-clr-shadow199/model-registration.json"
    ArtifactStore(proof_path.parent).write_json(proof_path.name, proof)
    config = {
        "schema_version": SCHEMA,
        "enabled": True,
        "effective_from": "2026-11-21",
        "effective_through": "2026-12-31",
        "event_offset_minutes": 5,
        "condition": "YEAR_END_RATE25",
        "rate_within_conditional_half": 0.25,
        "weights": {"win112": 0.5, "winCLR": 0.375, "yearend_small": 0.125},
        "formula": "0.75*actual_control+0.25*(0.5*same_parent112+0.5*yearend_small_mean15)",
        "post_blend_normalization": False,
        "automatic_adoption": False,
        "artifact_root": str(root / "artifacts/jrdb-clr-shadow199"),
        "service_artifact_root": str(root / "artifacts/source-exclusive180/service"),
        "production_model_version": clr["model_version"],
        "production_model_shas": {
            "win112": promotions["jrdb112_adoption"]["model_shas"],
            "winCLR": clr["model_shas"],
        },
        "production_promotions": {k: activation[k] for k in promotions},
        "model_registration": descriptor(proof_path),
        "models": models,
        "feature_names": reg["inputs"]["features"],
        "objective_profile": reg["inputs"]["objective_profile"],
        "runtime": reg["inputs"]["runtime"],
        "max_capture_seconds": 20,
        "minimum_review_races": 100,
        "minimum_review_days": 20,
    }
    config["config_sha"] = identity_sha(config)
    ArtifactStore(output.parent).write_json(output.name, config)
    return config


def load_config(path=CONFIG):
    value = read(path, seal="config_sha")
    require(
        value.get("schema_version") == SCHEMA
        and value.get("condition") == "YEAR_END_RATE25"
        and value.get("rate_within_conditional_half") == 0.25
        and value.get("weights")
        == {"win112": 0.5, "winCLR": 0.375, "yearend_small": 0.125}
        and value.get("event_offset_minutes") == 5
        and value.get("post_blend_normalization") is False
        and value.get("automatic_adoption") is False
        and value.get("effective_from") == "2026-11-21"
        and value.get("effective_through") == "2026-12-31",
        "SHADOW_CONFIG_SCOPE_CHANGED",
    )
    proof = read(
        value["model_registration"]["path"],
        value["model_registration"]["file_sha"],
        "registration_sha",
    )
    require(
        proof["status"] == "MODEL_REGISTRATION_COMPILED"
        and proof["models"] == value["models"]
        and [m["seed"] for m in value["models"]] == list(range(1, 16)),
        "SHADOW_MODEL_REGISTRATION_CHANGED",
    )
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CONFIG)
    args = parser.parse_args()
    result = compile_config(output=args.output)
    print(json.dumps({"status": "COMPILED", "config_sha": result["config_sha"]}))
