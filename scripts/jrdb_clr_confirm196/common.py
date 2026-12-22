"""Fixed15-seed FULL_SMALL follow-up contracts; the completed195 study is immutable."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import category_maps as category_maps
from horseracing_training.jrdb_feature_cycle179.model import design_matrix as design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore as ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.runner import _eligible, runtime
from scripts.jrdb_clr_update195 import runner as OLD
from scripts.jrdb_race_probe190 import objective as O

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-confirm196"
TRAIN = BASE / "training"
CONTRACT = "jrdb-clr-confirm196-v1"
OLD_REG = ROOT / "artifacts/jrdb-clr-update195/training/registration.json"
RECIPE = copy.deepcopy(OLD.RECIPES["FULL_SMALL"])
NUMERIC = tuple(OLD.BASELINE_NUM) + tuple(RECIPE["numeric"])
CATEGORICAL = tuple(OLD.BASELINE_CAT)
FEATURES = NUMERIC + CATEGORICAL
ROUNDS = 300
KEEP = tuple(OLD.KEEP)
FOLDS = {name: {**copy.deepcopy(OLD.FOLDS[name]), "seeds": 15}
         for name in ("h2_2026", "latest")}
STAGES = tuple(FOLDS)
LIMITS = {"max_workers": 1, "max_starts": 27, "worker_seconds": 18000,
          "max_fit_seconds": 600, "max_rss_bytes": 16 * 1024**3}
COMPARISON_PROFILE = {
    "candidate": "0.5*frozen_year_start112_mean15+0.5*FULL_SMALL_conditional146_mean15",
    "control": "0.5*frozen_year_start112_mean15+0.5*businessCLR_mean15",
    "seeds": list(range(1, 16)), "no_selection": True,
    "weight_definition": "uniform", "train_from": "2007-01-01",
    "post_blend_normalization": False, "new_112_fits": 0,
    "posthoc_recipe_followup": True, "unseen_holdout": False,
    "historical_point_in_time_proven": False, "automatic_adoption": False,
    "synthetic_native_fits": 0, "reserved_starts": 0,
}
GATE = {"bootstrap_replicates": 20000, "bootstrap_seed": 20261118,
        "nominal_confidence": 0.99, "sensitivity_confidence": 0.9975,
        "noninferiority_margin": 0.002, "zero_tolerance": 1e-12,
        "raw_logloss_delta_limit": 0.0002, "brier_delta_limit": 0.0001,
        "ece_ratio_limit": 1.5, "ece_absolute_tolerance": 0.001,
        "minimum_races": 100, "minimum_days": 20,
        "latest_quote": "速報SED記載単勝オッズ（確定未証明）",
        "prior_research_multiplicity_adjusted": False,
        "confirmatory_independent_improvement_claim": False}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def regular(path):
    p = Path(path).absolute()
    require(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)),
            "REGULAR_INPUT_REQUIRED")
    return p


def sha(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


file_sha = sha


def read(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, "DUPLICATE_JSON_KEY")
            value[key] = item
        return value
    value = json.loads(regular(path).read_bytes(), object_pairs_hook=unique,
                       parse_constant=lambda _: require(False, "NONFINITE_JSON"))
    require(isinstance(value, dict), "JSON_OBJECT_REQUIRED")
    return value


def sealed(value, key):
    require(value.get(key) == identity_sha({k: v for k, v in value.items() if k != key}),
            "JSON_SEAL_CHANGED")
    return value


def write_sealed(store, relative, value, key):
    result = {**value, key: identity_sha(value)}
    store.write_json(relative, result)
    return result


def descriptor(path):
    p = regular(path).absolute()
    return {"path": str(p), "file_sha": sha(p)}


def validate_job(job):
    require(isinstance(job, dict) and set(job) == {"config", "fold", "seed"}
            and job["config"] == "FULL_SMALL" and job["fold"] in FOLDS
            and type(job["seed"]) is int and 1 <= job["seed"] <= 15,
            "JOB_NOT_REGISTERED")
    return job


def job_id(job):
    validate_job(job)
    return f"FULL_SMALL/fold={job['fold']}/seed={job['seed']}"


def all_jobs(reg, stage):
    require(stage in STAGES, "STAGE_INVALID")
    return [{"config": "FULL_SMALL", "fold": stage, "seed": s} for s in range(1, 16)]


def new_jobs(reg, stage):
    return [j for j in all_jobs(reg, stage) if stage != "h2_2026" or j["seed"] >= 4]


def job_window(job):
    validate_job(job)
    f = FOLDS[job["fold"]]
    return {"train_from": "2007-01-01", "training_cutoff": f["train_end"],
            "target_start": f["target_start"], "target_end": f["target_end"]}


def keys_sha(frame):
    return OLD.ordered_keys_sha(frame)


ordered_keys_sha = keys_sha


def validate_registration(path):
    reg = sealed(read(path), "registration_sha")
    require(reg.get("experiment_contract_version") == CONTRACT
            and reg.get("source_contract_sha") == CONTRACT_SHA
            and reg.get("source_contract_version") == VERSION
            and reg.get("runtime") == runtime()
            and reg.get("recipe") == RECIPE and reg.get("rounds") == ROUNDS
            and reg.get("folds") == FOLDS and reg.get("limits") == LIMITS
            and reg.get("comparison_profile") == COMPARISON_PROFILE
            and reg.get("evaluation_gate") == GATE
            and reg.get("automatic_adoption") is False
            and reg.get("reserved_starts") == 0,
            "REGISTERED_DESIGN_CHANGED")
    require(Path(reg["artifact_root"]) == TRAIN, "ARTIFACT_ROOT_CHANGED")
    data = reg["dataset"]
    require(data["numeric"] == list(NUMERIC) and data["categorical"] == list(CATEGORICAL)
            and len(FEATURES) == len(set(FEATURES)) == 146, "FEATURE_SCHEMA_CHANGED")
    require(len(reg["reused_small"]) == 3
            and [x["job"] for x in reg["reused_small"]] == all_jobs(reg, "h2_2026")[:3],
            "REUSED_JOB_SET_CHANGED")
    for ref in (reg["dataset_manifest"], reg["parent_registration"], reg["guard"], reg["input_proof"]):
        require(sha(ref["path"]) == ref["file_sha"], "REGISTERED_INPUT_PROOF_CHANGED")
    proof = sealed(read(reg["input_proof"]["path"]), "input_sha")
    require(proof["status"] == "PASS" and proof["dataset"] == data
            and proof["reused_small"] == reg["reused_small"]
            and proof["fixed_parents"] == reg["fixed_parents"]
            and proof["guard"] == reg["guard"], "INPUT_PROOF_CONTRACT_CHANGED")
    require(reg["parent_registration"]["path"] == str(OLD_REG), "PARENT_STUDY_CHANGED")
    require(set(reg["fixed_parents"]) == set(STAGES)
            and all(set(reg["fixed_parents"][s]) == {"112", "business_clr"} for s in STAGES),
            "FIXED_PARENT_ROLE_SET_CHANGED")
    for stage in STAGES:
        for role in ("112", "business_clr"):
            parents = reg["fixed_parents"][stage][role]
            require([p["seed"] for p in parents] == list(range(1, 16))
                    and all(p["training_cutoff"] == "2025-12-31" for p in parents),
                    "FIXED_PARENT_CUTOFF_OR_SEEDS_CHANGED")
    require(isinstance(reg.get("code_hashes"), dict) and str(Path(__file__).resolve()) in reg["code_hashes"],
            "SOURCE_PINS_REQUIRED")
    for p, h in reg["code_hashes"].items():
        require(sha(p) == h, "REGISTERED_CODE_CHANGED")
    require(isinstance(reg.get("source_proofs"), list) and bool(reg["source_proofs"]),
            "SOURCE_PROOF_LIST_REQUIRED")
    for ref in reg["source_proofs"]:
        require(sha(ref["path"]) == ref["file_sha"], "SOURCE_PROOF_CHANGED")
    return reg


def check_guard(reg):
    ref = reg["guard"]
    require(sha(ref["path"]) == ref["file_sha"], "GUARD_BYTES_CHANGED")
    guard = sealed(read(ref["path"]), "guard_sha")
    require(guard["guard_sha"] == ref["guard_sha"], "GUARD_SEAL_CHANGED")
    require(len(guard["protected_files"]) == guard["count"] > 18500, "GUARD_SCOPE_CHANGED")
    for p, h in guard["protected_files"].items():
        require(sha(p) == h, "PROTECTED_INPUT_CHANGED")
    return True


def production_matches(reg):
    for name in ("production_snapshot", "morning_snapshot"):
        s = reg[name]
        p, h = (s["config_path"], s["config_file_sha"]) if name == "production_snapshot" else (s["settings_path"], s["settings_file_sha"])
        require(sha(p) == h, "PRODUCTION_CONFIG_CHANGED")
        for p, h in s["code_hashes"].items():
            require(sha(p) == h, "PRODUCTION_CODE_CHANGED")
    return True


def load_rows(reg):
    data = reg["dataset"]
    require(sha(data["path"]) == data["file_sha"], "DATASET_CHANGED")
    rows = _eligible(pd.read_parquet(data["path"]))
    require(not rows.duplicated(["race_id", "horse_id", "horse_number", "race_date"]).any(),
            "DUPLICATE_DATASET_KEYS")
    return rows


def fit_inputs(reg, job):
    validate_job(job)
    f, w = load_rows(reg), job_window(job)
    dates = pd.to_datetime(f.race_date)
    train = f.loc[dates.between(w["train_from"], w["training_cutoff"])].copy()
    target = f.loc[dates.between(w["target_start"], w["target_end"])].copy()
    require(len(train) >= 50000 and len(target) > 0
            and pd.to_datetime(train.race_date).max() < pd.to_datetime(target.race_date).min()
            and not set(train.race_id).intersection(target.race_id), "INVALID_TRAINING_WINDOW")
    require(set(FEATURES).issubset(train), "FEATURES_MISSING")
    O.group_profile(train)
    O.group_profile(target)
    return train, target


def uniform_profile(train, cutoff):
    values = np.ones(len(train), dtype="<f8")
    return {"definition": "uniform", "applied_to_dataset": False, "cutoff": cutoff,
            "rows": len(train), "min": 1.0, "max": 1.0, "mean": 1.0,
            "sha256_float64_le": hashlib.sha256(values.tobytes()).hexdigest()}
