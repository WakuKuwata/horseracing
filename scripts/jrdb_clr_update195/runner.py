"""Isolated, budgeted 195 fixed-parent conditional update fits; no database, HTTP or production mutation.

The controller starts one owned child at a time. All starts (including failures)
are written before launch, and six starts / 120 seconds remain charged to smoke
work. A completed job is reused only after its full native prediction replay.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import (
    FIXED_PARAMS,
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.runner import (
    _eligible,
    runtime,
)

from scripts.jrdb_feature_probe181.features import P_FEATURES
from scripts.jrdb_feature_probe182.runner import (
    BASELINE_CAT as C100,
)
from scripts.jrdb_feature_probe182.runner import (
    BASELINE_NUM as N100,
)
from scripts.jrdb_feature_probe182.runner import (
    T_CAT,
    T_NUM,
)

from scripts.jrdb_clr_probe192.features import R_NUM
from scripts.jrdb_race_probe190 import objective as O

MODULE = "scripts.jrdb_clr_update195.runner"
SAFE_ARTIFACT_ROOT = (
    Path(__file__).resolve().parents[2] / "artifacts/jrdb-clr-update195"
)
ROUNDS = 300
BASELINE_NUM, BASELINE_CAT = N100 + T_NUM, C100 + T_CAT
P_NUM = tuple(P_FEATURES)

CONFIGS = ("FULL_STD", "Y7_STD", "FULL_SMALL", "Y7_SMALL")
FIT_ARMS = ("Y7_STD", "FULL_SMALL", "Y7_SMALL")
ARMS = FIT_ARMS
COND_ARMS = FIT_ARMS
FOLDS = {
    "h1_2025": {
        "train_end": "2024-12-31",
        "target_start": "2025-01-11",
        "target_end": "2025-06-30",
        "seeds": 3,
    },
    "h1_2026": {
        "train_end": "2025-12-31",
        "target_start": "2026-01-10",
        "target_end": "2026-06-30",
        "seeds": 3,
    },
    "h2_2026": {
        "train_end": "2026-06-30",
        "target_start": "2026-07-11",
        "target_end": "2026-11-01",
        "seeds": 3,
    },
    "latest": {
        "train_end": "2026-11-01",
        "target_start": "2026-11-14",
        "target_end": "2026-11-15",
        "seeds": 15,
    },
}
COHORTS = FOLDS
Y7_STARTS = {
    "h1_2025": "2018-01-01",
    "h1_2026": "2019-01-01",
    "h2_2026": "2019-07-01",
    "latest": "2019-11-02",
}
STAGES = {
    "early": {"folds": ["h1_2025", "h1_2026"], "seeds": 3},
    "h2": {"folds": ["h2_2026"], "seeds": 3},
    "latest": {"folds": ["latest"], "seeds": 15},
}
RECIPES = {
    config: {
        "numeric": list(P_NUM + tuple(R_NUM)),
        "categorical": [],
        "params": {
            **FIXED_PARAMS,
            "objective": "cond_logit190",
            "metric": "None",
            "boost_from_average": False,
            **(
                {"num_leaves": 31, "min_data_in_leaf": 2000, "lambda_l2": 50.0}
                if config.endswith("SMALL")
                else {}
            ),
        },
        "rounds": 300,
        "window": "trailing7calendar_years"
        if config.startswith("Y7_")
        else "full_since2007",
        "capacity": "small31_2000_50"
        if config.endswith("SMALL")
        else "standard63_1000_10",
    }
    for config in CONFIGS
}
WEIGHT_DEFINITION = {config: "uniform" for config in CONFIGS}
LIMITS = {
    "max_workers": 1,
    "max_starts": 48,
    "worker_seconds": 18000,
    "max_fit_seconds": 600,
    "max_rss_bytes": 16 * 1024**3,
}
SMOKE_RESERVED_STARTS = 6
SMOKE_RESERVED_SECONDS = 120
FIT_FILES = {"model.txt", "manifest.json", "feature_spec.json", "predictions.parquet"}
KEEP = (
    "race_id",
    "horse_id",
    "horse_number",
    "race_date",
    "won",
    "finish_order",
    "result_status",
    "odds",
    "field_size",
)
SPEC_KEYS = (
    "features",
    "numeric",
    "categorical",
    "cat_maps",
    "observed_categories",
    "job",
    "config",
    "fold",
    "fit_role",
    "target_start",
    "target_end",
    "train_from",
    "training_cutoff",
    "source_contract_sha",
    "registration_sha",
    "training_weights",
    "recipe",
    "objective_profile",
    "training_group_profile",
    "target_group_profile",
    "selection_binding",
    "selection_policy",
    "checkpoint_rounds",
)
SHA = re.compile(r"[a-f0-9]{64}")


class ProbeRefused(ValueError):
    """Only first-party constant reason codes are ever emitted by the CLI."""


def require(value, reason):
    if not value:
        raise ProbeRefused(reason)


def sealed(value, key):
    require(
        value.get(key) == identity_sha({k: v for k, v in value.items() if k != key}),
        "LEDGER_RECORD_CHANGED",
    )
    return value


def write_sealed(store, path, value, key):
    document = {**value, key: identity_sha(value)}
    store.write_json(path, document)
    return document


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    value = json.loads(
        Path(path).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "NONFINITE_JSON"),
    )
    require(isinstance(value, dict), "JSON_OBJECT_REQUIRED")
    return value


def regular(path):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "REGULAR_INPUT_REQUIRED",
    )
    return path


def validate_registration(path):
    from . import evaluate as E

    reg = sealed(read(regular(path)), "registration_sha")
    require(
        reg.get("experiment_contract_version") == "jrdb-clr-update195-v1"
        and reg.get("source_contract_version") == VERSION
        and reg.get("source_contract_sha") == CONTRACT_SHA
        and reg.get("runtime") == runtime()
        and identity_sha(reg.get("params")) == identity_sha(FIXED_PARAMS)
        and type(reg.get("rounds")) is int
        and reg["rounds"] == ROUNDS
        and identity_sha(reg.get("conditional_objective_profile"))
        == identity_sha(O.PROFILE)
        and identity_sha(reg.get("configs")) == identity_sha(list(CONFIGS))
        and identity_sha(reg.get("fit_arms")) == identity_sha(list(FIT_ARMS))
        and identity_sha(reg.get("recipes")) == identity_sha(RECIPES)
        and identity_sha(reg.get("folds")) == identity_sha(FOLDS)
        and identity_sha(reg.get("stages")) == identity_sha(STAGES)
        and identity_sha(reg.get("limits")) == identity_sha(LIMITS)
        and reg.get("weight_definition") == WEIGHT_DEFINITION
        and reg.get("evaluation_gate") == E.GATE
        and reg.get("blend_definitions") == E.BLENDS
        and reg.get("control_definition") == E.CONTROL_DEFINITION
        and identity_sha(reg.get("selection_policy"))
        == identity_sha(E.SELECTION_POLICY)
        and type(reg.get("smoke_reserved_starts")) is int
        and reg["smoke_reserved_starts"] == 6
        and type(reg.get("smoke_reserved_seconds")) is int
        and reg["smoke_reserved_seconds"] == 120,
        "REGISTERED_DESIGN_CHANGED",
    )
    require(
        reg.get("automatic_adoption") is False
        and reg.get("historical_revised") is True
        and reg.get("historical_point_in_time_proven") is False
        and reg.get("unseen_holdout") is False,
        "REGISTERED_RESEARCH_SCOPE_CHANGED",
    )
    require(
        file_sha(regular(reg["dataset_manifest_path"]))
        == reg["dataset_manifest_file_sha"],
        "DATASET_MANIFEST_CHANGED",
    )
    require(
        isinstance(reg.get("source_proofs"), list) and bool(reg["source_proofs"]),
        "SOURCE_PROOF_REFERENCES_REQUIRED",
    )
    require(
        isinstance(reg.get("parent_snapshots"), list) and bool(reg["parent_snapshots"]),
        "PARENT_SNAPSHOT_REFERENCES_REQUIRED",
    )
    for field in ("source_proofs", "parent_snapshots"):
        for descriptor in reg[field]:
            require(
                isinstance(descriptor, dict)
                and file_sha(regular(descriptor.get("path", "")))
                == descriptor.get("file_sha"),
                "SOURCE_OR_PARENT_SNAPSHOT_CHANGED",
            )
    ref = reg.get("reuse_proof", {})
    require(
        isinstance(ref, dict)
        and file_sha(regular(ref.get("path", ""))) == ref.get("file_sha"),
        "REUSED_TRAINING_PROJECTION_PROOF_CHANGED",
    )
    require(
        file_sha(regular(reg["before_research_path"]))
        == reg["before_research_file_sha"],
        "BEFORE_RESEARCH_GUARD_CHANGED",
    )
    guard = sealed(read(reg["before_research_path"]), "guard_sha")
    require(
        guard["guard_sha"] == reg.get("before_research_guard_sha"),
        "BEFORE_RESEARCH_SEMANTIC_GUARD_CHANGED",
    )
    datasets = reg.get("dataset", {})
    require(
        set(datasets) == set(FIT_ARMS)
        and all(isinstance(v, dict) for v in datasets.values()),
        "DATASET_ARMS_INVALID",
    )
    common = {(v.get("path"), v.get("file_sha")) for v in datasets.values()}
    require(len(common) == 1, "COMMON_DATASET_REQUIRED")
    for config, data in datasets.items():
        require(
            data.get("numeric") == RECIPES[config]["numeric"]
            and data.get("categorical") == []
            and len(BASELINE_NUM + BASELINE_CAT) == 112
            and len(set(data["numeric"])) == 34
            and not set(BASELINE_NUM + BASELINE_CAT).intersection(data["numeric"]),
            "EXTRA_FEATURE_SCHEMA_INVALID",
        )
    for path, digest in common:
        require(file_sha(regular(path)) == digest, "DATASET_CHANGED")
    pins = reg.get("code_hashes", {})
    require(
        isinstance(pins, dict) and str(Path(__file__).resolve()) in pins,
        "RUNNER_SOURCE_PIN_REQUIRED",
    )
    for path, digest in pins.items():
        require(
            SHA.fullmatch(str(digest)) is not None
            and file_sha(regular(path)) == digest,
            "REGISTERED_SOURCE_CHANGED",
        )
    root = Path(reg.get("artifact_root", ""))
    require(
        root.is_absolute()
        and ".." not in root.parts
        and root.is_relative_to(SAFE_ARTIFACT_ROOT)
        and root != SAFE_ARTIFACT_ROOT
        and not any(p.is_symlink() for p in (root, *root.parents)),
        "EXPLICIT_ARTIFACT_ROOT_REQUIRED",
    )
    return reg


def stage_jobs(reg, stage, selection=None):
    require(stage in STAGES, "STAGE_INVALID")
    configs = FIT_ARMS
    if stage == "latest":
        selection = (
            load_selection(reg)
            if selection is None
            else validate_selection(reg, selection)
        )
        configs = (
            ()
            if selection["selected_config"] == "FULL_STD"
            else (selection["selected_config"],)
        )
    return [
        {"config": config, "fold": fold, "seed": seed}
        for config in configs
        for fold in STAGES[stage]["folds"]
        for seed in range(1, STAGES[stage]["seeds"] + 1)
    ]


def fit_files(job):
    validate_job(job)
    return FIT_FILES


def validate_job(job):
    require(
        isinstance(job, dict)
        and set(job) == {"config", "fold", "seed"}
        and job["config"] in FIT_ARMS
        and job["fold"] in FOLDS
        and type(job["seed"]) is int
        and 1 <= job["seed"] <= FOLDS[job["fold"]]["seeds"],
        "JOB_NOT_REGISTERED",
    )


def job_id(job):
    validate_job(job)
    return f"{job['config']}/fold={job['fold']}/seed={job['seed']}"


def _start_jobs(reg, start):
    job = start.get("job", {})
    validate_job(job)
    stage = start.get("stage")
    require(stage in STAGES, "STAGE_INVALID")
    require(
        start.get("selection_binding") == selection_binding(reg, job),
        "START_SELECTION_BINDING_CHANGED",
    )
    return stage_jobs(reg, stage)


def input_schema(reg, config):
    require(config in FIT_ARMS, "CONFIG_NOT_REGISTERED")
    data = reg["dataset"][config]
    numeric = list(BASELINE_NUM) + data["numeric"]
    categorical = list(BASELINE_CAT) + data["categorical"]
    require(
        data["numeric"] == RECIPES[config]["numeric"]
        and data["categorical"] == []
        and len(numeric + categorical) == len(set(numeric + categorical)) == 146,
        "FEATURE_COUNT_OR_SCHEMA_CHANGED",
    )
    return data, numeric, categorical


def ordered_keys_sha(frame):
    keys = frame[["race_id", "horse_id", "horse_number", "race_date"]]
    raw = pd.util.hash_pandas_object(keys, index=False).to_numpy("uint64").tobytes()
    return hashlib.sha256(raw).hexdigest()


def job_window(job):
    validate_job(job)
    c = FOLDS[job["fold"]]
    start = Y7_STARTS[job["fold"]] if job["config"].startswith("Y7_") else "2007-01-01"
    return {
        "train_from": start,
        "training_cutoff": c["train_end"],
        "target_start": c["target_start"],
        "target_end": c["target_end"],
    }


def load_rows(reg, arm="Y7_STD"):
    data, _, _ = input_schema(reg, arm)
    require(file_sha(regular(data["path"])) == data["file_sha"], "DATASET_CHANGED")
    frame = _eligible(pd.read_parquet(data["path"]))
    require(
        not frame.duplicated(
            ["race_id", "horse_id", "horse_number", "race_date"]
        ).any(),
        "DUPLICATE_DATASET_KEYS",
    )
    dates = pd.to_datetime(frame.race_date)
    require(
        dates.notna().all() and dates.between("2007-01-01", "2026-11-15").all(),
        "FIT_WINDOW_INVALID",
    )
    return frame


def fit_inputs(reg, job):
    validate_job(job)
    _, numeric, categorical = input_schema(reg, job["config"])
    frame = load_rows(reg, job["config"])
    require(
        set(numeric + categorical + list(KEEP)) <= set(frame), "FIT_COLUMNS_MISSING"
    )
    w = job_window(job)
    dates = pd.to_datetime(frame.race_date)
    train = frame.loc[dates.between(w["train_from"], w["training_cutoff"])].copy()
    target = frame.loc[dates.between(w["target_start"], w["target_end"])].copy()
    require(len(train) >= 50000 and len(target) > 0, "FIT_DATA_INSUFFICIENT")
    require(
        pd.to_datetime(train.race_date).max() < pd.to_datetime(target.race_date).min()
        and not set(train.race_id).intersection(target.race_id),
        "FUTURE_TRAINING",
    )
    O.group_profile(train)
    O.group_profile(target)
    return train, target, numeric, categorical, pd.Timestamp(w["train_from"]).year


def training_weights(train, job):
    validate_job(job)
    cutoff = dt.date.fromisoformat(job_window(job)["training_cutoff"])
    dates = pd.to_datetime(train.race_date)
    require(
        len(train) > 0
        and dates.notna().all()
        and dates.le(pd.Timestamp(cutoff)).all()
        and dates.ge(job_window(job)["train_from"]).all(),
        "WEIGHT_TRAINING_WINDOW_INVALID",
    )
    require(
        train.groupby("race_id", sort=False).race_date.nunique().eq(1).all(),
        "WEIGHT_RACE_DATE_CONFLICT",
    )
    return None, {
        "definition": "uniform",
        "cutoff": cutoff.isoformat(),
        "rows": len(train),
        "sha256_float64_le": hashlib.sha256(
            np.ones(len(train), dtype="<f8").tobytes()
        ).hexdigest(),
        "min": 1.0,
        "max": 1.0,
        "mean": 1.0,
        "applied_to_dataset": False,
    }


def recipe_for(config, rounds=None):
    require(config in CONFIGS, "CONFIG_NOT_REGISTERED")
    require(
        rounds is None or (type(rounds) is int and rounds == ROUNDS),
        "ROUND_PROFILE_INVALID",
    )
    recipe = RECIPES[config]
    return {
        **recipe,
        "numeric": list(recipe["numeric"]),
        "categorical": [],
        "params": dict(recipe["params"]),
    }


def objective_profile(config):
    require(config in CONFIGS, "CONFIG_NOT_REGISTERED")
    return O.PROFILE


def native_predict(booster, matrix, target, config, num_iteration=None):
    require(
        config in CONFIGS and num_iteration in (None, 300), "NATIVE_PROFILE_INVALID"
    )
    scores = booster.predict(
        matrix,
        raw_score=True,
        num_threads=1,
        **({"num_iteration": 300} if num_iteration else {}),
    )
    values = O.probabilities(scores, O.sizes_from_ids(target.race_id.to_numpy()))
    require(
        np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
        "INVALID_PREDICTION",
    )
    return values


def validate_selection(reg, selection):
    from . import evaluate as E

    require(
        selection.get("status") == "SELECTED"
        and selection.get("registration_sha") == reg["registration_sha"]
        and selection.get("selected_config") in CONFIGS
        and identity_sha(selection.get("selection_policy"))
        == identity_sha(reg["selection_policy"]),
        "SELECTION_DESIGN_CHANGED",
    )
    report = E.read_report(reg, "early")
    path = Path(reg["artifact_root"]) / "evaluation/early/report.json"
    require(
        selection.get("early_report_file_shas") == {"early": file_sha(regular(path))}
        and selection.get("early_report_shas") == {"early": report["report_sha"]},
        "SELECTION_EARLY_REPORT_BINDING_CHANGED",
    )
    expected = E.selection_from_report(report)
    require(
        isinstance(expected, dict)
        and all(
            key in expected
            and identity_sha(selection.get(key)) == identity_sha(expected[key])
            for key in (
                "selected_config",
                "eligibility",
                "scores",
                "reason",
                "selection_policy",
            )
        ),
        "SELECTION_RULE_DECISION_CHANGED",
    )
    return selection


def load_selection(reg):
    path = Path(reg["artifact_root"]) / "selection.json"
    return validate_selection(reg, sealed(read(regular(path)), "selection_sha"))


def selection_binding(reg, job):
    validate_job(job)
    if job["fold"] in ("h1_2025", "h1_2026"):
        return {}
    selection = load_selection(reg)
    if job["fold"] == "latest":
        require(
            job["config"] == selection["selected_config"], "LATEST_CONFIG_NOT_SELECTED"
        )
    path = Path(reg["artifact_root"]) / "selection.json"
    return {
        "path": str(path),
        "file_sha": file_sha(path),
        "selection_sha": selection["selection_sha"],
        "selected_config": selection["selected_config"],
    }


def fit_context(reg, job):
    return ROUNDS, selection_binding(reg, job), recipe_for(job["config"])


def _fit_identity(reg, job):
    validate_job(job)
    data, numeric, categorical = input_schema(reg, job["config"])
    rounds, choice, recipe = fit_context(reg, job)
    return identity_sha(
        {
            "registration_sha": reg["registration_sha"],
            "job": job,
            "rows_file_sha": data["file_sha"],
            "numeric": numeric,
            "categorical": categorical,
            "train_start_year": pd.Timestamp(job_window(job)["train_from"]).year,
            **job_window(job),
            "weight_definition": "uniform",
            "recipe": recipe,
            "objective_profile": objective_profile(job["config"]),
            "selection_binding": choice,
            "selection_policy": reg["selection_policy"],
            "requested_rounds": rounds,
        }
    )


def prediction_names(job, rounds):
    validate_job(job)
    require(rounds == ROUNDS, "ROUND_PROFILE_INVALID")
    return {ROUNDS: "predictions.parquet"}


def _verify_fit(reg, job, output, *, replay):
    output = Path(output)
    rounds, choice, recipe = fit_context(reg, job)
    require({p.name for p in output.iterdir()} == fit_files(job), "FIT_FILES_CHANGED")
    manifest = sealed(read(regular(output / "manifest.json")), "manifest_sha")
    data, numeric, categorical = input_schema(reg, job["config"])
    require(
        manifest["schema_version"] == "jrdb-clr-update195-model-v1"
        and manifest["fit_identity"] == _fit_identity(reg, job)
        and manifest["job"] == job
        and manifest["registration_sha"] == reg["registration_sha"]
        and manifest["source_contract_sha"] == CONTRACT_SHA
        and manifest["runtime"] == runtime()
        and manifest["params"] == {**recipe["params"], "seed": job["seed"]}
        and manifest["rounds"] == manifest["actual_iterations"] == rounds
        and manifest["recipe"] == recipe
        and manifest["objective_profile"] == objective_profile(job["config"])
        and manifest["selection_binding"] == choice
        and manifest["selection_policy"] == reg["selection_policy"]
        and manifest["fit_role"] == "outer"
        and manifest["numeric"] == numeric
        and manifest["categorical"] == categorical
        and manifest["features"] == numeric + categorical
        and manifest["rows_file_sha"] == data["file_sha"]
        and all(manifest[k] == v for k, v in job_window(job).items())
        and manifest["train_from"] == job_window(job)["train_from"],
        "CACHED_FIT_CONTRACT_CHANGED",
    )
    names = prediction_names(job, rounds)
    require(
        manifest["checkpoint_rounds"] == list(names)
        and set(manifest["prediction_file_shas"]) == set(names.values()),
        "CHECKPOINT_PROFILE_CHANGED",
    )
    for filename, digest in manifest["prediction_file_shas"].items():
        require(
            file_sha(regular(output / filename)) == digest,
            "CACHED_PREDICTION_BYTES_CHANGED",
        )
    require(
        file_sha(regular(output / "model.txt")) == manifest["model_sha"]
        and file_sha(regular(output / "feature_spec.json"))
        == manifest["feature_spec_sha"]
        and manifest["prediction_file_sha"]
        == manifest["prediction_file_shas"]["predictions.parquet"],
        "CACHED_FIT_BYTES_CHANGED",
    )
    require(
        read(output / "feature_spec.json") == {k: manifest[k] for k in SPEC_KEYS},
        "CACHED_FEATURE_SPEC_CHANGED",
    )
    if replay:
        train, target, _n, _c, _start = fit_inputs(reg, job)
        _weights, wa = training_weights(train, job)
        maps, observed = category_maps(train, categorical)
        require(
            manifest["cat_maps"] == maps
            and manifest["observed_categories"] == observed
            and manifest["training_rows"] == len(train)
            and manifest["target_rows"] == len(target)
            and manifest["train_keys_sha"] == ordered_keys_sha(train)
            and manifest["target_keys_sha"] == ordered_keys_sha(target)
            and manifest["training_weights"] == wa
            and manifest["training_group_profile"] == O.group_profile(train)
            and manifest["target_group_profile"] == O.group_profile(target),
            "CACHED_TRAIN_ONLY_CONTEXT_CHANGED",
        )
        booster = lgb.Booster(model_str=(output / "model.txt").read_text())
        require(
            booster.feature_name() == manifest["features"]
            and booster.num_feature() == len(manifest["features"])
            and booster.current_iteration() == rounds,
            "CACHED_BOOSTER_PROFILE_CHANGED",
        )
        xt = design_matrix(target, manifest)
        for prefix, filename in names.items():
            prediction = pd.read_parquet(output / filename)
            require(
                prediction[list(KEEP)]
                .reset_index(drop=True)
                .equals(target[list(KEEP)].reset_index(drop=True))
                and prediction.seed.eq(job["seed"]).all(),
                "CACHED_PREDICTION_FIELDS_CHANGED",
            )
            values = native_predict(
                booster, xt, target, job["config"], num_iteration=prefix
            )
            require(
                np.allclose(
                    values, prediction.p_raw.to_numpy(float), atol=1e-12, rtol=0
                ),
                "CACHED_NATIVE_REPLAY_FAILED",
            )
    return manifest


def fit_one(reg, job, output):
    validate_job(job)
    relative = Path(output).absolute().relative_to(Path(reg["artifact_root"]))
    require(
        len(relative.parts) == 3
        and relative.parts[0] == "attempts"
        and re.fullmatch(r"[0-9]{6}", relative.parts[1])
        and relative.parts[2] == "fit",
        "ALLOCATED_FIT_OUTPUT_REQUIRED",
    )
    attempt = Path(output).parent
    allocated = sealed(read(regular(attempt / "start.json")), "start_sha")
    worker = read(regular(attempt / "worker.json"))
    require(
        allocated["job"] == job
        and allocated["registration_sha"] == reg["registration_sha"]
        and worker["pid"] == os.getpid()
        and worker["registration_sha"] == reg["registration_sha"]
        and not (attempt / "end.json").exists(),
        "UNALLOCATED_FIT_REFUSED",
    )
    store = ArtifactStore(output)
    require(not any(store.root.iterdir()), "INCOMPLETE_FIT_OUTPUT")
    started = time.monotonic()
    rounds, choice, recipe = fit_context(reg, job)
    train, target, numeric, categorical, _start_year = fit_inputs(reg, job)
    weights, weight_audit = training_weights(train, job)
    maps, observed = category_maps(train, categorical)
    data, _n, _c = input_schema(reg, job["config"])
    names = prediction_names(job, rounds)
    manifest = {
        "schema_version": "jrdb-clr-update195-model-v1",
        "job": job,
        "config": job["config"],
        "fold": job["fold"],
        "seed": job["seed"],
        "fit_role": "outer",
        "target_start": job_window(job)["target_start"],
        "target_end": job_window(job)["target_end"],
        "fit_identity": _fit_identity(reg, job),
        "registration_sha": reg["registration_sha"],
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "production_activation_allowed": False,
        "rows_file_sha": data["file_sha"],
        "numeric": numeric,
        "categorical": categorical,
        "features": numeric + categorical,
        "cat_maps": maps,
        "observed_categories": observed,
        "runtime": runtime(),
        "params": {**recipe["params"], "seed": job["seed"]},
        "rounds": rounds,
        "recipe": recipe,
        "objective_profile": objective_profile(job["config"]),
        "selection_binding": choice,
        "selection_policy": reg["selection_policy"],
        "checkpoint_rounds": list(names),
        "training_group_profile": O.group_profile(train),
        "target_group_profile": O.group_profile(target),
        "train_from": job_window(job)["train_from"],
        "training_cutoff": job_window(job)["training_cutoff"],
        "training_rows": len(train),
        "target_rows": len(target),
        "train_keys_sha": ordered_keys_sha(train),
        "target_keys_sha": ordered_keys_sha(target),
        "training_weights": weight_audit,
    }
    x, xt = design_matrix(train, manifest), design_matrix(target, manifest)
    dataset = lgb.Dataset(
        x,
        label=train.won.to_numpy(float),
        **({"weight": weights} if weights is not None else {}),
        feature_name=manifest["features"],
        categorical_feature=list(range(len(numeric), len(manifest["features"]))),
        free_raw_data=True,
    )
    params = dict(manifest["params"])
    if job["config"] in FIT_ARMS:
        params["objective"] = O.conditional_objective(
            O.sizes_from_ids(train.race_id.to_numpy()), train.won.to_numpy(float)
        )
    booster = lgb.train(params, dataset, num_boost_round=rounds)
    require(booster.current_iteration() == rounds, "ACTUAL_ROUNDS_DIFFER")
    raw = booster.model_to_string(num_iteration=rounds).encode()
    store.write_bytes("model.txt", raw)
    loaded = lgb.Booster(model_str=raw.decode())
    require(loaded.current_iteration() == rounds, "SAVED_ROUNDS_DIFFER")
    maximum = 0.0
    for prefix, filename in names.items():
        values = native_predict(
            booster, xt, target, job["config"], num_iteration=prefix
        )
        again = native_predict(loaded, xt, target, job["config"], num_iteration=prefix)
        require(
            np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
            "INVALID_PREDICTION",
        )
        require(
            np.allclose(values, again, atol=1e-12, rtol=0), "NATIVE_SAVE_REPLAY_FAILED"
        )
        maximum = max(maximum, float(np.max(np.abs(values - again))))
        prediction = target[list(KEEP)].copy()
        prediction["p_raw"] = values
        prediction["seed"] = job["seed"]
        store.write_parquet(filename, prediction)
    store.write_json("feature_spec.json", {k: manifest[k] for k in SPEC_KEYS})
    manifest.update(
        model_sha=file_sha(store.path("model.txt")),
        prediction_file_shas={
            name: file_sha(store.path(name)) for name in names.values()
        },
        prediction_file_sha=file_sha(store.path("predictions.parquet")),
        feature_spec_sha=file_sha(store.path("feature_spec.json")),
        actual_iterations=booster.current_iteration(),
        elapsed_seconds=time.monotonic() - started,
        native_roundtrip_max_abs_diff=maximum,
    )
    manifest["manifest_sha"] = identity_sha(manifest)
    store.write_json("manifest.json", manifest)
    _verify_fit(reg, job, store.root, replay=False)
    return manifest


def completed_job(reg, job, *, replay=True):
    validate_job(job)
    root = Path(reg["artifact_root"])
    path = root / f"completed/{job_id(job)}.json"
    if not path.exists():
        return None
    done = read(path)
    require(
        done.get("receipt_sha")
        == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"})
        and done.get("status") == "COMPLETED"
        and done.get("job") == job
        and done.get("registration_sha") == reg["registration_sha"],
        "COMPLETED_JOB_CHANGED",
    )
    relative = Path(done.get("output", ""))
    require(
        len(relative.parts) == 3
        and relative.parts[0] == "attempts"
        and re.fullmatch(r"[0-9]{6}", relative.parts[1]) is not None
        and relative.parts[2] == "fit"
        and not relative.is_absolute(),
        "COMPLETED_JOB_PATH_INVALID",
    )
    require(
        set(done.get("files", {})) == {str(relative / name) for name in fit_files(job)},
        "COMPLETED_JOB_FILES_INVALID",
    )
    attempt = root / relative.parent
    start_path, end_path, result_path = (
        attempt / "start.json",
        attempt / "end.json",
        attempt / "result.json",
    )
    start = sealed(read(regular(start_path)), "start_sha")
    end = sealed(read(regular(end_path)), "end_sha")
    result = sealed(read(regular(result_path)), "result_sha")
    launch = read(regular(attempt / "launch.json"))
    worker = read(regular(attempt / "worker.json"))
    require(
        type(start.get("controller_pid")) is int
        and start["controller_pid"] > 0
        and type(launch.get("pid")) is int
        and launch["pid"] > 0
        and launch["pid"] == worker.get("pid")
        and worker.get("registration_sha") == reg["registration_sha"]
        and launch.get("started_at") == start.get("started_at")
        and isinstance(start.get("started_at"), str),
        "COMPLETED_PROCESS_BINDING_CHANGED",
    )
    require(
        job in _start_jobs(reg, start),
        "COMPLETED_JOB_STAGE_CHANGED",
    )
    require(
        start.get("job") == end.get("job") == result.get("job") == job
        and start.get("registration_sha")
        == end.get("registration_sha")
        == result.get("registration_sha")
        == reg["registration_sha"]
        and start.get("status") == "STARTED"
        and end.get("status") == "COMPLETED"
        and result.get("status") == "FIT_COMPLETED"
        and file_sha(start_path)
        == end.get("start_file_sha")
        == done.get("start_file_sha")
        and file_sha(end_path) == done.get("end_file_sha")
        and file_sha(result_path) == done.get("worker_result_file_sha")
        and type(end.get("elapsed_seconds")) in (float, int)
        and 0 <= end["elapsed_seconds"] <= LIMITS["max_fit_seconds"]
        and type(end.get("peak_rss_bytes")) is int
        and 0 < end["peak_rss_bytes"] <= LIMITS["max_rss_bytes"]
        and type(result.get("peak_rss_bytes")) is int
        and 0 < result["peak_rss_bytes"] <= end["peak_rss_bytes"],
        "COMPLETED_ATTEMPT_CLOSURE_CHANGED",
    )
    for name, digest in done["files"].items():
        require(file_sha(regular(root / name)) == digest, "COMPLETED_JOB_BYTES_CHANGED")
    manifest = _verify_fit(reg, job, root / relative, replay=replay)
    require(
        manifest["manifest_sha"] == result.get("manifest_sha")
        and type(manifest.get("elapsed_seconds")) in (int, float)
        and np.isfinite(manifest["elapsed_seconds"])
        and 0 <= manifest["elapsed_seconds"] <= end["elapsed_seconds"],
        "COMPLETED_RESULT_CHANGED",
    )
    return done


def budget(store, reg):
    attempts = store.path("attempts")
    folders = sorted(attempts.iterdir()) if attempts.exists() else []
    require(
        all(
            p.is_dir() and p.name == f"{i:06d}" and (p / "start.json").is_file()
            for i, p in enumerate(folders, 1)
        ),
        "UNACCOUNTED_ATTEMPT_DIRECTORY",
    )
    starts = [p / "start.json" for p in folders]
    ends = []
    seen_jobs = set()
    outer_starts = 0
    inner_starts = 0
    for path in starts:
        start = sealed(read(path), "start_sha")
        require(
            start.get("registration_sha") == reg["registration_sha"]
            and start.get("status") == "STARTED",
            "ATTEMPT_ACCOUNTING_CHANGED",
        )
        validate_job(start.get("job"))
        key = job_id(start["job"])
        require(key not in seen_jobs, "DUPLICATE_JOB_START")
        seen_jobs.add(key)
        outer_starts += 1
        end = path.parent / "end.json"
        require(end.exists(), "UNACCOUNTED_PREVIOUS_ATTEMPT")
        value = sealed(read(end), "end_sha")
        require(
            value.get("registration_sha") == reg["registration_sha"]
            and value.get("job") == start["job"]
            and value.get("start_file_sha") == file_sha(path)
            and value.get("status") in {"COMPLETED", "FAILED"}
            and type(value.get("elapsed_seconds")) in (int, float)
            and np.isfinite(value["elapsed_seconds"])
            and value["elapsed_seconds"] >= 0,
            "ATTEMPT_ACCOUNTING_CHANGED",
        )
        if value["status"] == "COMPLETED":
            require(
                value["elapsed_seconds"] <= LIMITS["max_fit_seconds"]
                and type(value.get("peak_rss_bytes")) is int
                and 0 < value["peak_rss_bytes"] <= LIMITS["max_rss_bytes"],
                "COMPLETED_RESOURCE_LIMIT_CHANGED",
            )
            require(
                store.path(f"completed/{job_id(start['job'])}.json").is_file(),
                "UNACCOUNTED_COMPLETED_ATTEMPT",
            )
        ends.append(value)
    return {
        "actual_starts": len(starts),
        "actual_outer_starts": outer_starts,
        "actual_inner_starts": inner_starts,
        "historical_starts": sum(read(p)["job"]["fold"] != "latest" for p in starts),
        "latest_starts": sum(read(p)["job"]["fold"] == "latest" for p in starts),
        "charged_starts": len(starts) + SMOKE_RESERVED_STARTS,
        "charged_worker_seconds": sum(v["elapsed_seconds"] for v in ends)
        + SMOKE_RESERVED_SECONDS,
        "failed_starts": sum(v.get("status") != "COMPLETED" for v in ends),
    }


def execute_attempt(registration_path, attempt):
    """Child entry: an allocated attempt is mandatory, direct unbudgeted fits are refused."""
    reg = validate_registration(registration_path)
    require(
        re.fullmatch(r"attempts/[0-9]{6}", attempt) is not None, "ATTEMPT_PATH_INVALID"
    )
    store = ArtifactStore(reg["artifact_root"])
    start = sealed(read(store.path(attempt + "/start.json")), "start_sha")
    require(
        start.get("status") == "STARTED"
        and start.get("registration_sha") == reg["registration_sha"]
        and not store.path(attempt + "/end.json").exists(),
        "UNALLOCATED_ATTEMPT",
    )
    require(
        start.get("job") in _start_jobs(reg, start),
        "JOB_NOT_REGISTERED",
    )
    store.write_json(
        attempt + "/worker.json",
        {"pid": os.getpid(), "registration_sha": reg["registration_sha"]},
    )
    try:
        manifest = fit_one(reg, start["job"], store.path(attempt + "/fit"))
        validate_registration(registration_path)
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = int(usage if sys.platform == "darwin" else usage * 1024)
        write_sealed(
            store,
            attempt + "/result.json",
            {
                "status": "FIT_COMPLETED",
                "registration_sha": reg["registration_sha"],
                "job": start["job"],
                "manifest_sha": manifest["manifest_sha"],
                "peak_rss_bytes": peak,
            },
            "result_sha",
        )
    except Exception as error:
        store.write_json(
            attempt + "/failure.json",
            {"status": "FAILED", "error_type": type(error).__name__},
        )
        raise ProbeRefused("WORKER_FIT_FAILED") from None


def _launch(registration_path, reg, stage, job, selection_path=None):
    require(selection_path is None, "MODEL_SELECTION_NOT_ALLOWED")
    validate_job(job)
    require(stage in STAGES and job in stage_jobs(reg, stage), "JOB_NOT_REGISTERED")
    binding = selection_binding(reg, job)
    store = ArtifactStore(reg["artifact_root"])
    accounting = budget(store, reg)
    require(accounting["failed_starts"] == 0, "FAILED_ATTEMPT_REQUIRES_REVIEW")
    require(
        accounting["charged_starts"] < LIMITS["max_starts"], "START_BUDGET_EXHAUSTED"
    )
    require(
        accounting["charged_worker_seconds"] + LIMITS["max_fit_seconds"]
        <= LIMITS["worker_seconds"],
        "TIME_BUDGET_EXHAUSTED",
    )
    ordinal = accounting["actual_starts"] + 1
    attempt = f"attempts/{ordinal:06d}"
    stamp = dt.datetime.now(dt.UTC).isoformat()
    started = time.monotonic()
    record = {
        "status": "STARTED",
        "registration_sha": reg["registration_sha"],
        "job": job,
        "stage": stage,
        "controller_pid": os.getpid(),
        "started_at": stamp,
        "selection_binding": binding,
    }
    write_sealed(store, attempt + "/start.json", record, "start_sha")
    process = None
    maximum_rss = 0
    try:
        env = dict(os.environ)
        env.update(
            {
                k: "1"
                for k in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            }
        )
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                MODULE,
                "fit",
                "--registration",
                str(Path(registration_path).absolute()),
                "--attempt",
                attempt,
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        store.write_json(
            attempt + "/launch.json", {"pid": process.pid, "started_at": stamp}
        )
        while process.poll() is None:
            require(
                time.monotonic() - started <= LIMITS["max_fit_seconds"], "FIT_TIMEOUT"
            )
            sample = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(process.pid)],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            require(sample.returncode in (0, 1), "RSS_MONITOR_FAILED")
            rss = sum(int(v) * 1024 for v in sample.stdout.split())
            maximum_rss = max(maximum_rss, rss)
            require(rss <= LIMITS["max_rss_bytes"], "FIT_RSS_EXCEEDED")
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        require(process.returncode == 0, "WORKER_EXIT_FAILED")
        result = sealed(read(store.path(attempt + "/result.json")), "result_sha")
        require(
            result.get("status") == "FIT_COMPLETED"
            and result.get("job") == job
            and result.get("registration_sha") == reg["registration_sha"]
            and type(result.get("peak_rss_bytes")) is int
            and result["peak_rss_bytes"] > 0,
            "WORKER_RESULT_INVALID",
        )
        maximum_rss = max(maximum_rss, result["peak_rss_bytes"])
        require(maximum_rss <= LIMITS["max_rss_bytes"], "FIT_RSS_EXCEEDED")
        output = store.path(attempt + "/fit")
        manifest = _verify_fit(reg, job, output, replay=False)
        require(
            manifest["manifest_sha"] == result["manifest_sha"],
            "WORKER_MANIFEST_CHANGED",
        )
        elapsed = time.monotonic() - started
        require(elapsed <= LIMITS["max_fit_seconds"], "FIT_TIMEOUT")
        done = {
            "status": "COMPLETED",
            "registration_sha": reg["registration_sha"],
            "job": job,
            "output": attempt + "/fit",
            "files": {
                str((output / name).relative_to(store.root)): file_sha(output / name)
                for name in sorted(fit_files(job))
            },
        }
        write_sealed(
            store,
            attempt + "/end.json",
            {
                "status": "COMPLETED",
                "registration_sha": reg["registration_sha"],
                "job": job,
                "elapsed_seconds": elapsed,
                "peak_rss_bytes": maximum_rss,
                "start_file_sha": file_sha(store.path(attempt + "/start.json")),
            },
            "end_sha",
        )
        done.update(
            start_file_sha=file_sha(store.path(attempt + "/start.json")),
            end_file_sha=file_sha(store.path(attempt + "/end.json")),
            worker_result_file_sha=file_sha(store.path(attempt + "/result.json")),
        )
        done["receipt_sha"] = identity_sha(done)
        store.write_json(f"completed/{job_id(job)}.json", done)
        return done
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        end = store.path(attempt + "/end.json")
        if not end.exists():
            write_sealed(
                store,
                end,
                {
                    "status": "FAILED",
                    "registration_sha": reg["registration_sha"],
                    "job": job,
                    "elapsed_seconds": time.monotonic() - started,
                    "peak_rss_bytes": maximum_rss,
                    "error_type": type(error).__name__,
                    "start_file_sha": file_sha(store.path(attempt + "/start.json")),
                },
                "end_sha",
            )
        raise


def _stage_dependency(reg, stage, selection_path=None):
    require(selection_path is None, "EXPLICIT_SELECTION_OVERRIDE_NOT_ALLOWED")
    require(stage in STAGES, "STAGE_INVALID")
    if stage == "early":
        return
    load_selection(reg)
    previous = "early" if stage == "h2" else "h2"
    root = Path(reg["artifact_root"])
    proof = sealed(read(regular(root / f"stages/{previous}.json")), "stage_sha")
    require(
        proof["status"] == "STAGE_COMPLETE"
        and proof["registration_sha"] == reg["registration_sha"]
        and proof["stage"] == previous,
        "PREVIOUS_STAGE_CHANGED",
    )
    receipts = []
    for job in stage_jobs(reg, previous):
        done = completed_job(reg, job, replay=False)
        require(done is not None, "PREVIOUS_STAGE_NOT_COMPLETE")
        receipts.append(done["receipt_sha"])
    require(
        proof["receipts"] == receipts and proof["jobs"] == len(receipts),
        "PREVIOUS_STAGE_RECEIPTS_CHANGED",
    )
    from . import evaluate

    evaluate.read_report(reg, previous)


def run_stage(registration_path, stage, *, selection_path=None):
    reg = validate_registration(registration_path)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ProbeRefused("CONTROLLER_ALREADY_ACTIVE") from None
        _stage_dependency(reg, stage, selection_path)
        selection = load_selection(reg) if stage != "early" else None
        binding = (
            {}
            if selection is None
            else {
                "path": str(store.path("selection.json")),
                "file_sha": file_sha(store.path("selection.json")),
                "selection_sha": selection["selection_sha"],
                "selected_config": selection["selected_config"],
            }
        )
        results = []
        reused = 0
        for job in stage_jobs(reg, stage, selection):
            done = completed_job(reg, job, replay=True)
            was_reused = done is not None
            if done is None:
                done = _launch(registration_path, reg, stage, job)
            else:
                reused += 1
            results.append(done)
            print(
                json.dumps(
                    {"status": "JOB_COMPLETED", "job": job, "reused": was_reused}
                ),
                flush=True,
            )
        report = {
            "status": "STAGE_COMPLETE",
            "stage": stage,
            "registration_sha": reg["registration_sha"],
            "jobs": len(results),
            "receipts": [r["receipt_sha"] for r in results],
            "selection_binding": binding,
        }
        report["stage_sha"] = identity_sha(report)
        path = store.path(f"stages/{stage}.json")
        if path.exists():
            require(read(path) == report, "STAGE_CLOSURE_CHANGED")
        else:
            store.write_json(f"stages/{stage}.json", report)
        return {**report, "reused": reused, "budget": budget(store, reg)}


def execute_job(registration_path, job, stage=None):
    reg = validate_registration(registration_path)
    validate_job(job)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ProbeRefused("CONTROLLER_ALREADY_ACTIVE") from None
        stage = stage or next(s for s, v in STAGES.items() if job["fold"] in v["folds"])
        _stage_dependency(reg, stage)
        require(job in stage_jobs(reg, stage), "JOB_NOT_REGISTERED")
        done = completed_job(reg, job, replay=True)
        return (
            done
            if done is not None
            else _launch(
                registration_path,
                reg,
                stage
                or next(s for s, v in STAGES.items() if job["fold"] in v["folds"]),
                job,
            )
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "fit"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--stage", choices=tuple(STAGES))
    parser.add_argument("--attempt")
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "fit":
            require(args.attempt is not None, "ALLOCATED_ATTEMPT_REQUIRED")
            execute_attempt(args.registration, args.attempt)
            result = {"status": "WORKER_COMPLETE"}
        else:
            result = run_stage(
                args.registration, args.stage, selection_path=args.selection
            )
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as error:
        # Never expose provider data, paths or arbitrary exception text in logs.
        print(
            json.dumps({"status": "FAILED", "error_type": type(error).__name__}),
            flush=True,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
