"""Isolated, budgeted 193 temporal-window research fits; no database, HTTP or production mutation.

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

from scripts.jrdb_clr_probe192.features import R_NUM, W_NUM, OPP_NUM
from scripts.jrdb_race_probe190 import objective as O
from scripts.jrdb_feature_probe181.evaluate import FIELDS, fields, ensemble

MODULE = "scripts.jrdb_refresh193.runner"
SAFE_ARTIFACT_ROOT = Path(__file__).resolve().parents[2] / "artifacts/jrdb-refresh193"
ROUNDS = 300
BASELINE_NUM, BASELINE_CAT = N100 + T_NUM, C100 + T_CAT
P_NUM = tuple(P_FEATURES)

FIT_ARMS = ("C112", "CLR", "RND", "W", "OPP")
ARMS = FIT_ARMS
COND_ARMS = ("CLR", "RND", "W", "OPP")
INNER_ROUNDS = 600
ROUND_CHOICES = (150, 300, 600)
COHORTS = {
    "broad": {
        "train_end": "2026-06-30",
        "target_start": "2026-07-11",
        "target_end": "2026-11-01",
        "seeds": 3,
        "inner_train_end": "2026-03-31",
        "inner_target_start": "2026-04-11",
        "inner_target_end": "2026-06-30",
    },
    "latest": {
        "train_end": "2026-11-01",
        "target_start": "2026-11-14",
        "target_end": "2026-11-15",
        "seeds": 15,
        "inner_train_end": "2026-08-31",
        "inner_target_start": "2026-09-12",
        "inner_target_end": "2026-10-25",
    },
}
ROUND_POLICY = {
    "version": "jrdb-refresh193-inner-round-v1",
    "choices": [150, 300, 600],
    "tie_order": [300, 150, 600],
    "tie_tol": 1e-12,
    "inner_seeds": [1, 2, 3],
    "fit_once_rounds": 600,
    "inner_windows": {
        k: {n: v for n, v in c.items() if n.startswith("inner_")}
        for k, c in COHORTS.items()
    },
    "score": "winnerNLL_updated112_half_prefixCLR_half",
    "formula": "0.5*mean3(inner_updated112_raw)+0.5*mean3(per-seed-prefix-raw-score-race-softmax)",
    "metric": "mean_race -log(clip(blend_winner/sum_race_blend,1e-15,1-1e-15))",
    "stored_probabilities_renormalized": False,
    "outer_results_used_for_choice": False,
    "outer_refit": "full preregistered outer training window, serialize only selected iterations",
}
RECIPES = {
    arm: {
        "numeric": []
        if arm == "C112"
        else list(
            P_NUM
            + tuple(R_NUM)
            + (tuple(W_NUM) if arm == "W" else tuple(OPP_NUM) if arm == "OPP" else ())
        ),
        "categorical": [],
        "params": dict(FIXED_PARAMS)
        if arm == "C112"
        else {
            **FIXED_PARAMS,
            "objective": "cond_logit190",
            "metric": "None",
            "boost_from_average": False,
        },
        "rounds": "INNER_SELECTED_150_300_600" if arm == "RND" else ROUNDS,
    }
    for arm in ARMS
}

WEIGHT_DEFINITION = {arm: "uniform" for arm in ARMS}
LIMITS = {
    "max_workers": 1,
    "max_starts": 108,
    "worker_seconds": 18000,
    "max_fit_seconds": 600,
    "max_rss_bytes": 16 * 1024**3,
}
SMOKE_RESERVED_STARTS = 6
SMOKE_RESERVED_SECONDS = 120
STAGES = COHORTS
FIT_FILES = {"model.txt", "manifest.json", "predictions.parquet", "feature_spec.json"}
INNER_FIT_FILES = FIT_FILES | {"predictions150.parquet", "predictions300.parquet"}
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
    from . import evaluate

    reg = read(regular(path))
    require(
        reg.get("registration_sha")
        == identity_sha({k: v for k, v in reg.items() if k != "registration_sha"}),
        "REGISTRATION_CHANGED",
    )
    require(
        reg.get("experiment_contract_version") == "jrdb-refresh193-v1"
        and reg.get("source_contract_version") == VERSION
        and reg.get("source_contract_sha") == CONTRACT_SHA
        and reg.get("runtime") == runtime()
        and identity_sha(reg.get("params")) == identity_sha(FIXED_PARAMS)
        and type(reg.get("rounds")) is int
        and reg.get("rounds") == ROUNDS
        and identity_sha(reg.get("conditional_objective_profile"))
        == identity_sha(O.PROFILE)
        and identity_sha(reg.get("round_policy")) == identity_sha(ROUND_POLICY)
        and reg.get("limits") == LIMITS
        and all(
            type(reg["limits"][key]) is type(value) for key, value in LIMITS.items()
        )
        and reg.get("cohorts") == COHORTS
        and reg.get("weight_definition") == WEIGHT_DEFINITION
        and identity_sha(reg.get("recipes")) == identity_sha(RECIPES)
        and reg.get("evaluation_gate") == evaluate.GATE
        and reg.get("blend_definitions") == evaluate.BLENDS
        and reg.get("control_definition") == evaluate.CONTROL_DEFINITION
        and type(reg.get("smoke_reserved_starts")) is int
        and reg["smoke_reserved_starts"] == SMOKE_RESERVED_STARTS
        and type(reg.get("smoke_reserved_seconds")) is int
        and reg["smoke_reserved_seconds"] == SMOKE_RESERVED_SECONDS,
        "REGISTERED_DESIGN_CHANGED",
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
    for descriptor in reg["source_proofs"]:
        require(
            isinstance(descriptor, dict)
            and file_sha(regular(descriptor.get("path", "")))
            == descriptor.get("file_sha"),
            "FEATURE_LINEAGE_SIDECAR_CHANGED",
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
    for field, arm in (("baseline", "C112"), ("blend_parent", "CLR")):
        meta = reg.get(field, {})
        require(
            isinstance(meta, dict)
            and file_sha(regular(meta.get("registration_path", "")))
            == meta.get("registration_file_sha"),
            "SAVED_PARENT_REGISTRATION_CHANGED",
        )
        old = sealed(read(meta["registration_path"]), "registration_sha")
        require(
            old["registration_sha"] == meta.get("registration_sha"),
            "SAVED_PARENT_REGISTRATION_CHANGED",
        )
        expected = {
            f"{arm}/year={year}/seed={seed}"
            for year in (2026,)
            for seed in range(1, 16)
        }
        require(
            set(meta.get("receipts", {})) == expected
            and all(
                SHA.fullmatch(str(h)) is not None for h in meta["receipts"].values()
            ),
            "SAVED_PARENT_RECEIPT_SCOPE_CHANGED",
        )
    datasets = reg.get("dataset", {})
    require(set(datasets) == set(ARMS), "DATASET_ARMS_INVALID")
    require(
        all(isinstance(v, dict) for v in datasets.values()), "DATASET_SCHEMA_REQUIRED"
    )
    source_files = {
        (data.get("path"), data.get("file_sha")) for data in datasets.values()
    }
    require(len(source_files) == 1, "COMMON_DATASET_REQUIRED")
    baseline = set(BASELINE_NUM + BASELINE_CAT)
    for arm, data in datasets.items():
        require(
            isinstance(data, dict)
            and set(data) >= {"path", "file_sha", "numeric", "categorical"}
            and isinstance(data["numeric"], list)
            and isinstance(data["categorical"], list),
            "DATASET_SCHEMA_REQUIRED",
        )
        extra = data["numeric"] + data["categorical"]
        require(
            data["numeric"] == RECIPES[arm]["numeric"]
            and data["categorical"] == RECIPES[arm]["categorical"]
            and len(BASELINE_NUM + BASELINE_CAT) == 112
            and all(isinstance(c, str) and c for c in extra)
            and len(extra) == len(set(extra))
            and not baseline.intersection(extra),
            "EXTRA_FEATURE_SCHEMA_INVALID",
        )
    for path, digest in source_files:
        require(file_sha(regular(path)) == digest, "DATASET_CHANGED")
    pins = reg.get("code_hashes", {})
    require(
        isinstance(pins, dict) and str(Path(__file__).resolve()) in pins,
        "RUNNER_SOURCE_PIN_REQUIRED",
    )
    for source, digest in pins.items():
        require(
            SHA.fullmatch(str(digest)) is not None
            and file_sha(regular(source)) == digest,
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


def cohort_jobs(reg, cohort, arms=None):
    require(cohort in COHORTS, "COHORT_INVALID")
    require(arms is None or tuple(arms) == ARMS, "ALL_FIXED_ARMS_REQUIRED")
    return [
        {"arm": arm, "cohort": cohort, "seed": seed}
        for arm in ARMS
        for seed in range(1, COHORTS[cohort]["seeds"] + 1)
    ]


def stage_jobs(reg, stage, arms=None):
    return cohort_jobs(reg, stage, arms)


def inner_jobs(cohort):
    require(cohort in COHORTS, "INNER_COHORT_INVALID")
    return [
        {"arm": arm, "cohort": cohort, "seed": seed, "role": "inner"}
        for arm in ("C112", "RND")
        for seed in (1, 2, 3)
    ]


def is_inner(job):
    return job.get("role") == "inner"


def fit_files(job):
    return INNER_FIT_FILES if is_inner(job) and job["arm"] == "RND" else FIT_FILES


def validate_job(job):
    require(isinstance(job, dict), "JOB_NOT_REGISTERED")
    inner = is_inner(job)
    require(
        set(job)
        == ({"arm", "cohort", "seed", "role"} if inner else {"arm", "cohort", "seed"})
        and job["arm"] in ARMS
        and job["cohort"] in COHORTS
        and type(job["seed"]) is int
        and 1 <= job["seed"] <= (3 if inner else COHORTS[job["cohort"]]["seeds"])
        and (not inner or job["arm"] in ("C112", "RND")),
        "JOB_NOT_REGISTERED",
    )


def job_id(job):
    validate_job(job)
    return (
        "inner/" if is_inner(job) else ""
    ) + f"{job['arm']}/cohort={job['cohort']}/seed={job['seed']}"


def _start_jobs(reg, start):
    job = start.get("job", {})
    validate_job(job)
    if is_inner(job):
        require(
            start.get("stage") == "inner" and start.get("round_choice") == {},
            "INNER_STAGE_CHANGED",
        )
        return inner_jobs(job["cohort"])
    require(start.get("stage") in STAGES, "STAGE_INVALID")
    expected = round_binding(reg, job)
    require(start.get("round_choice") == expected, "START_ROUND_CHOICE_CHANGED")
    return stage_jobs(reg, start["stage"])


def input_schema(reg, arm):
    require(arm in ARMS, "ARM_NOT_REGISTERED")
    data = reg["dataset"][arm]
    numeric, categorical = (
        list(BASELINE_NUM) + data["numeric"],
        list(BASELINE_CAT) + data["categorical"],
    )
    require(
        len(BASELINE_NUM + BASELINE_CAT) == 112
        and data["numeric"] == RECIPES[arm]["numeric"]
        and data["categorical"] == RECIPES[arm]["categorical"]
        and len(numeric + categorical)
        == 112 + len(RECIPES[arm]["numeric"]) + len(RECIPES[arm]["categorical"])
        and len(set(numeric + categorical)) == len(numeric + categorical),
        "FEATURE_COUNT_OR_SCHEMA_CHANGED",
    )
    return data, numeric, categorical


def ordered_keys_sha(frame):
    keys = frame[["race_id", "horse_id", "horse_number", "race_date"]]
    raw = pd.util.hash_pandas_object(keys, index=False).to_numpy("uint64").tobytes()
    return hashlib.sha256(raw).hexdigest()


SPEC_KEYS = (
    "features",
    "numeric",
    "categorical",
    "cat_maps",
    "observed_categories",
    "job",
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
    "round_choice",
    "checkpoint_rounds",
    "round_policy",
)


def job_window(job):
    validate_job(job)
    c = COHORTS[job["cohort"]]
    prefix = "inner_" if is_inner(job) else ""
    return {
        "train_from": "2007-01-01",
        "training_cutoff": c[prefix + "train_end"],
        "target_start": c[prefix + "target_start"],
        "target_end": c[prefix + "target_end"],
    }


def load_rows(reg, arm="CLR"):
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
    _, numeric, categorical = input_schema(reg, job["arm"])
    frame = load_rows(reg, job["arm"])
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
    return train, target, numeric, categorical, 2007


def training_weights(train, job):
    validate_job(job)
    cutoff = dt.date.fromisoformat(job_window(job)["training_cutoff"])
    dates = pd.to_datetime(train.race_date)
    require(
        len(train) > 0
        and dates.notna().all()
        and dates.le(pd.Timestamp(cutoff)).all()
        and dates.ge("2007-01-01").all(),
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


def recipe_for(arm, rounds=None):
    require(arm in ARMS, "ARM_NOT_REGISTERED")
    value = RECIPES[arm]
    if rounds is not None:
        require(
            type(rounds) is int
            and (rounds in ROUND_CHOICES if arm == "RND" else rounds == ROUNDS),
            "ROUND_PROFILE_INVALID",
        )
    return {
        "numeric": list(value["numeric"]),
        "categorical": list(value["categorical"]),
        "params": dict(value["params"]),
        "rounds": value["rounds"] if rounds is None else rounds,
    }


def objective_profile(arm):
    require(arm in ARMS, "ARM_NOT_REGISTERED")
    return (
        O.PROFILE
        if arm in COND_ARMS
        else {
            "version": "jrdb-binary193-v1",
            "objective": "binary_logloss",
            "prediction": "native binary sigmoid",
            "post_blend_normalization": False,
            "calibration_fit": False,
        }
    )


def native_predict(booster, matrix, target, arm, num_iteration=None):
    require(arm in ARMS, "ARM_NOT_REGISTERED")
    kwargs = {"num_threads": 1}
    if num_iteration is not None:
        kwargs["num_iteration"] = num_iteration
    if arm in COND_ARMS:
        values = O.probabilities(
            booster.predict(matrix, raw_score=True, **kwargs),
            O.sizes_from_ids(target.race_id.to_numpy()),
        )
    else:
        values = np.asarray(booster.predict(matrix, **kwargs), dtype=float)
    require(
        np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
        "INVALID_PREDICTION",
    )
    return values


def round_binding(reg, job):
    if is_inner(job) or job["arm"] != "RND":
        return {}
    choice = load_round_choice(reg, job["cohort"])
    path = Path(reg["artifact_root"]) / f"round-choices/cohort={job['cohort']}.json"
    return {
        "path": str(path),
        "file_sha": file_sha(path),
        "selection_sha": choice["selection_sha"],
        "selected_round": choice["selected_round"],
    }


def fit_context(reg, job):
    choice = round_binding(reg, job)
    rounds = (
        INNER_ROUNDS
        if is_inner(job) and job["arm"] == "RND"
        else choice["selected_round"]
        if job["arm"] == "RND"
        else ROUNDS
    )
    return rounds, choice, recipe_for(job["arm"], rounds)


def _fit_identity(reg, job):
    validate_job(job)
    data, numeric, categorical = input_schema(reg, job["arm"])
    rounds, choice, recipe = fit_context(reg, job)
    return identity_sha(
        {
            "registration_sha": reg["registration_sha"],
            "job": job,
            "rows_file_sha": data["file_sha"],
            "numeric": numeric,
            "categorical": categorical,
            "train_start_year": 2007,
            **job_window(job),
            "weight_definition": "uniform",
            "recipe": recipe,
            "objective_profile": objective_profile(job["arm"]),
            "round_choice": choice,
            "round_policy": ROUND_POLICY,
            "requested_rounds": rounds,
        }
    )


def prediction_names(job, rounds):
    return (
        {
            150: "predictions150.parquet",
            300: "predictions300.parquet",
            600: "predictions.parquet",
        }
        if is_inner(job) and job["arm"] == "RND"
        else {rounds: "predictions.parquet"}
    )


def _verify_fit(reg, job, output, *, replay):
    output = Path(output)
    rounds, choice, recipe = fit_context(reg, job)
    require({p.name for p in output.iterdir()} == fit_files(job), "FIT_FILES_CHANGED")
    manifest = sealed(read(regular(output / "manifest.json")), "manifest_sha")
    data, numeric, categorical = input_schema(reg, job["arm"])
    require(
        manifest["schema_version"] == "jrdb-refresh193-model-v1"
        and manifest["fit_identity"] == _fit_identity(reg, job)
        and manifest["job"] == job
        and manifest["registration_sha"] == reg["registration_sha"]
        and manifest["source_contract_sha"] == CONTRACT_SHA
        and manifest["runtime"] == runtime()
        and manifest["params"] == {**recipe["params"], "seed": job["seed"]}
        and manifest["rounds"] == manifest["actual_iterations"] == rounds
        and manifest["recipe"] == recipe
        and manifest["objective_profile"] == objective_profile(job["arm"])
        and manifest["round_choice"] == choice
        and manifest["round_policy"] == ROUND_POLICY
        and manifest["fit_role"] == ("inner" if is_inner(job) else "outer")
        and manifest["numeric"] == numeric
        and manifest["categorical"] == categorical
        and manifest["features"] == numeric + categorical
        and manifest["rows_file_sha"] == data["file_sha"]
        and all(manifest[k] == v for k, v in job_window(job).items())
        and manifest["train_from"] == "2007-01-01",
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
                booster, xt, target, job["arm"], num_iteration=prefix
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
    train, target, numeric, categorical, start_year = fit_inputs(reg, job)
    weights, weight_audit = training_weights(train, job)
    maps, observed = category_maps(train, categorical)
    data, _n, _c = input_schema(reg, job["arm"])
    names = prediction_names(job, rounds)
    manifest = {
        "schema_version": "jrdb-refresh193-model-v1",
        "job": job,
        "arm": job["arm"],
        "cohort": job["cohort"],
        "seed": job["seed"],
        "fit_role": "inner" if is_inner(job) else "outer",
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
        "objective_profile": objective_profile(job["arm"]),
        "round_choice": choice,
        "round_policy": ROUND_POLICY,
        "checkpoint_rounds": list(names),
        "training_group_profile": O.group_profile(train),
        "target_group_profile": O.group_profile(target),
        "train_from": f"{start_year}-01-01",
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
    if job["arm"] in COND_ARMS:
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
        values = native_predict(booster, xt, target, job["arm"], num_iteration=prefix)
        again = native_predict(loaded, xt, target, job["arm"], num_iteration=prefix)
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


def _inner112(reg, cohort):
    frames = []
    refs = []
    for seed in (1, 2, 3):
        job = {"arm": "C112", "cohort": cohort, "seed": seed, "role": "inner"}
        done = completed_job(reg, job, replay=False)
        require(done is not None, "INNER_UPDATED112_MISSING")
        root = Path(reg["artifact_root"])
        path = root / f"completed/{job_id(job)}.json"
        pred = root / done["output"] / "predictions.parquet"
        frames.append(pd.read_parquet(pred))
        refs.append(
            {
                "job": job,
                "receipt_path": str(path),
                "receipt_file_sha": file_sha(path),
                "receipt_sha": done["receipt_sha"],
                "prediction_path": str(pred),
                "prediction_file_sha": file_sha(pred),
            }
        )
    return ensemble(frames, [1, 2, 3]), refs


def _choice_material(reg, cohort):
    baseline, baseline_refs = _inner112(reg, cohort)
    frames = {n: [] for n in ROUND_CHOICES}
    receipts = []
    prefix_refs = {}
    for job in (j for j in inner_jobs(cohort) if j["arm"] == "RND"):
        done = completed_job(reg, job, replay=False)
        require(done is not None, "INNER_FIT_MISSING")
        root = Path(reg["artifact_root"])
        directory = root / done["output"]
        path = root / f"completed/{job_id(job)}.json"
        receipts.append(
            {
                "seed": job["seed"],
                "path": str(path),
                "file_sha": file_sha(path),
                "receipt_sha": done["receipt_sha"],
            }
        )
        prefix_refs[str(job["seed"])] = {}
        for checkpoint, filename in prediction_names(job, 600).items():
            p = directory / filename
            frames[checkpoint].append(pd.read_parquet(p))
            prefix_refs[str(job["seed"])][str(checkpoint)] = {
                "path": str(p),
                "file_sha": file_sha(p),
            }
    scores = {}
    for checkpoint in ROUND_CHOICES:
        parent = ensemble(frames[checkpoint], [1, 2, 3])
        require(
            parent[FIELDS].equals(baseline[FIELDS]),
            "INNER_BLEND_COMPLETE_FIELDS_DIFFER",
        )
        blended = baseline[FIELDS].copy()
        blended["p_raw"] = 0.5 * baseline.p_raw.to_numpy(
            float
        ) + 0.5 * parent.p_raw.to_numpy(float)
        blended = fields(blended)
        mass = blended.groupby("race_id").p_raw.transform("sum").to_numpy(float)
        p = blended.p_raw.to_numpy(float) / mass
        scores[str(checkpoint)] = float(
            -np.log(np.clip(p[blended.won.eq(1).to_numpy()], 1e-15, 1 - 1e-15)).mean()
        )
        require(np.isfinite(scores[str(checkpoint)]), "INNER_SCORE_INVALID")
    return scores, receipts, prefix_refs, baseline_refs


def choose_round(scores):
    require(
        set(scores) == set(map(str, ROUND_CHOICES))
        and all(type(v) in (float, int) and np.isfinite(v) for v in scores.values()),
        "ROUND_SCORES_INVALID",
    )
    minimum = min(scores.values())
    return next(
        k
        for k in ROUND_POLICY["tie_order"]
        if scores[str(k)] <= minimum + ROUND_POLICY["tie_tol"]
    )


def _choice_document(reg, cohort):
    require(cohort in COHORTS, "COHORT_INVALID")
    scores, receipts, prefix_refs, baseline_refs = _choice_material(reg, cohort)
    return {
        "registration_sha": reg["registration_sha"],
        "cohort": cohort,
        "window": job_window(
            {"arm": "RND", "cohort": cohort, "seed": 1, "role": "inner"}
        ),
        "seeds": [1, 2, 3],
        "choices": list(ROUND_CHOICES),
        "tie_order": ROUND_POLICY["tie_order"],
        "tie_tol": ROUND_POLICY["tie_tol"],
        "round_policy": ROUND_POLICY,
        "ensemble_scores": scores,
        "selected_round": choose_round(scores),
        "inner_receipt_shas": [r["receipt_sha"] for r in receipts],
        "inner_receipts": receipts,
        "prefix_file_shas": prefix_refs,
        "updated112": baseline_refs,
    }


def load_round_choice(reg, cohort):
    path = Path(reg["artifact_root"]) / f"round-choices/cohort={cohort}.json"
    choice = sealed(read(regular(path)), "selection_sha")
    require(
        {k: v for k, v in choice.items() if k != "selection_sha"}
        == _choice_document(reg, cohort),
        "ROUND_CHOICE_CHANGED",
    )
    return choice


def ensure_round_choice(registration_path, reg, cohort):
    path = Path(reg["artifact_root"]) / f"round-choices/cohort={cohort}.json"
    if path.exists():
        for job in inner_jobs(cohort):
            require(
                completed_job(reg, job, replay=True) is not None, "INNER_FIT_MISSING"
            )
        return load_round_choice(reg, cohort)
    for job in inner_jobs(cohort):
        if completed_job(reg, job, replay=True) is None:
            _launch(registration_path, reg, "inner", job)
    return write_sealed(
        ArtifactStore(reg["artifact_root"]),
        f"round-choices/cohort={cohort}.json",
        _choice_document(reg, cohort),
        "selection_sha",
    )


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
        if is_inner(start["job"]):
            inner_starts += 1
        else:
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
    require(
        job
        in (inner_jobs(job["cohort"]) if stage == "inner" else stage_jobs(reg, stage)),
        "JOB_NOT_REGISTERED",
    )
    binding = {} if is_inner(job) else round_binding(reg, job)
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
        "round_choice": binding,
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
    require(selection_path is None, "MODEL_SELECTION_NOT_ALLOWED")
    require(stage in COHORTS, "COHORT_INVALID")
    if stage == "broad":
        return
    root = Path(reg["artifact_root"])
    proof = sealed(read(regular(root / "cohorts/broad.json")), "cohort_sha")
    require(
        proof["status"] == "COHORT_COMPLETE"
        and proof["registration_sha"] == reg["registration_sha"]
        and proof["cohort"] == "broad",
        "PREVIOUS_COHORT_CHANGED",
    )
    receipts = []
    for job in cohort_jobs(reg, "broad"):
        done = completed_job(reg, job, replay=False)
        require(done is not None, "PREVIOUS_COHORT_NOT_COMPLETE")
        receipts.append(done["receipt_sha"])
    require(
        proof["receipts"] == receipts and proof["jobs"] == len(receipts),
        "PREVIOUS_COHORT_RECEIPTS_CHANGED",
    )
    from . import evaluate

    evaluate.read_report(reg, "broad")


def run_cohort(registration_path, cohort, *, selection_path=None):
    reg = validate_registration(registration_path)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ProbeRefused("CONTROLLER_ALREADY_ACTIVE") from None
        _stage_dependency(reg, cohort, selection_path)
        choice = ensure_round_choice(registration_path, reg, cohort)
        path = store.path(f"round-choices/cohort={cohort}.json")
        binding = {
            "path": str(path),
            "file_sha": file_sha(path),
            "selection_sha": choice["selection_sha"],
        }
        results = []
        reused = 0
        for job in cohort_jobs(reg, cohort):
            done = completed_job(reg, job, replay=True)
            was_reused = done is not None
            if done is None:
                done = _launch(registration_path, reg, cohort, job)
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
            "status": "COHORT_COMPLETE",
            "cohort": cohort,
            "registration_sha": reg["registration_sha"],
            "jobs": len(results),
            "receipts": [r["receipt_sha"] for r in results],
            "round_choice": binding,
        }
        report["cohort_sha"] = identity_sha(report)
        path = store.path(f"cohorts/{cohort}.json")
        if path.exists():
            require(read(path) == report, "COHORT_CLOSURE_CHANGED")
        else:
            store.write_json(f"cohorts/{cohort}.json", report)
        return {**report, "reused": reused, "budget": budget(store, reg)}


def run_stage(registration_path, stage, *, selection_path=None):
    return run_cohort(registration_path, stage, selection_path=selection_path)


def execute_job(registration_path, job, stage=None):
    reg = validate_registration(registration_path)
    validate_job(job)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ProbeRefused("CONTROLLER_ALREADY_ACTIVE") from None
        done = completed_job(reg, job, replay=True)
        return (
            done
            if done is not None
            else _launch(
                registration_path,
                reg,
                stage or ("inner" if is_inner(job) else job["cohort"]),
                job,
            )
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "fit"))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--cohort", "--stage", dest="stage", choices=tuple(COHORTS))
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
