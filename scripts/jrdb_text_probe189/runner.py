"""Isolated, budgeted 189 research fits; no database, HTTP or production mutation.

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

from .features import META_NUM

MODULE = "scripts.jrdb_text_probe189.runner"
SAFE_ARTIFACT_ROOT = Path(__file__).resolve().parents[2] / "artifacts/jrdb-text-probe189"
ROUNDS = 300
BASELINE_NUM, BASELINE_CAT = N100 + T_NUM, C100 + T_CAT
P_NUM = tuple(P_FEATURES)

TEXT_ARMS = ("H32", "T32", "E32", "HE64")
FIT_ARMS = ("META",) + TEXT_ARMS
ARMS = FIT_ARMS
LATENT = {
    "H32": tuple(f"jrdb189_h_{i:02d}" for i in range(32)),
    "T32": tuple(f"jrdb189_t_{i:02d}" for i in range(32)),
    "E32": tuple(f"jrdb189_e_{i:02d}" for i in range(32)),
}
LATENT["META"] = ()
LATENT["HE64"] = LATENT["H32"] + LATENT["E32"]
RECIPES = {
    arm: {
        "numeric": list(P_NUM + tuple(META_NUM) + LATENT[arm]),
        "categorical": [],
        "params": {**FIXED_PARAMS, "feature_fraction": 1.0},
        "rounds": ROUNDS,
    }
    for arm in ARMS
}
WEIGHT_DEFINITION = {arm: "uniform" for arm in ARMS}
LIMITS = {
    "max_workers": 1,
    "max_starts": 93,
    "worker_seconds": 36000,
    "max_fit_seconds": 600,
    "max_rss_bytes": 16 * 1024**3,
}
SMOKE_RESERVED_STARTS = 6
SMOKE_RESERVED_SECONDS = 120
STAGES = {
    "screen": {"years": [2021, 2022, 2023], "seeds": 3},
    "confirm": {"years": [2024, 2025], "seeds": 3},
    "final": {"years": [2026], "seeds": 15},
}
FIT_FILES = {"model.txt", "manifest.json", "predictions.parquet", "feature_spec.json"}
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
        reg.get("experiment_contract_version") == "jrdb-text-probe189-v1"
        and reg.get("source_contract_version") == VERSION
        and reg.get("source_contract_sha") == CONTRACT_SHA
        and reg.get("runtime") == runtime()
        and reg.get("params") == FIXED_PARAMS
        and reg.get("rounds") == ROUNDS
        and reg.get("limits") == LIMITS
        and all(type(reg["limits"][key]) is type(value) for key, value in LIMITS.items())
        and reg.get("stages") == STAGES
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
        file_sha(regular(reg["dataset_manifest_path"])) == reg["dataset_manifest_file_sha"],
        "DATASET_MANIFEST_CHANGED",
    )
    transformations = reg.get("transforms", {})
    require(
        set(transformations) == {str(y) for y in range(2021, 2027)}, "YEAR_TRANSFORM_SET_INVALID"
    )
    for year, ref in transformations.items():
        require(
            set(ref) == {"manifest_path", "file_sha"}
            and file_sha(regular(ref["manifest_path"])) == ref["file_sha"],
            "YEAR_TRANSFORM_MANIFEST_CHANGED",
        )
        info = read(ref["manifest_path"])
        require(
            info.get("year") == int(year)
            and info.get("dataset_manifest_file_sha") == reg["dataset_manifest_file_sha"],
            "YEAR_TRANSFORM_BINDING_CHANGED",
        )
    artifacts = reg.get("transform_artifact_files", {})
    require(isinstance(artifacts, dict) and artifacts, "TRANSFORM_ARTIFACT_PINS_REQUIRED")
    for name, sha in artifacts.items():
        require(
            SHA.fullmatch(str(sha)) is not None and file_sha(regular(name)) == sha,
            "REGISTERED_TRANSFORM_ARTIFACT_CHANGED",
        )
    datasets = reg.get("dataset", {})
    require(set(datasets) == set(ARMS), "DATASET_ARMS_INVALID")
    require(all(isinstance(v, dict) for v in datasets.values()), "DATASET_SCHEMA_REQUIRED")
    source_files = {(data.get("path"), data.get("file_sha")) for data in datasets.values()}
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
            SHA.fullmatch(str(digest)) is not None and file_sha(regular(source)) == digest,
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


def stage_jobs(reg, stage, arms=None):
    require(stage in STAGES, "STAGE_INVALID")
    if stage == "screen":
        require(arms is None or tuple(arms) == FIT_ARMS, "SCREEN_ARMS_CHANGED")
        arms = FIT_ARMS
    else:
        require(
            isinstance(arms, (list, tuple))
            and len(arms) == 2
            and arms[0] == "META"
            and arms[1] in TEXT_ARMS,
            "SELECTED_ARM_REQUIRED",
        )
    return [
        {"arm": arm, "year": year, "seed": seed}
        for arm in arms
        for year in STAGES[stage]["years"]
        for seed in range(1, STAGES[stage]["seeds"] + 1)
    ]


def selection_context(reg, stage, selection_path=None):
    """Bind confirmation/final allocation to the immutable development decision."""
    require(stage in STAGES, "STAGE_INVALID")
    if stage == "screen":
        require(selection_path is None, "SCREEN_SELECTION_NOT_ALLOWED")
        return FIT_ARMS, {}
    root = Path(reg["artifact_root"])
    require(
        selection_path is not None and Path(selection_path).absolute() == root / "selection.json",
        "SCREEN_SELECTION_REQUIRED",
    )
    path = regular(selection_path)
    selection = sealed(read(path), "selection_sha")
    require(
        selection.get("status") == "SELECTED"
        and selection.get("registration_sha") == reg["registration_sha"]
        and selection.get("selected_arm") in TEXT_ARMS,
        "SCREEN_SELECTION_INVALID",
    )
    report_path = regular(root / "evaluation/screen/report.json")
    report = sealed(read(report_path), "report_sha")
    require(
        report.get("registration_sha") == reg["registration_sha"]
        and report.get("stage") == "screen"
        and selection.get("screen_report_file_sha") == file_sha(report_path)
        and selection.get("screen_report_sha") == report["report_sha"],
        "SCREEN_SELECTION_REPORT_CHANGED",
    )
    from . import evaluate

    require(
        selection["selected_arm"] == evaluate.choose_screen(report), "SCREEN_SELECTION_RULE_CHANGED"
    )
    return ("META", selection["selected_arm"]), {
        "selection_path": str(path),
        "selection_file_sha": file_sha(path),
    }


def _start_jobs(reg, start):
    stage = start.get("stage")
    arms, expected = selection_context(reg, stage, start.get("selection_path"))
    require(
        all(start.get(k) == value for k, value in expected.items())
        and (stage != "screen" or "selection_file_sha" not in start),
        "START_SELECTION_CHANGED",
    )
    return stage_jobs(reg, stage, arms)


def job_id(job):
    return f"{job['arm']}/year={job['year']}/seed={job['seed']}"


def validate_job(job):
    require(
        isinstance(job, dict)
        and set(job) == {"arm", "year", "seed"}
        and job["arm"] in ARMS
        and type(job["year"]) is int
        and 2021 <= job["year"] <= 2026
        and (job["arm"] in FIT_ARMS or job["year"] >= 2024)
        and type(job["seed"]) is int
        and 1 <= job["seed"] <= (15 if job["year"] == 2026 else 3),
        "JOB_NOT_REGISTERED",
    )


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


def year_frame(reg, year):
    """Load immutable year-specific text transforms onto the unchanged row population."""
    require(type(year) is int and year in range(2021, 2027), "TEXT_YEAR_INVALID")
    data = reg["dataset"]["META"]
    frame = pd.read_parquet(data["path"])
    info = reg["transforms"][str(year)]
    require(
        file_sha(regular(info["manifest_path"])) == info["file_sha"], "TEXT_YEAR_MANIFEST_CHANGED"
    )
    from . import transforms

    arrays = transforms.load_year(
        info["manifest_path"],
        expected_file_sha=info["file_sha"],
        dataset_manifest_path=reg["dataset_manifest_path"],
    )
    for arm in ("H32", "T32", "E32"):
        array = arrays[arm]
        require(array.shape == (len(frame), 32), "TEXT_YEAR_SHAPE_INVALID")
        for i, column in enumerate(LATENT[arm]):
            frame[column] = array[:, i]
    return frame


def fit_inputs(reg, job):
    validate_job(job)
    _data, numeric, categorical = input_schema(reg, job["arm"])
    frame = _eligible(year_frame(reg, job["year"]))
    require(set(numeric + categorical + list(KEEP)) <= set(frame), "FIT_COLUMNS_MISSING")
    dates = pd.to_datetime(frame.race_date)
    require(dates.between("2007-01-01", "2026-11-08").all(), "FIT_WINDOW_INVALID")
    train = frame.loc[dates.dt.year.between(2007, job["year"] - 1)].copy()
    target = frame.loc[dates.dt.year.eq(job["year"])].copy()
    require(len(train) >= 50000 and len(target) > 0, "FIT_DATA_INSUFFICIENT")
    require(
        pd.to_datetime(train.race_date).max().date() < dt.date(job["year"], 1, 1), "FUTURE_TRAINING"
    )
    return train, target, numeric, categorical, 2007


def training_weights(train, job):
    """Keep every189 recipe exactly unweighted and validate its chronological scope."""
    validate_job(job)
    cutoff = pd.Timestamp(job["year"] - 1, 12, 31)
    dates = pd.to_datetime(train.race_date)
    require(
        len(train) > 0
        and dates.notna().all()
        and (dates <= cutoff).all()
        and (dates >= pd.Timestamp("2007-01-01")).all(),
        "WEIGHT_TRAINING_WINDOW_INVALID",
    )
    require(
        train.groupby("race_id", sort=False).race_date.nunique().eq(1).all(),
        "WEIGHT_RACE_DATE_CONFLICT",
    )
    values = np.ones(len(train), dtype=np.float64)
    return None, {
        "definition": WEIGHT_DEFINITION[job["arm"]],
        "cutoff": cutoff.date().isoformat(),
        "rows": len(values),
        "sha256_float64_le": hashlib.sha256(values.astype("<f8").tobytes()).hexdigest(),
        "min": 1.0,
        "max": 1.0,
        "mean": 1.0,
        "applied_to_dataset": False,
    }


def recipe_for(arm):
    require(arm in ARMS, "ARM_NOT_REGISTERED")
    value = RECIPES[arm]
    return {
        "numeric": list(value["numeric"]),
        "categorical": list(value["categorical"]),
        "params": dict(value["params"]),
        "rounds": value["rounds"],
    }


def _fit_identity(reg, job):
    validate_job(job)
    data, numeric, categorical = input_schema(reg, job["arm"])
    return identity_sha(
        {
            "registration_sha": reg["registration_sha"],
            "job": job,
            "rows_file_sha": data["file_sha"],
            "numeric": numeric,
            "categorical": categorical,
            "train_start_year": 2007,
            "training_cutoff": f"{job['year'] - 1}-12-31",
            "weight_definition": WEIGHT_DEFINITION[job["arm"]],
            "recipe": recipe_for(job["arm"]),
            "text_transform": reg["transforms"][str(job["year"])],
        }
    )


def _verify_fit(reg, job, output, *, replay):
    output = Path(output)
    require(
        {p.name for p in output.iterdir() if p.is_file()} == FIT_FILES,
        "FIT_FILES_CHANGED",
    )
    manifest = read(output / "manifest.json")
    require(
        manifest.get("manifest_sha")
        == identity_sha({k: v for k, v in manifest.items() if k != "manifest_sha"})
        and manifest.get("fit_identity") == _fit_identity(reg, job)
        and manifest.get("job") == job
        and manifest.get("registration_sha") == reg["registration_sha"]
        and manifest.get("source_contract_sha") == CONTRACT_SHA
        and manifest.get("runtime") == runtime()
        and manifest.get("params") == {**recipe_for(job["arm"])["params"], "seed": job["seed"]}
        and manifest.get("rounds") == recipe_for(job["arm"])["rounds"]
        and manifest.get("recipe") == recipe_for(job["arm"])
        and type(manifest.get("actual_iterations")) is int
        and 1 <= manifest["actual_iterations"] <= ROUNDS,
        "CACHED_FIT_CONTRACT_CHANGED",
    )
    for name, key in (
        ("model.txt", "model_sha"),
        ("predictions.parquet", "prediction_file_sha"),
        ("feature_spec.json", "feature_spec_sha"),
    ):
        require(file_sha(output / name) == manifest.get(key), "CACHED_FIT_BYTES_CHANGED")
    spec_keys = (
        "features",
        "numeric",
        "categorical",
        "cat_maps",
        "observed_categories",
        "job",
        "train_from",
        "training_cutoff",
        "source_contract_sha",
        "registration_sha",
        "training_weights",
        "recipe",
        "text_transform",
    )
    require(
        read(output / "feature_spec.json") == {k: manifest.get(k) for k in spec_keys},
        "CACHED_FEATURE_SPEC_CHANGED",
    )
    data, numeric, categorical = input_schema(reg, job["arm"])
    require(
        manifest.get("numeric") == numeric
        and manifest.get("categorical") == categorical
        and manifest.get("features") == numeric + categorical
        and manifest.get("rows_file_sha") == data["file_sha"]
        and manifest.get("text_transform") == reg["transforms"][str(job["year"])]
        and manifest.get("training_cutoff") == f"{job['year'] - 1}-12-31"
        and manifest.get("train_from") == "2007-01-01",
        "CACHED_FEATURE_SCHEMA_CHANGED",
    )
    if replay:
        train, target, _n, _c, _start = fit_inputs(reg, job)
        _weights, weight_audit = training_weights(train, job)
        maps, observed = category_maps(train, categorical)
        prediction = pd.read_parquet(output / "predictions.parquet")
        require(
            manifest.get("cat_maps") == maps
            and manifest.get("observed_categories") == observed
            and manifest.get("training_rows") == len(train)
            and manifest.get("target_rows") == len(target)
            and manifest.get("train_keys_sha") == ordered_keys_sha(train)
            and manifest.get("target_keys_sha") == ordered_keys_sha(target)
            and manifest.get("training_weights") == weight_audit
            and prediction[list(KEEP)]
            .reset_index(drop=True)
            .equals(target[list(KEEP)].reset_index(drop=True)),
            "CACHED_PARTITION_CHANGED",
        )
        booster = lgb.Booster(model_file=str(output / "model.txt"))
        require(
            booster.feature_name() == numeric + categorical
            and booster.current_iteration() == manifest["actual_iterations"],
            "CACHED_BOOSTER_PROFILE_CHANGED",
        )
        values = booster.predict(design_matrix(target, manifest), num_threads=1)
        require(
            np.allclose(values, prediction.p_raw.to_numpy(float), atol=1e-12, rtol=0),
            "CACHED_NATIVE_REPLAY_FAILED",
        )
    return manifest


def fit_one(reg, job, output):
    store = ArtifactStore(output)
    require(not any(store.root.iterdir()), "INCOMPLETE_FIT_OUTPUT")
    started = time.monotonic()
    train, target, numeric, categorical, start_year = fit_inputs(reg, job)
    weights, weight_audit = training_weights(train, job)
    maps, observed = category_maps(train, categorical)
    data, _n, _c = input_schema(reg, job["arm"])
    manifest = {
        "schema_version": "jrdb-text-probe189-model-v1",
        "job": job,
        "arm": job["arm"],
        "year": job["year"],
        "seed": job["seed"],
        "fit_identity": _fit_identity(reg, job),
        "registration_sha": reg["registration_sha"],
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "production_activation_allowed": False,
        "rows_file_sha": data["file_sha"],
        "text_transform": reg["transforms"][str(job["year"])],
        "numeric": numeric,
        "categorical": categorical,
        "features": numeric + categorical,
        "cat_maps": maps,
        "observed_categories": observed,
        "runtime": runtime(),
        "params": {**recipe_for(job["arm"])["params"], "seed": job["seed"]},
        "rounds": recipe_for(job["arm"])["rounds"],
        "recipe": recipe_for(job["arm"]),
        "train_from": f"{start_year}-01-01",
        "training_cutoff": f"{job['year'] - 1}-12-31",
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
    booster = lgb.train(manifest["params"], dataset, num_boost_round=manifest["rounds"])
    values = np.asarray(booster.predict(xt, num_threads=1), dtype=float)
    require(
        np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
        "INVALID_PREDICTION",
    )
    raw = booster.model_to_string().encode()
    store.write_bytes("model.txt", raw)
    again = np.asarray(lgb.Booster(model_str=raw.decode()).predict(xt, num_threads=1), dtype=float)
    require(np.allclose(values, again, atol=1e-12, rtol=0), "NATIVE_SAVE_REPLAY_FAILED")
    prediction = target[list(KEEP)].copy()
    prediction["p_raw"] = values
    prediction["seed"] = job["seed"]
    store.write_parquet("predictions.parquet", prediction)
    spec = {
        k: manifest[k]
        for k in (
            "features",
            "numeric",
            "categorical",
            "cat_maps",
            "observed_categories",
            "job",
            "train_from",
            "training_cutoff",
            "source_contract_sha",
            "registration_sha",
            "training_weights",
            "recipe",
            "text_transform",
        )
    }
    store.write_json("feature_spec.json", spec)
    manifest.update(
        model_sha=file_sha(store.path("model.txt")),
        prediction_file_sha=file_sha(store.path("predictions.parquet")),
        feature_spec_sha=file_sha(store.path("feature_spec.json")),
        actual_iterations=booster.current_iteration(),
        elapsed_seconds=time.monotonic() - started,
        native_roundtrip_max_abs_diff=float(np.max(np.abs(values - again))),
    )
    manifest["manifest_sha"] = identity_sha(manifest)
    store.write_json("manifest.json", manifest)
    _verify_fit(reg, job, store.root, replay=False)
    return manifest


def completed_job(reg, job, *, replay=True):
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
        set(done.get("files", {})) == {str(relative / name) for name in FIT_FILES},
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
        and file_sha(start_path) == end.get("start_file_sha") == done.get("start_file_sha")
        and file_sha(end_path) == done.get("end_file_sha")
        and file_sha(result_path) == done.get("worker_result_file_sha")
        and type(end.get("elapsed_seconds")) in (float, int)
        and 0 <= end["elapsed_seconds"] <= LIMITS["max_fit_seconds"]
        and type(end.get("peak_rss_bytes")) is int
        and 0 < end["peak_rss_bytes"] <= LIMITS["max_rss_bytes"],
        "COMPLETED_ATTEMPT_CLOSURE_CHANGED",
    )
    for name, digest in done["files"].items():
        require(file_sha(regular(root / name)) == digest, "COMPLETED_JOB_BYTES_CHANGED")
    manifest = _verify_fit(reg, job, root / relative, replay=replay)
    require(
        manifest["manifest_sha"] == result.get("manifest_sha"),
        "COMPLETED_RESULT_CHANGED",
    )
    return done


def budget(store, reg):
    starts = sorted(store.path("attempts").glob("*/start.json"))
    ends = []
    for path in starts:
        start = sealed(read(path), "start_sha")
        require(
            start.get("registration_sha") == reg["registration_sha"]
            and start.get("status") == "STARTED",
            "ATTEMPT_ACCOUNTING_CHANGED",
        )
        validate_job(start.get("job"))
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
                store.path(f"completed/{job_id(start['job'])}.json").is_file(),
                "UNACCOUNTED_COMPLETED_ATTEMPT",
            )
        ends.append(value)
    return {
        "actual_starts": len(starts),
        "charged_starts": len(starts) + SMOKE_RESERVED_STARTS,
        "charged_worker_seconds": sum(v["elapsed_seconds"] for v in ends) + SMOKE_RESERVED_SECONDS,
        "failed_starts": sum(v.get("status") != "COMPLETED" for v in ends),
    }


def execute_attempt(registration_path, attempt):
    """Child entry: an allocated attempt is mandatory, direct unbudgeted fits are refused."""
    reg = validate_registration(registration_path)
    require(re.fullmatch(r"attempts/[0-9]{6}", attempt) is not None, "ATTEMPT_PATH_INVALID")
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
    arms, selection = selection_context(reg, stage, selection_path)
    require(job in stage_jobs(reg, stage, arms), "JOB_NOT_REGISTERED")
    store = ArtifactStore(reg["artifact_root"])
    accounting = budget(store, reg)
    require(accounting["failed_starts"] == 0, "FAILED_ATTEMPT_REQUIRES_REVIEW")
    require(accounting["charged_starts"] < LIMITS["max_starts"], "START_BUDGET_EXHAUSTED")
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
        **selection,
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
        store.write_json(attempt + "/launch.json", {"pid": process.pid, "started_at": stamp})
        while process.poll() is None:
            require(time.monotonic() - started <= LIMITS["max_fit_seconds"], "FIT_TIMEOUT")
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
                for name in sorted(FIT_FILES)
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
    require(stage in STAGES, "STAGE_INVALID")
    arms, selection = selection_context(reg, stage, selection_path)
    if stage == "screen":
        return
    store = ArtifactStore(reg["artifact_root"])
    previous = "screen" if stage == "confirm" else "confirm"
    path = store.path(f"stages/{previous}.json")
    require(path.is_file(), "PREVIOUS_STAGE_NOT_COMPLETE")
    report = sealed(read(path), "stage_sha")
    jobs = stage_jobs(reg, previous, None if previous == "screen" else arms)
    require(
        report.get("registration_sha") == reg["registration_sha"]
        and report.get("stage") == previous
        and report.get("status") == "STAGE_COMPLETE"
        and report.get("jobs") == len(jobs)
        and (previous == "screen" or all(report.get(k) == value for k, value in selection.items())),
        "PREVIOUS_STAGE_CHANGED",
    )
    receipts = []
    for job in jobs:
        done = completed_job(reg, job, replay=False)
        require(done is not None, "PREVIOUS_STAGE_NOT_COMPLETE")
        receipts.append(done["receipt_sha"])
    require(report.get("receipts") == receipts, "PREVIOUS_STAGE_RECEIPTS_CHANGED")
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
        arms, selection = selection_context(reg, stage, selection_path)
        jobs = stage_jobs(reg, stage, arms)
        results, reused = [], 0
        for job in jobs:
            done = completed_job(reg, job, replay=True)
            was_reused = done is not None
            if done is None:
                done = _launch(registration_path, reg, stage, job, selection_path)
            else:
                reused += 1
            results.append(done)
            print(
                json.dumps({"status": "JOB_COMPLETED", "job": job, "reused": was_reused}),
                flush=True,
            )
        report = {
            "status": "STAGE_COMPLETE",
            "stage": stage,
            "registration_sha": reg["registration_sha"],
            "jobs": len(jobs),
            "receipts": [r["receipt_sha"] for r in results],
            **selection,
        }
        report["stage_sha"] = identity_sha(report)
        store.write_json(f"stages/{stage}.json", report)
        return {**report, "reused": reused, "budget": budget(store, reg)}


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
            result = run_stage(args.registration, args.stage, selection_path=args.selection)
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
