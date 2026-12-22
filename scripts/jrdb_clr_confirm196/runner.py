"""Allocated, serial FULL_SMALL fits for the fixed 196 fifteen-seed comparison.

Only 27 new jobs are admissible. The three foreign 195 jobs are deliberately
outside this runner's attempt ledger and are verified by the input/evaluation
owner. No selection, production activation, network or database path exists.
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
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.runner import runtime

from . import common as C

MODULE = "scripts.jrdb_clr_confirm196.runner"
STAGES = C.STAGES
ROUNDS = 300
LIMITS = {
    "max_workers": 1,
    "max_starts": 27,
    "worker_seconds": 18000,
    "max_fit_seconds": 600,
    "max_rss_bytes": 16 * 1024**3,
}
FIT_FILES = {"model.txt", "manifest.json", "feature_spec.json", "predictions.parquet"}
SPEC_KEYS = (
    "features",
    "numeric",
    "categorical",
    "cat_maps",
    "observed_categories",
    "job",
    "registration_sha",
    "rows_file_sha",
    "recipe",
    "params",
    "objective_profile",
    "training_weights",
    "training_group_profile",
    "target_group_profile",
    "train_from",
    "training_cutoff",
    "target_start",
    "target_end",
    "comparison_profile",
    "fit_role",
    "rounds",
)


class ProbeRefused(ValueError):
    """A first-party reason code, never provider content."""


def require(value, reason):
    if not value:
        raise ProbeRefused(reason)


def _read(path, seal=None):
    value = C.read(path)
    return C.sealed(value, seal) if seal else value


def _write(store, path, value, seal):
    document = {**value, seal: identity_sha(value)}
    store.write_json(path, document)
    return document


def _regular(path):
    path = Path(path).absolute()
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "REGULAR_INPUT_REQUIRED",
    )
    return path


def stage_jobs(reg, stage):
    require(stage in STAGES, "STAGE_INVALID")
    return C.new_jobs(reg, stage)


def _new_job(reg, job):
    C.validate_job(job)
    require(
        any(job in stage_jobs(reg, s) for s in STAGES), "FOREIGN_OR_UNREGISTERED_FIT"
    )


def _window(reg, job):
    fold = reg["folds"][job["fold"]]
    return {
        "train_from": "2007-01-01",
        "training_cutoff": fold["train_end"],
        "target_start": fold["target_start"],
        "target_end": fold["target_end"],
    }


def _fit_identity(reg, job):
    return identity_sha(
        {
            "registration_sha": reg["registration_sha"],
            "job": job,
            "dataset": reg["dataset"],
            "recipe": reg["recipe"],
            "comparison_profile": reg["comparison_profile"],
            "objective_profile": C.O.PROFILE,
            **_window(reg, job),
        }
    )


def training_weights(train, reg, job):
    dates = pd.to_datetime(train.race_date)
    w = _window(reg, job)
    require(
        len(train) > 0
        and dates.between(w["train_from"], w["training_cutoff"]).all()
        and train.groupby("race_id", sort=False).race_date.nunique().eq(1).all(),
        "TRAINING_WEIGHT_WINDOW_INVALID",
    )
    return {
        "definition": "uniform",
        "applied_to_dataset": False,
        "cutoff": w["training_cutoff"],
        "rows": len(train),
        "min": 1.0,
        "max": 1.0,
        "mean": 1.0,
        "sha256_float64_le": hashlib.sha256(
            np.ones(len(train), dtype="<f8").tobytes()
        ).hexdigest(),
    }


def native_predict(booster, matrix, target):
    raw = booster.predict(matrix, raw_score=True, num_iteration=ROUNDS, num_threads=1)
    values = C.O.probabilities(raw, C.O.sizes_from_ids(target.race_id.to_numpy()))
    require(
        len(values) == len(target)
        and np.isfinite(values).all()
        and ((values >= 0) & (values <= 1)).all(),
        "INVALID_NATIVE_PROBABILITIES",
    )
    return values


def _fit_path(reg, output):
    output = Path(output).absolute()
    relative = output.relative_to(Path(reg["artifact_root"]))
    require(
        len(relative.parts) == 3
        and relative.parts[0] == "attempts"
        and re.fullmatch(r"[0-9]{6}", relative.parts[1])
        and relative.parts[2] == "fit"
        and not any(p.is_symlink() for p in (output, *output.parents)),
        "ALLOCATED_FIT_OUTPUT_REQUIRED",
    )
    return output


def _verify_fit(reg, job, output, *, replay):
    _new_job(reg, job)
    output = _fit_path(reg, output)
    require({p.name for p in output.iterdir()} == FIT_FILES, "FIT_FILE_SET_CHANGED")
    m = _read(_regular(output / "manifest.json"), "manifest_sha")
    expected = {
        "schema_version": "jrdb-clr-confirm196-model-v1",
        "job": job,
        "registration_sha": reg["registration_sha"],
        "fit_identity": _fit_identity(reg, job),
        "rows_file_sha": reg["dataset"]["file_sha"],
        "recipe": reg["recipe"],
        "params": {**reg["recipe"]["params"], "seed": job["seed"]},
        "runtime": runtime(),
        "rounds": ROUNDS,
        "actual_iterations": ROUNDS,
        "numeric": list(C.NUMERIC),
        "categorical": list(C.CATEGORICAL),
        "features": list(C.NUMERIC) + list(C.CATEGORICAL),
        "objective_profile": C.O.PROFILE,
        "comparison_profile": reg["comparison_profile"],
        "fit_role": "outer",
        "production_activation_allowed": False,
        **_window(reg, job),
    }
    require(all(m.get(k) == v for k, v in expected.items()), "FIT_PROFILE_CHANGED")
    for filename, field in (
        ("model.txt", "model_sha"),
        ("feature_spec.json", "feature_spec_sha"),
        ("predictions.parquet", "prediction_file_sha"),
    ):
        require(C.sha(_regular(output / filename)) == m.get(field), "FIT_BYTES_CHANGED")
    require(
        _read(output / "feature_spec.json") == {k: m[k] for k in SPEC_KEYS},
        "FEATURE_SPEC_CHANGED",
    )
    if replay:
        train, target = C.fit_inputs(reg, job)
        maps, observed = C.category_maps(train, C.CATEGORICAL)
        context = {
            "cat_maps": maps,
            "observed_categories": observed,
            "training_weights": training_weights(train, reg, job),
            "training_rows": len(train),
            "target_rows": len(target),
            "train_keys_sha": C.keys_sha(train),
            "target_keys_sha": C.keys_sha(target),
            "training_group_profile": C.O.group_profile(train),
            "target_group_profile": C.O.group_profile(target),
        }
        require(
            all(m.get(k) == v for k, v in context.items()), "TRAIN_ONLY_CONTEXT_CHANGED"
        )
        booster = lgb.Booster(model_file=str(output / "model.txt"))
        require(
            booster.feature_name() == m["features"]
            and booster.num_feature() == 146
            and booster.current_iteration() == ROUNDS,
            "NATIVE_MODEL_PROFILE_CHANGED",
        )
        prediction = pd.read_parquet(output / "predictions.parquet")
        require(
            prediction[list(C.KEEP)]
            .reset_index(drop=True)
            .equals(target[list(C.KEEP)].reset_index(drop=True))
            and prediction.seed.eq(job["seed"]).all(),
            "PREDICTION_KEYS_OR_LABELS_CHANGED",
        )
        values = native_predict(booster, C.design_matrix(target, m), target)
        require(
            np.allclose(values, prediction.p_raw.to_numpy(float), atol=1e-12, rtol=0),
            "NATIVE_REPLAY_FAILED",
        )
    return m


def fit_one(reg, job, output):
    _new_job(reg, job)
    output = _fit_path(reg, output)
    attempt = output.parent
    start, worker = (
        _read(attempt / "start.json", "start_sha"),
        _read(attempt / "worker.json"),
    )
    require(
        start.get("job") == job
        and start.get("registration_sha") == reg["registration_sha"]
        and worker == {"pid": os.getpid(), "registration_sha": reg["registration_sha"]}
        and not (attempt / "end.json").exists(),
        "UNALLOCATED_FIT_REFUSED",
    )
    store = ArtifactStore(output)
    require(not any(store.root.iterdir()), "INCOMPLETE_FIT_OUTPUT")
    started = time.monotonic()
    train, target = C.fit_inputs(reg, job)
    maps, observed = C.category_maps(train, C.CATEGORICAL)
    m = {
        "schema_version": "jrdb-clr-confirm196-model-v1",
        "job": job,
        "registration_sha": reg["registration_sha"],
        "fit_identity": _fit_identity(reg, job),
        "rows_file_sha": reg["dataset"]["file_sha"],
        "runtime": runtime(),
        "recipe": reg["recipe"],
        "params": {**reg["recipe"]["params"], "seed": job["seed"]},
        "rounds": ROUNDS,
        "numeric": list(C.NUMERIC),
        "categorical": list(C.CATEGORICAL),
        "features": list(C.NUMERIC) + list(C.CATEGORICAL),
        "cat_maps": maps,
        "observed_categories": observed,
        "objective_profile": C.O.PROFILE,
        "training_weights": training_weights(train, reg, job),
        "training_group_profile": C.O.group_profile(train),
        "target_group_profile": C.O.group_profile(target),
        "training_rows": len(train),
        "target_rows": len(target),
        "train_keys_sha": C.keys_sha(train),
        "target_keys_sha": C.keys_sha(target),
        "comparison_profile": reg["comparison_profile"],
        "fit_role": "outer",
        "production_activation_allowed": False,
        **_window(reg, job),
    }
    x, xt = C.design_matrix(train, m), C.design_matrix(target, m)
    data = lgb.Dataset(
        x,
        label=train.won.to_numpy(float),
        feature_name=m["features"],
        categorical_feature=list(range(len(C.NUMERIC), 146)),
        free_raw_data=True,
    )
    params = {
        **m["params"],
        "objective": C.O.conditional_objective(
            C.O.sizes_from_ids(train.race_id.to_numpy()), train.won.to_numpy(float)
        ),
    }
    booster = lgb.train(params, data, num_boost_round=ROUNDS)
    require(
        booster.current_iteration() == ROUNDS
        and booster.num_feature() == 146
        and booster.feature_name() == m["features"],
        "ACTUAL_MODEL_PROFILE_DIFFERENT",
    )
    raw = booster.model_to_string(num_iteration=ROUNDS).encode()
    store.write_bytes("model.txt", raw)
    loaded = lgb.Booster(model_str=raw.decode())
    require(
        loaded.current_iteration() == ROUNDS and loaded.feature_name() == m["features"],
        "SAVED_NATIVE_PROFILE_DIFFERENT",
    )
    values, again = (
        native_predict(booster, xt, target),
        native_predict(loaded, xt, target),
    )
    require(np.allclose(values, again, atol=1e-12, rtol=0), "NATIVE_SAVE_REPLAY_FAILED")
    prediction = target[list(C.KEEP)].copy()
    prediction["p_raw"], prediction["seed"] = values, job["seed"]
    store.write_parquet("predictions.parquet", prediction)
    store.write_json("feature_spec.json", {k: m[k] for k in SPEC_KEYS})
    m.update(
        model_sha=C.sha(store.path("model.txt")),
        feature_spec_sha=C.sha(store.path("feature_spec.json")),
        prediction_file_sha=C.sha(store.path("predictions.parquet")),
        actual_iterations=booster.current_iteration(),
        elapsed_seconds=time.monotonic() - started,
        native_roundtrip_max_abs_diff=float(np.max(np.abs(values - again))),
    )
    m = _write(store, "manifest.json", m, "manifest_sha")
    _verify_fit(reg, job, output, replay=False)
    return m


def _attempts(store, reg):
    root = store.root / "attempts"
    folders = sorted(root.iterdir()) if root.exists() else []
    seen, records = set(), []
    for i, folder in enumerate(folders, 1):
        require(
            folder.is_dir() and not folder.is_symlink() and folder.name == f"{i:06d}",
            "UNACCOUNTED_ATTEMPT_DIRECTORY",
        )
        start = _read(_regular(folder / "start.json"), "start_sha")
        _new_job(reg, start.get("job"))
        key = C.job_id(start["job"])
        require(key not in seen, "DUPLICATE_JOB_START")
        seen.add(key)
        require(
            start.get("status") == "STARTED"
            and start.get("registration_sha") == reg["registration_sha"]
            and start.get("stage") in STAGES
            and start["job"] in stage_jobs(reg, start["stage"]),
            "START_IDENTITY_CHANGED",
        )
        end = _read(_regular(folder / "end.json"), "end_sha")
        require(
            end.get("registration_sha") == reg["registration_sha"]
            and end.get("job") == start["job"]
            and end.get("start_file_sha") == C.sha(folder / "start.json")
            and end.get("status") in {"COMPLETED", "FAILED"}
            and type(end.get("elapsed_seconds")) in (float, int)
            and np.isfinite(end["elapsed_seconds"])
            and end["elapsed_seconds"] >= 0,
            "ATTEMPT_END_CHANGED",
        )
        if end["status"] == "COMPLETED":
            require(
                end["elapsed_seconds"] <= LIMITS["max_fit_seconds"]
                and type(end.get("peak_rss_bytes")) is int
                and 0 < end["peak_rss_bytes"] <= LIMITS["max_rss_bytes"]
                and store.path(f"completed/{key}.json").is_file(),
                "COMPLETED_ATTEMPT_INVALID",
            )
        records.append((folder, start, end))
    return records


def budget(store, reg):
    records = _attempts(store, reg)
    return {
        "actual_starts": len(records),
        "charged_starts": len(records),
        "smoke_reserved_starts": 0,
        "actual_synthetic_starts": 0,
        "h2_starts": sum(s["stage"] == "h2_2026" for _, s, _ in records),
        "latest_starts": sum(s["stage"] == "latest" for _, s, _ in records),
        "failed_starts": sum(e["status"] != "COMPLETED" for _, _, e in records),
        "charged_worker_seconds": sum(e["elapsed_seconds"] for _, _, e in records),
    }


def completed_job(reg, job, *, replay=False):
    C.validate_job(job)
    if not any(job in stage_jobs(reg, s) for s in STAGES):
        return None
    root = Path(reg["artifact_root"])
    path = root / f"completed/{C.job_id(job)}.json"
    if not path.exists():
        return None
    done = _read(_regular(path), "receipt_sha")
    require(
        done.get("status") == "COMPLETED"
        and done.get("job") == job
        and done.get("registration_sha") == reg["registration_sha"],
        "COMPLETED_IDENTITY_CHANGED",
    )
    output = _fit_path(reg, root / done.get("output", ""))
    relative = output.relative_to(root)
    require(
        set(done.get("files", {})) == {str(relative / n) for n in FIT_FILES},
        "COMPLETED_FILE_SET_CHANGED",
    )
    for name, digest in done["files"].items():
        require(C.sha(_regular(root / name)) == digest, "COMPLETED_FILE_BYTES_CHANGED")
    a = output.parent
    start, end = _read(a / "start.json", "start_sha"), _read(a / "end.json", "end_sha")
    result = _read(a / "result.json", "result_sha")
    launch, worker = _read(a / "launch.json"), _read(a / "worker.json")
    require(
        start.get("status") == "STARTED"
        and end.get("status") == "COMPLETED"
        and result.get("status") == "FIT_COMPLETED"
        and all(
            x.get("registration_sha") == reg["registration_sha"]
            for x in (start, end, result, worker)
        )
        and all(x.get("job") == job for x in (start, end, result))
        and start.get("stage") in STAGES
        and job in stage_jobs(reg, start["stage"])
        and type(start.get("controller_pid")) is int
        and start["controller_pid"] > 0
        and type(launch.get("pid")) is int
        and launch["pid"] > 0
        and launch["pid"] == worker.get("pid")
        and launch.get("started_at") == start.get("started_at")
        and isinstance(start.get("started_at"), str),
        "ATTEMPT_PROCESS_IDENTITY_CHANGED",
    )
    require(
        done.get("start_file_sha")
        == end.get("start_file_sha")
        == C.sha(a / "start.json")
        and done.get("end_file_sha") == C.sha(a / "end.json")
        and done.get("worker_result_file_sha") == C.sha(a / "result.json"),
        "ATTEMPT_CLOSURE_HASH_CHANGED",
    )
    require(
        type(end.get("elapsed_seconds")) in (float, int)
        and 0 <= end["elapsed_seconds"] <= LIMITS["max_fit_seconds"]
        and type(result.get("peak_rss_bytes")) is int
        and type(end.get("peak_rss_bytes")) is int
        and 0
        < result["peak_rss_bytes"]
        <= end["peak_rss_bytes"]
        <= LIMITS["max_rss_bytes"],
        "COMPLETED_RESOURCE_LIMIT_CHANGED",
    )
    m = _verify_fit(reg, job, output, replay=replay)
    require(
        m["manifest_sha"] == result.get("manifest_sha")
        and type(m.get("elapsed_seconds")) in (float, int)
        and 0 <= m["elapsed_seconds"] <= end["elapsed_seconds"],
        "RESULT_MANIFEST_BINDING_CHANGED",
    )
    return done


def execute_attempt(registration_path, attempt):
    reg = C.validate_registration(registration_path)
    require(
        re.fullmatch(r"attempts/[0-9]{6}", attempt) is not None, "ATTEMPT_PATH_INVALID"
    )
    store = ArtifactStore(reg["artifact_root"])
    start = _read(store.path(attempt + "/start.json"), "start_sha")
    _new_job(reg, start.get("job"))
    require(
        start.get("registration_sha") == reg["registration_sha"]
        and start.get("status") == "STARTED"
        and start.get("stage") in STAGES
        and start["job"] in stage_jobs(reg, start["stage"])
        and not store.path(attempt + "/end.json").exists(),
        "UNALLOCATED_ATTEMPT",
    )
    store.write_json(
        attempt + "/worker.json",
        {"pid": os.getpid(), "registration_sha": reg["registration_sha"]},
    )
    try:
        m = fit_one(reg, start["job"], store.path(attempt + "/fit"))
        C.validate_registration(registration_path)
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        _write(
            store,
            attempt + "/result.json",
            {
                "status": "FIT_COMPLETED",
                "job": start["job"],
                "registration_sha": reg["registration_sha"],
                "manifest_sha": m["manifest_sha"],
                "peak_rss_bytes": int(
                    usage if sys.platform == "darwin" else usage * 1024
                ),
            },
            "result_sha",
        )
    except Exception as error:
        store.write_json(
            attempt + "/failure.json",
            {"status": "FAILED", "error_type": type(error).__name__},
        )
        raise ProbeRefused("WORKER_FIT_FAILED") from None


def _launch(registration_path, reg, stage, job):
    _new_job(reg, job)
    require(job in stage_jobs(reg, stage), "JOB_STAGE_CHANGED")
    store = ArtifactStore(reg["artifact_root"])
    b = budget(store, reg)
    require(b["failed_starts"] == 0, "FAILED_ATTEMPT_REQUIRES_REVIEW")
    require(
        b["charged_starts"] < LIMITS["max_starts"]
        and b["charged_worker_seconds"] + LIMITS["max_fit_seconds"]
        <= LIMITS["worker_seconds"],
        "FIT_BUDGET_EXHAUSTED",
    )
    attempt = f"attempts/{b['actual_starts'] + 1:06d}"
    stamp, started = dt.datetime.now(dt.UTC).isoformat(), time.monotonic()
    _write(
        store,
        attempt + "/start.json",
        {
            "status": "STARTED",
            "job": job,
            "stage": stage,
            "registration_sha": reg["registration_sha"],
            "controller_pid": os.getpid(),
            "started_at": stamp,
        },
        "start_sha",
    )
    process, peak = None, 0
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
            peak = max(peak, sum(int(v) * 1024 for v in sample.stdout.split()))
            require(peak <= LIMITS["max_rss_bytes"], "FIT_RSS_EXCEEDED")
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        require(process.returncode == 0, "WORKER_EXIT_FAILED")
        result = _read(store.path(attempt + "/result.json"), "result_sha")
        require(
            result.get("status") == "FIT_COMPLETED"
            and result.get("job") == job
            and result.get("registration_sha") == reg["registration_sha"]
            and type(result.get("peak_rss_bytes")) is int
            and result["peak_rss_bytes"] > 0,
            "WORKER_RESULT_INVALID",
        )
        peak = max(peak, result["peak_rss_bytes"])
        require(peak <= LIMITS["max_rss_bytes"], "FIT_RSS_EXCEEDED")
        output = store.path(attempt + "/fit")
        m = _verify_fit(reg, job, output, replay=False)
        require(m["manifest_sha"] == result["manifest_sha"], "WORKER_MANIFEST_CHANGED")
        elapsed = time.monotonic() - started
        require(elapsed <= LIMITS["max_fit_seconds"], "FIT_TIMEOUT")
        _write(
            store,
            attempt + "/end.json",
            {
                "status": "COMPLETED",
                "job": job,
                "registration_sha": reg["registration_sha"],
                "elapsed_seconds": elapsed,
                "peak_rss_bytes": peak,
                "start_file_sha": C.sha(store.path(attempt + "/start.json")),
            },
            "end_sha",
        )
        receipt = {
            "status": "COMPLETED",
            "job": job,
            "registration_sha": reg["registration_sha"],
            "output": attempt + "/fit",
            "files": {
                str((output / n).relative_to(store.root)): C.sha(output / n)
                for n in sorted(FIT_FILES)
            },
            "start_file_sha": C.sha(store.path(attempt + "/start.json")),
            "end_file_sha": C.sha(store.path(attempt + "/end.json")),
            "worker_result_file_sha": C.sha(store.path(attempt + "/result.json")),
        }
        return _write(store, f"completed/{C.job_id(job)}.json", receipt, "receipt_sha")
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        if not store.path(attempt + "/end.json").exists():
            _write(
                store,
                attempt + "/end.json",
                {
                    "status": "FAILED",
                    "job": job,
                    "registration_sha": reg["registration_sha"],
                    "elapsed_seconds": time.monotonic() - started,
                    "peak_rss_bytes": peak,
                    "start_file_sha": C.sha(store.path(attempt + "/start.json")),
                    "error_type": type(error).__name__,
                },
                "end_sha",
            )
        raise


def _stage_dependency(reg, stage):
    require(stage in STAGES, "STAGE_INVALID")
    if stage == "latest":
        from . import evaluate

        proof = _read(Path(reg["artifact_root"]) / "stages/h2_2026.json", "stage_sha")
        require(
            proof.get("status") == "STAGE_COMPLETE"
            and proof.get("stage") == "h2_2026"
            and proof.get("registration_sha") == reg["registration_sha"],
            "H2_STAGE_CHANGED",
        )
        receipts = [
            completed_job(reg, job, replay=False) for job in stage_jobs(reg, "h2_2026")
        ]
        require(
            all(r is not None for r in receipts)
            and proof.get("receipts") == [r["receipt_sha"] for r in receipts]
            and proof.get("jobs") == 12,
            "H2_RECEIPTS_CHANGED",
        )
        evaluate.read_report(reg, "h2_2026")


def run_stage(registration_path, stage):
    reg = C.validate_registration(registration_path)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ProbeRefused("CONTROLLER_ALREADY_ACTIVE") from None
        _stage_dependency(reg, stage)
        results, resumed = [], 0
        for job in stage_jobs(reg, stage):
            done = completed_job(reg, job, replay=True)
            was_reused = done is not None
            if done is None:
                done = _launch(registration_path, reg, stage, job)
            else:
                resumed += 1
            results.append(done)
            print(
                json.dumps(
                    {
                        "status": "JOB_COMPLETED",
                        "job": job,
                        "resumed_new_job": was_reused,
                    }
                ),
                flush=True,
            )
        report = {
            "status": "STAGE_COMPLETE",
            "registration_sha": reg["registration_sha"],
            "stage": stage,
            "jobs": len(results),
            "receipts": [r["receipt_sha"] for r in results],
            "logical_parent_jobs": 15,
            "foreign_reused_jobs": 3 if stage == "h2_2026" else 0,
        }
        report["stage_sha"] = identity_sha(report)
        path = store.path(f"stages/{stage}.json")
        if path.exists():
            require(_read(path) == report, "STAGE_CLOSURE_CHANGED")
        else:
            store.write_json(f"stages/{stage}.json", report)
        return {**report, "resumed_new_jobs": resumed, "budget": budget(store, reg)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit",))
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--attempt")
    args = parser.parse_args(argv)
    try:
        require(args.attempt is not None, "ALLOCATED_ATTEMPT_REQUIRED")
        execute_attempt(args.registration, args.attempt)
        result = {"status": "WORKER_COMPLETE"}
        print(json.dumps(result, sort_keys=True), flush=True)
        return 0
    except Exception as error:
        print(
            json.dumps({"status": "FAILED", "error_type": type(error).__name__}),
            flush=True,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
