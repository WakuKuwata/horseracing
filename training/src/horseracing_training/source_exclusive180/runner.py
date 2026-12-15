"""Registered native-source fits; no old dataset, vocabulary or ID lookup is read."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import resource
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.features import CATEGORICAL_FEATURES, GROUP_FEATURES
from horseracing_training.jrdb_feature_cycle179.model import (
    BASELINE_CAT,
    BASELINE_NUM,
    FIXED_PARAMS,
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from .contract import CONTRACT_SHA, VERSION, require
from .evaluate import GATE

ROUNDS = 300
HEADS = ("win77", "win100", "top2", "top3")
MODULE = "horseracing_training.source_exclusive180.runner"
LIMITS = {
    "max_workers": 2,
    "max_starts": 144,
    "worker_seconds": 42600,
    "max_fit_seconds": 600,
    "max_rss_bytes": 16 * 1024**3,
    "smoke_reserved_starts": 6,
    "smoke_reserved_seconds": 120,
}
FIT_FILES = {"model.txt", "manifest.json", "predictions.parquet", "feature_spec.json"}


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def jobs():
    return [
        {"year": year, "head": head, "seed": seed}
        for year in [2026, *range(2019, 2026)]
        for head in HEADS
        for seed in range(1, (15 if head.startswith("win") and year == 2026 else 3) + 1)
    ]


def job_id(job):
    return f"{job['head']}/year={job['year']}/seed={job['seed']}"


def features_for(head):
    require(head in HEADS, "HEAD_NOT_REGISTERED")
    extra = [c for group in ("T2", "M1") for c in GROUP_FEATURES[group]] if head == "win100" else []
    return (
        list(BASELINE_NUM) + [c for c in extra if c not in CATEGORICAL_FEATURES],
        list(BASELINE_CAT) + [c for c in extra if c in CATEGORICAL_FEATURES],
    )


def runtime():
    import platform

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "lightgbm": lgb.__version__,
    }


def validate_registration(path):
    reg = read(path)
    require(
        reg["registration_sha"]
        == identity_sha({k: v for k, v in reg.items() if k != "registration_sha"}),
        "TRAINING_REGISTRATION_CHANGED",
    )
    require(
        reg["source_contract_sha"] == CONTRACT_SHA
        and reg["runtime"] == runtime()
        and reg["jobs"] == jobs(),
        "TRAINING_CONTRACT_OR_RUNTIME_CHANGED",
    )
    require(file_sha(reg["rows_path"]) == reg["rows_file_sha"], "DATASET_CHANGED")
    require(
        reg.get("params") == FIXED_PARAMS
        and reg.get("rounds") == ROUNDS
        and reg.get("limits") == LIMITS
        and reg.get("quality_gate") == GATE
        and reg.get("train_from") == "2007-01-01"
        and reg.get("evaluation_through") == "2026-11-08"
        and reg.get("source_contract_version") == VERSION,
        "TRAINING_DESIGN_CHANGED",
    )
    require(
        file_sha(reg["dataset_manifest_path"]) == reg["dataset_manifest_sha"],
        "DATASET_MANIFEST_CHANGED",
    )
    proof = read(reg["dataset_manifest_path"])
    require(
        proof.get("status") == "DATA_READY"
        and proof.get("source_contract_sha") == CONTRACT_SHA
        and proof.get("identity_bytes_verified") is True
        and proof.get("legacy_mapping_reads") == 0
        and proof.get("rows_file_sha") == reg["rows_file_sha"],
        "DATASET_NOT_QUALIFIED",
    )
    schema = {
        head: dict(zip(("numeric", "categorical"), features_for(head), strict=True))
        for head in HEADS
    }
    require(reg.get("feature_schema") == schema, "FEATURE_SCHEMA_CHANGED")
    require(bool(reg["code_hashes"]), "TRAINING_SOURCE_PINS_MISSING")
    for source, digest in reg["code_hashes"].items():
        require(file_sha(source) == digest, "TRAINING_SOURCE_CHANGED")
    return reg


def _eligible(frame):
    f = frame.copy()
    require(
        not f.duplicated(["race_id", "horse_id"]).any()
        and not f.duplicated(["race_id", "horse_number"]).any(),
        "FIT_KEYS_AMBIGUOUS",
    )
    known = f.result_status.isin(["finished", "stopped", "disqualified"])
    ranks = pd.to_numeric(f.finish_order, errors="coerce")
    finished = f.result_status.eq("finished")
    known &= ~finished | (ranks.ge(1) & ranks.le(18) & ranks.eq(np.floor(ranks)))
    known &= f.won.isin([0, 1]) & f.won.eq(finished & ranks.eq(1))
    if "complete_results" in f:
        known &= f.complete_results.fillna(False).astype(bool)
    valid = known & f.race_ok.fillna(False).astype(bool)
    counts = f.groupby("race_id").horse_id.transform("size")
    valid &= counts.eq(f.field_size) & counts.ge(2)
    valid = valid.groupby(f.race_id).transform("all")
    valid &= f.groupby("race_id").won.transform("sum").eq(1)
    return f.loc[valid].sort_values(["race_id", "horse_number"]).reset_index(drop=True)


def fit_one(frame, *, job, identity, output, smoke=False):
    year, head, seed = job["year"], job["head"], job["seed"]
    require(
        head in HEADS
        and type(year) is int
        and 2019 <= year <= 2026
        and type(seed) is int
        and 1 <= seed <= (15 if year == 2026 and head.startswith("win") else 3),
        "FIT_NOT_REGISTERED",
    )
    require(identity.get("source_contract_sha") == CONTRACT_SHA, "FIT_SOURCE_CONTRACT_MISSING")
    frame = _eligible(frame)
    dates = pd.to_datetime(frame.race_date)
    require(dates.between("2007-01-01", "2026-11-08").all(), "HISTORICAL_FIT_WINDOW_INVALID")
    require(
        not frame.duplicated(["race_id", "horse_id"]).any()
        and not frame.duplicated(["race_id", "horse_number"]).any(),
        "FIT_KEYS_AMBIGUOUS",
    )
    train, target = (
        frame.loc[dates.dt.year.lt(year)].copy(),
        frame.loc[dates.dt.year.eq(year)].copy(),
    )
    require(len(train) >= (100 if smoke else 50000) and len(target) > 0, "FIT_DATA_INSUFFICIENT")
    require(pd.to_datetime(train.race_date).max().date() < dt.date(year, 1, 1), "FUTURE_TRAINING")
    numeric, categorical = features_for(head)
    columns = numeric + categorical
    require(set(columns) <= set(frame), "FIT_FEATURES_MISSING")
    store = ArtifactStore(output)
    bound = {
        "job": job,
        "registration_sha": identity["registration_sha"],
        "source_contract_sha": CONTRACT_SHA,
        "rows_file_sha": identity["rows_file_sha"],
        "smoke": smoke,
    }
    expected = identity_sha(bound)
    maps, observed = category_maps(train, categorical)
    keep = [
        c
        for c in (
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
        if c in target
    ]
    path = store.path("manifest.json")
    if path.exists():
        manifest = store.read_json(path)
        require(manifest["fit_identity"] == expected, "CACHED_FIT_IDENTITY_DIFFERS")
        require(
            manifest.get("manifest_sha")
            == identity_sha({k: v for k, v in manifest.items() if k != "manifest_sha"}),
            "CACHED_MANIFEST_CHANGED",
        )
        require(
            manifest.get("head") == head
            and manifest.get("year") == year
            and manifest.get("seed") == seed
            and manifest.get("job") == job
            and manifest.get("numeric") == numeric
            and manifest.get("categorical") == categorical
            and manifest.get("features") == columns
            and manifest.get("cat_maps") == maps
            and manifest.get("observed_categories") == observed
            and manifest.get("params") == {**FIXED_PARAMS, "seed": seed}
            and manifest.get("runtime") == runtime()
            and manifest.get("rounds") == ROUNDS
            and manifest.get("training_cutoff") == f"{year - 1}-12-31",
            "CACHED_MODEL_CONTRACT_DIFFERS",
        )
        require(
            file_sha(store.path("feature_spec.json")) == manifest["feature_spec_sha"],
            "CACHED_FEATURE_SPEC_CHANGED",
        )
        raw = store.read_bytes("model.txt", expected_sha=manifest["model_sha"])
        prediction = store.read_parquet("predictions.parquet")
        require(
            file_sha(store.path("predictions.parquet")) == manifest["prediction_file_sha"],
            "CACHED_PREDICTIONS_CHANGED",
        )
        booster = lgb.Booster(model_str=raw.decode())
        require(
            prediction[keep].reset_index(drop=True).equals(target[keep].reset_index(drop=True)),
            "CACHED_PREDICTION_FIELDS_DIFFER",
        )
        require(
            booster.feature_name() == columns
            and booster.current_iteration() == manifest["actual_iterations"],
            "CACHED_NATIVE_PROFILE_DIFFERS",
        )
        got = booster.predict(design_matrix(target, manifest), num_threads=1)
        require(
            np.allclose(got, prediction.p_raw, atol=1e-12, rtol=0), "CACHED_NATIVE_PARITY_FAILED"
        )
        return {"reused": True, "manifest_sha": file_sha(path), "model_sha": manifest["model_sha"]}
    require(not any(store.root.iterdir()), "INCOMPLETE_FIT_OUTPUT")
    manifest = {
        "schema_version": "source-exclusive180-model-v1",
        "fit_identity": expected,
        "job": job,
        "head": head,
        "year": year,
        "seed": seed,
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "registration_sha": identity["registration_sha"],
        "numeric": numeric,
        "categorical": categorical,
        "features": columns,
        "cat_maps": maps,
        "observed_categories": observed,
        "runtime": runtime(),
        "training_cutoff": f"{year - 1}-12-31",
        "training_rows": len(train),
        "target_rows": len(target),
        "smoke": smoke,
        "params": {**FIXED_PARAMS, "seed": seed},
    }
    if head.startswith("win"):
        labels = train.won.to_numpy(float)
    else:
        cutoff = 2 if head == "top2" else 3
        labels = (train.result_status.eq("finished") & train.finish_order.le(cutoff)).to_numpy(
            float
        )
    started = time.monotonic()
    x, xt = design_matrix(train, manifest), design_matrix(target, manifest)
    dataset = lgb.Dataset(
        x,
        label=labels,
        feature_name=columns,
        categorical_feature=list(range(len(numeric), len(columns))),
        free_raw_data=True,
    )
    booster = lgb.train(manifest["params"], dataset, num_boost_round=ROUNDS)
    values = np.asarray(booster.predict(xt, num_threads=1), float)
    require(
        np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
        "INVALID_NATIVE_PROBABILITY",
    )
    raw = booster.model_to_string().encode()
    store.write_bytes("model.txt", raw)
    again = lgb.Booster(model_str=raw.decode()).predict(xt, num_threads=1)
    require(np.allclose(values, again, atol=1e-12, rtol=0), "SAVED_NATIVE_PARITY_FAILED")
    prediction = target[keep].copy()
    prediction["p_raw"] = values
    prediction["seed"] = seed
    store.write_parquet("predictions.parquet", prediction)
    manifest.update(
        model_sha=hashlib.sha256(raw).hexdigest(),
        rounds=ROUNDS,
        actual_iterations=booster.current_iteration(),
        prediction_file_sha=file_sha(store.path("predictions.parquet")),
        elapsed_seconds=time.monotonic() - started,
        native_roundtrip_max_abs_diff=float(np.max(np.abs(values - again))),
    )
    spec = {
        "features": columns,
        "cat_maps": maps,
        "head": head,
        "year": year,
        "seed": seed,
        "training_cutoff": manifest["training_cutoff"],
        "source_contract_sha": CONTRACT_SHA,
    }
    store.write_json("feature_spec.json", spec)
    manifest["feature_spec_sha"] = file_sha(store.path("feature_spec.json"))
    manifest["manifest_sha"] = identity_sha(manifest)
    store.write_json("manifest.json", manifest)
    return {
        "reused": False,
        "model_sha": manifest["model_sha"],
        "manifest_sha": file_sha(path),
        "elapsed_seconds": manifest["elapsed_seconds"],
    }


def execute_job(registration_path, index):
    reg = validate_registration(registration_path)
    require(type(index) is int and 0 <= index < len(reg["jobs"]), "JOB_INDEX_INVALID")
    job = reg["jobs"][index]
    root = Path(reg["artifact_root"])
    store = ArtifactStore(root)
    key = job_id(job)
    complete = store.path(f"completed/{key}.json")
    if complete.exists():
        done = store.read_json(complete)
        require(
            done["registration_sha"] == reg["registration_sha"]
            and done["job"] == job
            and done.get("status") == "COMPLETED"
            and done.get("receipt_sha")
            == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"}),
            "COMPLETED_JOB_IDENTITY_DIFFERS",
        )
        output = Path(done["output"])
        require(
            len(output.parts) == 3
            and output.parts[0] == "attempts"
            and output.parts[1].isdigit()
            and output.parts[2] == "fit"
            and not output.is_absolute()
            and ".." not in output.parts
            and set(done["files"]) == {str(output / name) for name in FIT_FILES},
            "COMPLETED_JOB_FILES_INVALID",
        )
        for name, digest in done["files"].items():
            require(file_sha(root / name) == digest, "COMPLETED_JOB_CHANGED")
        return done
    with store.path("attempts.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        starts = list(store.path("attempts").glob("*/start.json"))
        active = 0
        reserved = 0.0
        for prior in starts:
            if prior.parent.joinpath("end.json").exists():
                continue
            record = read(prior)
            require(record["job"] != job, "TRAINING_JOB_ALREADY_ACTIVE")
            try:
                os.kill(record["pid"], 0)
            except ProcessLookupError:
                raise ValueError("UNACCOUNTED_PREVIOUS_ATTEMPT") from None
            active += 1
            reserved += reg["limits"]["max_fit_seconds"]
        require(active < reg["limits"]["max_workers"], "TRAINING_CONCURRENCY_EXHAUSTED")
        require(
            len(starts) + reg["limits"]["smoke_reserved_starts"] < reg["limits"]["max_starts"],
            "TRAINING_START_BUDGET_EXHAUSTED",
        )
        used = sum(
            read(p).get("elapsed_seconds", 0) for p in store.path("attempts").glob("*/end.json")
        )
        require(
            used
            + reserved
            + reg["limits"]["max_fit_seconds"]
            + reg["limits"]["smoke_reserved_seconds"]
            <= reg["limits"]["worker_seconds"],
            "TRAINING_TIME_BUDGET_EXHAUSTED",
        )
        ordinal = len(starts) + 1
        prefix = f"attempts/{ordinal:06d}"
        store.write_json(
            prefix + "/start.json",
            {
                "job": job,
                "registration_sha": reg["registration_sha"],
                "pid": os.getpid(),
                "started_at": dt.datetime.now(dt.UTC),
            },
        )
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    start = time.monotonic()
    try:
        frame = pd.read_parquet(reg["rows_path"])
        result = fit_one(frame, job=job, identity=reg, output=root / prefix / "fit")
        files = {
            str(p.relative_to(root)): file_sha(p)
            for p in (root / prefix / "fit").iterdir()
            if p.is_file()
        }
        done = {
            "status": "COMPLETED",
            "job": job,
            "registration_sha": reg["registration_sha"],
            "output": prefix + "/fit",
            "files": files,
            **result,
        }
        done["receipt_sha"] = identity_sha(done)
        store.write_json(
            prefix + "/end.json",
            {
                "status": "COMPLETED",
                "elapsed_seconds": time.monotonic() - start,
                "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            },
        )
        store.write_json(f"completed/{key}.json", done)
        return done
    except Exception as error:
        store.write_json(
            prefix + "/end.json",
            {
                "status": "FAILED",
                "error_type": type(error).__name__,
                "elapsed_seconds": time.monotonic() - start,
            },
        )
        raise


def _run_locked(registration_path):
    reg = validate_registration(registration_path)
    root = Path(reg["artifact_root"])
    root.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    running, running_lock = set(), threading.Lock()

    def launch(index):
        if stop.is_set():
            return None
        path = root / f"job-{index:03d}.log"
        with path.open("ab") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    MODULE,
                    "fit",
                    "--registration",
                    str(registration_path),
                    "--index",
                    str(index),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            with running_lock:
                running.add(process.pid)
            start = time.monotonic()
            try:
                while True:
                    if time.monotonic() - start > reg["limits"]["max_fit_seconds"]:
                        raise ValueError("FIT_TIMEOUT")
                    with running_lock:
                        pids = sorted(running)
                    usage = subprocess.run(
                        ["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if usage.returncode not in (0, 1):
                        raise ValueError("RSS_MONITOR_UNAVAILABLE")
                    if (
                        sum(int(value) * 1024 for value in usage.stdout.split())
                        > reg["limits"]["max_rss_bytes"]
                    ):
                        raise ValueError("TRAINING_RSS_LIMIT_EXCEEDED")
                    try:
                        code = process.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except Exception as error:
                stop.set()
                process.kill()
                process.wait()
                for prior in (root / "attempts").glob("*/start.json"):
                    if (
                        read(prior)["pid"] == process.pid
                        and not prior.parent.joinpath("end.json").exists()
                    ):
                        ArtifactStore(root).write_json(
                            prior.parent / "end.json",
                            {
                                "status": "CRASHED",
                                "reason": str(error)
                                if isinstance(error, ValueError)
                                else "SUPERVISOR_FAILED",
                                "elapsed_seconds": time.monotonic() - start,
                            },
                        )
                raise ValueError("TRAINING_JOB_INTERRUPTED") from error
            finally:
                with running_lock:
                    running.discard(process.pid)
        if code != 0:
            stop.set()
            raise ValueError("TRAINING_JOB_FAILED")
        return index

    with ThreadPoolExecutor(max_workers=reg["limits"]["max_workers"]) as pool:
        futures = [pool.submit(launch, i) for i in range(len(reg["jobs"]))]
        for future in as_completed(futures):
            index = future.result()
            if index is None:
                continue
            print(json.dumps({"completed_index": index, "job": reg["jobs"][index]}), flush=True)
    ArtifactStore(root).write_json(
        "complete.json",
        {
            "status": "TRAINING_COMPLETE",
            "jobs": len(reg["jobs"]),
            "registration_sha": reg["registration_sha"],
        },
    )


def run(registration_path):
    reg = validate_registration(registration_path)
    store = ArtifactStore(reg["artifact_root"])
    with store.path("controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("TRAINING_CONTROLLER_ALREADY_ACTIVE") from None
        _run_locked(registration_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "run"))
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--index", type=int)
    args = parser.parse_args(argv)
    if args.action == "fit":
        execute_job(args.registration, args.index)
    else:
        run(args.registration)


if __name__ == "__main__":
    main()
