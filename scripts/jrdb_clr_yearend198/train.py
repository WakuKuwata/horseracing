"""Complete the 2025 year-end FULL_SMALL ensemble using the original 195 recipe."""

import argparse
import datetime as dt
import fcntl
import hashlib
from pathlib import Path
import tempfile
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.jrdb_clr_confirm196 import common as C

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-yearend198"
PRIOR = ROOT / "artifacts/jrdb-clr-confirm196/training/registration.json"
FOLD = "h1_2026"
CUTOFF = "2025-12-31"
SEEDS = tuple(range(4, 16))
RECIPE = C.RECIPE


def read_sources():
    prior = C.validate_registration(PRIOR)
    old = C.sealed(C.read(C.OLD_REG), "registration_sha")
    C.require(prior["parent_registration"] == C.descriptor(C.OLD_REG), "195_REGISTRATION_CHANGED")
    C.require(old["dataset"]["FULL_SMALL"]["file_sha"] == prior["dataset"]["file_sha"]
              and old["recipes"]["FULL_SMALL"] == RECIPE, "TRAINING_SOURCE_CHANGED")
    C.production_matches(prior)
    return prior, old


def job(seed):
    return {"config": "FULL_SMALL", "fold": FOLD, "seed": seed}


def prepare(prior, old):
    train, target, numeric, categorical, _ = C.OLD.fit_inputs(old, job(1))
    C.require(list(C.NUMERIC) == numeric and list(C.CATEGORICAL) == categorical
              and len(train) == 857267 and pd.to_datetime(train.race_date).max() <= pd.Timestamp(CUTOFF),
              "195_YEAR_END_TRAINING_SCOPE_CHANGED")
    maps, observed = C.category_maps(train, categorical)
    inputs = {
        "train_from": "2007-01-01", "training_cutoff": CUTOFF,
        "target_start": old["folds"][FOLD]["target_start"], "target_end": old["folds"][FOLD]["target_end"],
        "numeric": numeric, "categorical": categorical, "features": numeric + categorical,
        "cat_maps": maps, "observed_categories": observed, "recipe": RECIPE,
        "runtime": C.runtime(), "rows_file_sha": prior["dataset"]["file_sha"],
        "rounds": C.ROUNDS, "checkpoint_rounds": [C.ROUNDS], "objective_profile": C.O.PROFILE,
        "training_rows": len(train), "target_rows": len(target),
        "train_keys_sha": C.keys_sha(train), "target_keys_sha": C.keys_sha(target),
        "training_weights": C.uniform_profile(train, CUTOFF),
        "training_group_profile": C.O.group_profile(train), "target_group_profile": C.O.group_profile(target),
    }
    x = C.design_matrix(train, inputs)
    xt = C.design_matrix(target, inputs)
    sizes = C.O.sizes_from_ids(train.race_id.to_numpy())
    validation_sizes = C.O.sizes_from_ids(target.race_id.to_numpy())
    labels = train.won.to_numpy(float)
    reused = []
    for seed in range(1, 4):
        receipt = C.OLD.completed_job(old, job(seed), replay=False)
        C.require(receipt is not None, "195_YEAR_END_MODEL_NOT_COMPLETED")
        reference = Path(old["artifact_root"]) / receipt["output"]
        manifest = C.sealed(C.read(reference / "manifest.json"), "manifest_sha")
        C.require(all(manifest[k] == v for k, v in inputs.items())
                  and manifest["params"] == {**RECIPE["params"], "seed": seed}
                  and manifest["actual_iterations"] == C.ROUNDS, "195_YEAR_END_EQUIVALENCE_FAILED")
        native = lgb.Booster(model_file=str(reference / "model.txt"))
        restored = C.O.probabilities(native.predict(xt, raw_score=True, num_threads=1), validation_sizes)
        saved = pd.read_parquet(reference / "predictions.parquet")
        C.require(saved[list(C.KEEP)].reset_index(drop=True).equals(target[list(C.KEEP)].reset_index(drop=True))
                  and saved.seed.eq(seed).all(), "195_VALIDATION_KEYS_CHANGED")
        error = float(np.max(np.abs(restored - saved.p_raw.to_numpy(float))))
        C.require(error <= 1e-12, "195_YEAR_END_REPLAY_FAILED")
        reused.append({"seed": seed, "model": C.descriptor(reference / "model.txt"),
                       "manifest": C.descriptor(reference / "manifest.json"),
                       "receipt_sha": receipt["receipt_sha"], "validation_max_absolute_error": error})
    matrix = {"shape": list(x.shape), "dtype": str(x.dtype),
              "file_order_sha256": hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()}
    return inputs, reused, matrix, x, xt, labels, sizes, validation_sizes


def fit(base, reg_sha, inputs, arrays, seed):
    output = base / "fits" / f"seed={seed}"
    if output.exists():
        manifest = C.sealed(C.read(output / "manifest.json"), "manifest_sha")
        C.require(manifest["registration_file_sha"] == reg_sha and manifest["job"] == job(seed)
                  and manifest["model_sha"] == C.sha(output / "model.txt"), "COMPLETED_FIT_CHANGED")
        return manifest
    x, xt, labels, sizes, validation_sizes = arrays
    start = time.monotonic()
    params = {**RECIPE["params"], "seed": seed}
    data = lgb.Dataset(x, label=labels, feature_name=inputs["features"],
                       categorical_feature=list(range(len(C.NUMERIC), len(C.FEATURES))))
    trained = lgb.train({**params, "objective": C.O.conditional_objective(sizes, labels)},
                        data, num_boost_round=C.ROUNDS)
    model_bytes = trained.model_to_string(num_iteration=C.ROUNDS).encode()
    native = lgb.Booster(model_str=model_bytes.decode())
    C.require(native.current_iteration() == trained.current_iteration() == C.ROUNDS
              and native.feature_name() == inputs["features"], "NEW_MODEL_PROFILE_CHANGED")
    before = C.O.probabilities(trained.predict(xt, raw_score=True, num_threads=1), validation_sizes)
    after = C.O.probabilities(native.predict(xt, raw_score=True, num_threads=1), validation_sizes)
    error = float(np.max(np.abs(before - after)))
    C.require(error <= 1e-12, "NEW_MODEL_ROUNDTRIP_FAILED")
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=output.parent) as directory:
        pending = C.ArtifactStore(Path(directory) / "fit")
        pending.write_bytes("model.txt", model_bytes)
        manifest = C.write_sealed(pending, "manifest.json", {
            **inputs, "schema_version": "jrdb-clr-yearend198-model-v1", "job": job(seed), "seed": seed,
            "registration_file_sha": reg_sha, "params": params, "actual_iterations": native.current_iteration(),
            "model_sha": C.sha(pending.path("model.txt")), "elapsed_seconds": time.monotonic() - start,
            "native_roundtrip_max_abs_diff": error,
        }, "manifest_sha")
        pending.root.rename(output)
    return manifest


def run(check_only=False):
    prior, old = read_sources()
    store = C.ArtifactStore(BASE)
    with store.path("training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs, reused, matrix, *arrays = prepare(prior, old)
        record = {"source195": C.descriptor(C.OLD_REG), "source196": C.descriptor(PRIOR),
                  "trainer": C.descriptor(__file__), "inputs": inputs, "reused": reused, "matrix": matrix,
                  "new_seeds": list(SEEDS), "automatic_adoption": False}
        path = store.path("registration.json")
        if path.exists():
            C.require(C.read(path) == record, "REGISTERED_EXPERIMENT_CHANGED")
        else:
            store.write_json("registration.json", record)
        print(f"Verified reuse of seeds 1–3 on {inputs['training_rows']} identical training rows.", flush=True)
        if check_only:
            return
        reg_sha = C.sha(path)
        output = []
        (BASE / "fits").mkdir(exist_ok=True)
        for seed in SEEDS:
            print(f"Seed {seed} started at {dt.datetime.now(dt.UTC).isoformat()}", flush=True)
            manifest = fit(BASE, reg_sha, inputs, arrays, seed)
            output.append({"seed": seed, "model_sha": manifest["model_sha"],
                           "manifest_file_sha": C.sha(BASE / "fits" / f"seed={seed}" / "manifest.json")})
            print(f"Seed {seed} complete ({manifest['elapsed_seconds']:.1f}s).", flush=True)
        C.production_matches(prior)
        C.write_sealed(store, "training-complete.json", {"status": "COMPLETE", "fits": output,
                       "registration_file_sha": reg_sha}, "complete_sha")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check equivalence without training.")
    run(parser.parse_args().check)
