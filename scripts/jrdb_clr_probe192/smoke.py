"""One explicitly charged synthetic fit verifies 150/300/600 native checkpoints."""
from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import runner as R


def run(registration_path, review_path):
    reg = R.validate_registration(registration_path)
    review = R.sealed(R.read(review_path), "review_sha")
    R.require(review["status"] == "PASS" and review["registration_sha"] == reg["registration_sha"]
              and review["dataset_manifest_file_sha"] == reg["dataset_manifest_file_sha"],
              "INDEPENDENT_PREFIT_REVIEW_REQUIRED")
    out = Path(reg["artifact_root"]).parent / "smoke"
    store = ArtifactStore(out)
    R.require(not any(store.root.iterdir()), "SYNTHETIC_SMOKE_ALREADY_STARTED")
    start = {"status": "STARTED", "registration_sha": reg["registration_sha"],
             "observed_at": dt.datetime.now(dt.UTC).isoformat(), "synthetic_fit_starts": 1,
             "included_in_reserved_starts": R.SMOKE_RESERVED_STARTS, "automatic_retry": False}
    store.write_json("started.json", start)
    started = time.monotonic()
    try:
        rng = np.random.default_rng(20261117)
        groups = np.repeat(6, 160)
        x = rng.normal(size=(int(groups.sum()), 2))
        winner = rng.integers(0, 6, size=len(groups))
        labels = np.zeros(len(x))
        labels[np.arange(len(groups)) * 6 + winner] = 1
        target = pd.DataFrame({"race_id": np.repeat([f"2020{i:08d}" for i in range(len(groups))], groups)})
        # A small generated-data profile, explicitly separate from all research recipes.
        params = {**R.FIXED_PARAMS, "num_leaves": 7, "min_data_in_leaf": 8,
                  "lambda_l2": .1, "boost_from_average": False, "metric": "None",
                  "objective": R.O.conditional_objective(groups, labels), "seed": 1}
        booster = lgb.train(params, lgb.Dataset(x, label=labels), num_boost_round=600)
        R.require(booster.current_iteration() == 600, "SMOKE_EXACT600_ROUNDS_REQUIRED")
        store.write_bytes("model.txt", booster.model_to_string().encode())
        restored = lgb.Booster(model_file=str(store.path("model.txt")))
        differences = {}
        for rounds in R.ROUND_CHOICES:
            a = R.native_predict(booster, x, target, "RND146", num_iteration=rounds)
            b = R.native_predict(restored, x, target, "RND146", num_iteration=rounds)
            prefix_path = store.write_bytes(f"prefix{rounds}.txt", booster.model_to_string(num_iteration=rounds).encode())
            prefix = lgb.Booster(model_file=str(prefix_path))
            c = R.native_predict(prefix, x, target, "RND146")
            delta = float(max(np.max(np.abs(a - b)), np.max(np.abs(a - c))))
            R.require(delta <= 1e-12 and np.isfinite(a).all()
                      and np.allclose(pd.Series(a).groupby(target.race_id).sum(), 1., atol=1e-12),
                      "SMOKE_PREFIX_NATIVE_DIFFERS")
            R.require(prefix.current_iteration() == rounds, "SMOKE_PREFIX_ROUNDS_DIFFER")
            differences[str(rounds)] = delta
        elapsed = time.monotonic() - started
        R.require(elapsed <= R.SMOKE_RESERVED_SECONDS, "SMOKE_RESERVED_SECONDS_EXCEEDED")
        value = {"status": "SYNTHETIC_PREFIX_SMOKE_PASS", "registration_sha": reg["registration_sha"],
                 "synthetic_fit_starts": 1, "fit_profile": "generated960rows2numeric7leaves_minleaf8_L2point1",
                 "charged_within_reserved_starts": 6, "elapsed_seconds": elapsed,
                 "prefix_rounds": list(R.ROUND_CHOICES), "native_max_abs_diff": differences,
                 "real_JRDB_fits": 0, "HTTP": 0, "database_connections": 0,
                 "model_files": {str(p): R.file_sha(p) for p in out.glob("*.txt")}}
        value["smoke_sha"] = R.identity_sha(value)
        store.write_json("complete.json", value)
        return value
    except Exception as error:
        store.write_json("failed.json", {"status": "STOPPED_REQUIRES_REVIEW", "error_type": type(error).__name__,
                                          "synthetic_fit_starts": 1, "elapsed_seconds": time.monotonic() - started,
                                          "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.registration, args.review))


if __name__ == "__main__":
    main()
