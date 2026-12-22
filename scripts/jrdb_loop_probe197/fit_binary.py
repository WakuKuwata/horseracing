"""197 cycle 3: binary parents with the production 112-column recipe (182 C112) plus extra groups.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.fit_binary --arm BIN_S+K --jobs 2021:1,2021:2

``BIN_0`` has no extra columns and must reproduce the saved C112 predictions. The sealed
conditional harness (fit.py) is imported, never modified.
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix

from scripts.jrdb_clr_probe192 import runner as R192

from . import common as C
from . import groups as G
from .fit import KEEP, MAX_FIT_SECONDS, ROUNDS, ledger, load, out_dir

PREFIX = "BIN_"


def conditional_name(arm):
    """Name understood by the sealed loader for the same groups (``CLR0`` = none)."""
    C.require(arm.startswith(PREFIX), "BINARY_ARM_NAME")
    rest = arm[len(PREFIX) :]
    return "CLR0" if rest == "0" else rest


def groups_of(arm):
    name = conditional_name(arm)
    return [] if name == "CLR0" else name.split("+")


def schema(arm):
    numeric, categorical = list(R192.BASELINE_NUM), list(R192.BASELINE_CAT)  # the 112 columns, C112 order
    for group in groups_of(arm):
        spec = G.GROUPS[group]
        C.require(not spec.get("drop"), "DROP_GROUP_NOT_SUPPORTED_FOR_BINARY")
        numeric += list(spec["numeric"])
        categorical += list(spec["categorical"])
    C.require(len(set(numeric + categorical)) == len(numeric + categorical), "FEATURE_DUPLICATED")
    return numeric, categorical


def fit_one(frame, arm, year, seed):
    output = out_dir(arm, year, seed)
    started = time.monotonic()
    numeric, categorical = schema(arm)
    years = pd.to_datetime(frame.race_date).dt.year
    train, target = frame.loc[years.between(2007, year - 1)], frame.loc[years.eq(year)]
    C.require(len(train) >= 50000 and len(target) > 0, "FIT_DATA_INSUFFICIENT")
    C.require(pd.to_datetime(train.race_date).max().year < year, "FUTURE_TRAINING")
    maps, observed = category_maps(train, categorical)
    manifest = {
        "numeric": numeric,
        "categorical": categorical,
        "features": numeric + categorical,
        "cat_maps": maps,
        "observed_categories": observed,
    }
    x, xt = design_matrix(train, manifest), design_matrix(target, manifest)
    dataset = lgb.Dataset(
        x,
        label=train.won.to_numpy(float),
        feature_name=manifest["features"],
        categorical_feature=list(range(len(numeric), len(manifest["features"]))),
        free_raw_data=True,
    )
    params = {**FIXED_PARAMS, "seed": seed}  # exactly the C112 recipe; nothing from the conditional parent
    booster = lgb.train(params, dataset, num_boost_round=ROUNDS)
    C.require(booster.current_iteration() == ROUNDS, "ACTUAL_ROUNDS_DIFFER")
    p = np.asarray(booster.predict(xt, num_threads=1), dtype=float)  # native sigmoid probability
    C.require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "INVALID_PREDICTION")
    again = np.asarray(lgb.Booster(model_str=booster.model_to_string()).predict(xt, num_threads=1), dtype=float)
    C.require(np.allclose(p, again, atol=1e-12, rtol=0), "NATIVE_SAVE_REPLAY_FAILED")
    prediction = target[KEEP].copy()
    prediction["p_raw"] = p
    prediction["seed"] = seed
    elapsed = time.monotonic() - started
    C.require(elapsed <= MAX_FIT_SECONDS, "FIT_TIME_LIMIT")
    output.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(output / "model.txt"))
    gain = dict(zip(booster.feature_name(), map(float, booster.feature_importance("gain")), strict=True))
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "arm": arm, "objective": "binary", "year": year, "seed": seed, "rounds": ROUNDS,
                "features": manifest["features"], "n_numeric": len(numeric),
                "train_rows": len(train), "target_rows": len(target), "elapsed_seconds": elapsed, "gain": gain,
                "params": params, "cat_maps": maps, "observed_categories": observed,
                "lightgbm": lgb.__version__,
                "train_keys_sha": R192.ordered_keys_sha(train), "target_keys_sha": R192.ordered_keys_sha(target),
            },
            ensure_ascii=False,
        )
    )
    prediction.to_parquet(output / "predictions.parquet", index=False)
    return elapsed


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--jobs", required=True, help="comma separated year:seed")
    args = parser.parse_args(argv)
    jobs = [tuple(map(int, j.split(":"))) for j in args.jobs.split(",")]
    frame = load(conditional_name(args.arm))
    for year, seed in jobs:
        job = {"arm": args.arm, "year": year, "seed": seed}
        if (out_dir(args.arm, year, seed) / "predictions.parquet").exists():
            continue
        ledger("start", **job)
        try:
            elapsed = fit_one(frame, args.arm, year, seed)
        except Exception as error:  # noqa: BLE001 - recorded, then re-raised
            ledger("failed", **job, error=repr(error))
            raise
        ledger("done", **job, elapsed=elapsed)
        print(json.dumps({**job, "elapsed": elapsed}), flush=True)


if __name__ == "__main__":
    main()
