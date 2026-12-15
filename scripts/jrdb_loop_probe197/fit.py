"""197: fit conditional-logit parents with the production CLR recipe plus extra feature groups.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.fit --arm S --jobs 2021:1,2021:2

Arm names: ``CLR0`` (no extra columns; must reproduce the saved CLR parent) or groups joined by
``+`` (``S``, ``K``, ``B``, ``S+B`` ...). Research only: no DB, no HTTP, no production mutation.
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix
from horseracing_training.source_exclusive180.runner import _eligible

from scripts.jrdb_clr_probe192 import runner as R192
from scripts.jrdb_race_probe190 import objective as O

from . import common as C
from . import groups as G

ROUNDS = 300
KEEP = list(R192.KEEP)
MAX_FIT_SECONDS = 600


def arm_groups(arm):
    return [] if arm == "CLR0" else arm.split("+")


def schema(arm):
    numeric = list(R192.BASELINE_NUM) + list(R192.P_NUM) + list(R192.R_NUM)
    categorical = list(R192.BASELINE_CAT)
    for group in arm_groups(arm):
        spec = G.GROUPS[group]
        numeric += list(spec["numeric"])
        categorical += list(spec["categorical"])
        for name in spec.get("drop", ()):
            C.require(name in numeric + categorical, "DROP_COLUMN_ABSENT")
            numeric = [n for n in numeric if n != name]
            categorical = [c for c in categorical if c != name]
    C.require(len(set(numeric + categorical)) == len(numeric + categorical), "FEATURE_DUPLICATED")
    return numeric, categorical


def out_dir(arm, year, seed):
    return C.ART / f"fits/{arm}/year={year}/seed={seed}"


def load(arm):
    frame = pd.read_parquet(C.BASE_ROWS)
    keys = frame[C.KEYS].copy()
    for group in arm_groups(arm):
        spec = G.GROUPS[group]
        if spec["file"] is None:
            continue
        extra = pd.read_parquet(C.ART / "features" / spec["file"], columns=C.KEYS + list(spec["numeric"]))
        frame = frame.merge(extra, on=C.KEYS, how="left", validate="one_to_one")
        C.require(frame[C.KEYS].equals(keys), "FEATURE_JOIN_CHANGED_ROWS")
    return _eligible(frame)


def fit_one(frame, arm, year, seed):
    output = out_dir(arm, year, seed)
    if (output / "predictions.parquet").exists():
        return None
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
    labels = train.won.to_numpy(float)
    dataset = lgb.Dataset(
        x,
        label=labels,
        feature_name=manifest["features"],
        categorical_feature=list(range(len(numeric), len(manifest["features"]))),
        free_raw_data=True,
    )
    params = {
        **FIXED_PARAMS,
        "metric": "None",
        "boost_from_average": False,
        "seed": seed,
        "objective": O.conditional_objective(O.sizes_from_ids(train.race_id.to_numpy()), labels),
    }
    booster = lgb.train(params, dataset, num_boost_round=ROUNDS)
    C.require(booster.current_iteration() == ROUNDS, "ACTUAL_ROUNDS_DIFFER")
    scores = booster.predict(xt, raw_score=True, num_threads=1)
    p = O.probabilities(scores, O.sizes_from_ids(target.race_id.to_numpy()))
    C.require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "INVALID_PREDICTION")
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
                "arm": arm, "year": year, "seed": seed, "rounds": ROUNDS,
                "features": manifest["features"], "n_numeric": len(numeric),
                "train_rows": len(train), "target_rows": len(target),
                "elapsed_seconds": elapsed, "gain": gain,
            },
            ensure_ascii=False,
        )
    )
    prediction.to_parquet(output / "predictions.parquet", index=False)  # written last = completion marker
    return elapsed


def ledger(event, **facts):
    """Append-only record of every fit start / end / failure (O_APPEND keeps short lines atomic)."""
    line = json.dumps({"event": event, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **facts}, ensure_ascii=False)
    with (C.ART / "ledger.jsonl").open("a") as stream:
        stream.write(line + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--jobs", required=True, help="comma separated year:seed")
    args = parser.parse_args(argv)
    jobs = [tuple(map(int, j.split(":"))) for j in args.jobs.split(",")]
    frame = load(args.arm)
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
