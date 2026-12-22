"""197: checks for a candidate that proceeds to confirm/final — native replay and an independent NLL.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.verify --arm S --stage screen

Uses none of the 181/185 metric functions and not the objective module's softmax.
"""

from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import category_maps, design_matrix

from . import common as C
from . import evaluate as E
from .fit import load, out_dir, schema


def _softmax_by_race(scores, race_ids):
    frame = pd.DataFrame({"race_id": race_ids, "s": scores})
    shifted = frame.s - frame.groupby("race_id").s.transform("max")
    expo = np.exp(shifted)
    return (expo / expo.groupby(frame.race_id).transform("sum")).to_numpy(float)


def replay(arm, years, seeds):
    frame = load(arm)
    numeric, categorical = schema(arm)
    year_of = pd.to_datetime(frame.race_date).dt.year
    worst = 0.0
    for year in years:
        train, target = frame.loc[year_of.between(2007, year - 1)], frame.loc[year_of.eq(year)]
        maps, observed = category_maps(train, categorical)
        manifest = {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": observed}
        matrix = design_matrix(target, manifest)
        for seed in range(1, seeds + 1):
            directory = out_dir(arm, year, seed)
            saved = pd.read_parquet(directory / "predictions.parquet")
            C.require(saved[C.KEYS].reset_index(drop=True).equals(target[C.KEYS].reset_index(drop=True)), "REPLAY_KEYS_DIFFER")
            booster = lgb.Booster(model_file=str(directory / "model.txt"))
            again = _softmax_by_race(booster.predict(matrix, raw_score=True, num_threads=1), target.race_id.to_numpy())
            worst = max(worst, float(np.abs(again - saved.p_raw.to_numpy(float)).max()))
    return worst


def independent_nll(arm, years, seeds):
    """Mean over races of -log(p_winner / sum_race p) of the seed-mean 50/50 blend; candidate and control."""
    out = {}
    for label in ("candidate", "control"):
        losses = []
        for year in years:
            total = None
            for seed in range(1, seeds + 1):
                if label == "candidate":
                    a = E.native112(year, seed).set_index(C.KEYS).p_raw
                    b = pd.read_parquet(out_dir(arm, year, seed) / "predictions.parquet").set_index(C.KEYS)
                    p = 0.5 * a.reindex(b.index) + 0.5 * b.p_raw
                    meta = b
                else:
                    meta = E.control(year, seed).set_index(C.KEYS)
                    p = meta.p_raw
                total = p if total is None else total + p.reindex(total.index)
            mean = (total / seeds).rename("p").reset_index()
            mean["won"] = meta.won.reindex(pd.MultiIndex.from_frame(mean[C.KEYS])).to_numpy()
            share = mean.p / mean.groupby("race_id").p.transform("sum")
            losses.append(-np.log(np.clip(share[mean.won.astype(bool)], 1e-15, 1 - 1e-15)))
        out[label] = float(pd.concat(losses).mean())
    out["delta"] = out["candidate"] - out["control"]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--stage", required=True, choices=list(E.STAGES))
    args = parser.parse_args(argv)
    spec = E.STAGES[args.stage]
    result = {
        "arm": args.arm,
        "stage": args.stage,
        "native_replay_max_abs_diff": replay(args.arm, spec["years"], spec["seeds"]),
        "independent_nll": independent_nll(args.arm, spec["years"], spec["seeds"]),
    }
    (C.ART / "evaluation").mkdir(parents=True, exist_ok=True)
    (C.ART / f"evaluation/verify-{args.stage}-{args.arm}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
