"""197 cycle 3: native replay of the binary parents and an independent NLL of the D1 blend.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.verify3 --stage confirm

Paths checked: binary = native sigmoid probability; conditional = saved per-seed race-softmax
(replayed by verify.py); blend per seed, then seed mean; NLL on the race-normalised mean.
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
from . import fit_binary as FB
from .fit import load, out_dir

ARM = "BIN_S+K"


def replay(years, seeds):
    frame = load(FB.conditional_name(ARM))
    numeric, categorical = FB.schema(ARM)
    year_of = pd.to_datetime(frame.race_date).dt.year
    worst = 0.0
    for year in years:
        train, target = frame.loc[year_of.between(2007, year - 1)], frame.loc[year_of.eq(year)]
        maps, observed = category_maps(train, categorical)
        matrix = design_matrix(target, {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": observed})
        for seed in range(1, seeds + 1):
            saved = pd.read_parquet(out_dir(ARM, year, seed) / "predictions.parquet")
            C.require(saved[C.KEYS].reset_index(drop=True).equals(target[C.KEYS].reset_index(drop=True)), "REPLAY_KEYS_DIFFER")
            sealed = json.loads((out_dir(ARM, year, seed) / "manifest.json").read_text())
            C.require(sealed["cat_maps"] == json.loads(json.dumps(maps)), "REPLAY_DICTIONARY_DIFFERS")
            again = lgb.Booster(model_file=str(out_dir(ARM, year, seed) / "model.txt")).predict(matrix, num_threads=1)
            worst = max(worst, float(np.abs(np.asarray(again, float) - saved.p_raw.to_numpy(float)).max()))
    return worst


def _nll(mean_p, won):
    frame = mean_p.rename("p").reset_index()
    frame["won"] = won.reindex(pd.MultiIndex.from_frame(frame[C.KEYS])).to_numpy()
    share = frame.p / frame.groupby("race_id").p.transform("sum")
    return -np.log(np.clip(share[frame.won.astype(bool)], 1e-15, 1 - 1e-15))


def independent(years, seeds):
    losses = {"D1": [], "S+K": [], "control": []}
    for year in years:
        total = {k: None for k in losses}
        for seed in range(1, seeds + 1):
            cond = pd.read_parquet(out_dir("S+K", year, seed) / "predictions.parquet").set_index(C.KEYS)
            new_bin = pd.read_parquet(out_dir(ARM, year, seed) / "predictions.parquet").set_index(C.KEYS).p_raw.reindex(cond.index)
            old_bin = E.native112(year, seed).set_index(C.KEYS).p_raw.reindex(cond.index)
            parts = {
                "D1": 0.5 * new_bin + 0.5 * cond.p_raw,
                "S+K": 0.5 * old_bin + 0.5 * cond.p_raw,
                "control": E.control(year, seed).set_index(C.KEYS).p_raw.reindex(cond.index),
            }
            for k, v in parts.items():
                total[k] = v if total[k] is None else total[k] + v
        for k in losses:
            losses[k].append(_nll(total[k] / seeds, cond.won))
    mean = {k: float(pd.concat(v).mean()) for k, v in losses.items()}
    return {**mean, "D1_minus_control": mean["D1"] - mean["control"], "D1_minus_S+K": mean["D1"] - mean["S+K"]}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=list(E.STAGES))
    args = parser.parse_args(argv)
    spec = E.STAGES[args.stage]
    result = {
        "stage": args.stage,
        "binary_native_replay_max_abs_diff": replay(spec["years"], spec["seeds"]),
        "independent_nll": independent(spec["years"], spec["seeds"]),
    }
    (C.ART / f"evaluation/verify3-{args.stage}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
