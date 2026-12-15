"""220: research refits with the 218 place recipe (C3) or the 197 CLR recipe (S+K) plus 220 groups.

    live/.venv/bin/python -m scripts.jrdb_untested220.fit --target place --arm C3+H --years 2019-2023 --seeds 1-3
    live/.venv/bin/python -m scripts.jrdb_untested220.fit --target win --arm SK+B --years 2019-2023 --seeds 1-3

Arms are the baseline name (``C3`` / ``SK``) optionally followed by ``+``-joined 220 groups. The
training code is the 218 / 197 code path unchanged except for the extra columns, so the bare
baseline arm must reproduce the stored 218 / 197 predictions exactly (``verify.py``). Writes only
``artifacts/jrdb-untested220``. No DB, no HTTP, nothing read by production.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix

from scripts.jrdb_loop_probe197 import fit as W197
from scripts.jrdb_race_probe190 import objective as O
from scripts.place_accuracy218 import fit as P218

from . import features as F

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/jrdb-untested220"
KEYS = ["race_id", "horse_id"]
BASELINE = {"place": "C3", "win": "SK"}
HEADS = {"top2": 2, "top3": 3}


def require(value, code):
    if not value:
        raise ValueError(code)


def protocol():
    return json.loads((Path(__file__).parent / "protocol.json").read_text())


def split(target, arm):
    head, *groups = arm.split("+")
    require(head == BASELINE[target], "ARM_BASELINE_UNKNOWN")
    require(all(g in F.GROUPS for g in groups) and len(set(groups)) == len(groups), "ARM_GROUP_UNKNOWN")
    require(list(groups) == sorted(groups, key=list(F.GROUPS).index), "ARM_GROUP_ORDER")
    return groups


def schema(target, arm):
    groups = split(target, arm)
    if target == "place":
        numeric, categorical, _rows, _ = P218.schema("C3")
    else:
        numeric, categorical = W197.schema("S+K")
    numeric = list(numeric) + [c for g in groups for c in F.GROUPS[g]]
    require(len(set(numeric + list(categorical))) == len(numeric) + len(categorical), "FEATURE_DUPLICATED")
    return numeric, list(categorical)


def load(target, arm):
    frame = P218.load("C3") if target == "place" else W197.load("S+K")
    keys = frame[KEYS].copy()
    for group in split(target, arm):
        part = pd.read_parquet(ART / f"features/{group}.parquet", columns=KEYS + list(F.GROUPS[group]))
        frame = frame.merge(part, on=KEYS, how="left", validate="one_to_one")
        require(frame[KEYS].equals(keys), "FEATURE_JOIN_CHANGED_ROWS")
    return frame


def out_path(target, arm, head, year, seed):
    return ART / f"fits/{target}/{arm}/{head}/year={year}/seed={seed}.parquet"


def ledger(event, **facts):
    line = json.dumps({"event": event, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **facts}, ensure_ascii=False)
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / "ledger.jsonl").open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        if event == "start":
            stream.seek(0)
            used = sum(json.loads(row)["event"] == "start" for row in stream if row.strip())
            require(used < protocol()["limits"]["max_fit_starts"], "FIT_BUDGET_EXHAUSTED")
        stream.write(line + "\n")


def _matrices(frame, year, numeric, categorical):
    dates = pd.to_datetime(frame.race_date)
    train, target = frame.loc[dates.dt.year.lt(year)], frame.loc[dates.dt.year.eq(year)]
    require(len(train) >= 50000 and len(target) > 0, "FIT_DATA_INSUFFICIENT")
    require(pd.to_datetime(train.race_date).max().year < year, "FUTURE_TRAINING")
    maps, observed = category_maps(train, categorical)
    columns = numeric + categorical
    manifest = {"numeric": numeric, "categorical": categorical, "features": columns,
                "cat_maps": maps, "observed_categories": observed}
    return train, target, design_matrix(train, manifest), design_matrix(target, manifest), columns


def _write(path, prediction):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    prediction.to_parquet(partial, index=False)
    partial.rename(path)


def fit_place(frame, arm, year, seeds, heads):
    """The 218 ``fit_year`` body (same parameters, rounds, labels, prediction call)."""
    todo = [(h, s) for h in heads for s in seeds if not out_path("place", arm, h, year, s).exists()]
    if not todo:
        return 0
    numeric, categorical = schema("place", arm)
    train, target, x, xt, columns = _matrices(frame, year, numeric, categorical)
    for head, seed in todo:
        started = time.monotonic()
        ledger("start", target="place", arm=arm, head=head, year=year, seed=seed)
        dataset = lgb.Dataset(x, label=P218.labels_of(train, head), feature_name=columns,
                              categorical_feature=list(range(len(numeric), len(columns))), free_raw_data=True)
        booster = lgb.train({**FIXED_PARAMS, "seed": seed}, dataset, num_boost_round=P218.ROUNDS)
        values = np.asarray(booster.predict(xt, num_threads=1), float)
        require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "INVALID_PROBABILITY")
        prediction = target[P218.KEEP].copy()
        prediction["p_raw"] = values
        _write(out_path("place", arm, head, year, seed), prediction)
        ledger("end", target="place", arm=arm, head=head, year=year, seed=seed,
               seconds=round(time.monotonic() - started, 1), features=len(columns))
    return len(todo)


def fit_win(frame, arm, year, seeds):
    """The 197 ``fit_one`` body (conditional-logit objective, same parameters and rounds)."""
    todo = [s for s in seeds if not out_path("win", arm, "win", year, s).exists()]
    if not todo:
        return 0
    numeric, categorical = schema("win", arm)
    train, target, x, xt, columns = _matrices(frame, year, numeric, categorical)
    labels = train.won.to_numpy(float)
    for seed in todo:
        started = time.monotonic()
        ledger("start", target="win", arm=arm, head="win", year=year, seed=seed)
        dataset = lgb.Dataset(x, label=labels, feature_name=columns,
                              categorical_feature=list(range(len(numeric), len(columns))), free_raw_data=True)
        params = {**FIXED_PARAMS, "metric": "None", "boost_from_average": False, "seed": seed,
                  "objective": O.conditional_objective(O.sizes_from_ids(train.race_id.to_numpy()), labels)}
        booster = lgb.train(params, dataset, num_boost_round=W197.ROUNDS)
        require(booster.current_iteration() == W197.ROUNDS, "ACTUAL_ROUNDS_DIFFER")
        scores = booster.predict(xt, raw_score=True, num_threads=1)
        p = O.probabilities(scores, O.sizes_from_ids(target.race_id.to_numpy()))
        require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "INVALID_PREDICTION")
        prediction = target[W197.KEEP].copy()
        prediction["p_raw"] = p
        prediction["seed"] = seed
        _write(out_path("win", arm, "win", year, seed), prediction)
        ledger("end", target="win", arm=arm, head="win", year=year, seed=seed,
               seconds=round(time.monotonic() - started, 1), features=len(columns))
    return len(todo)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, choices=["place", "win"])
    parser.add_argument("--arm", required=True)
    parser.add_argument("--years", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--heads", default="top2,top3")
    args = parser.parse_args(argv)
    years, seeds = P218._span(args.years), P218._span(args.seeds)
    require(all(2019 <= y <= 2026 for y in years) and all(1 <= s <= 15 for s in seeds), "JOB_NOT_ALLOWED")
    frame = load(args.target, args.arm)
    if args.target == "place":
        heads = args.heads.split(",")
        require(set(heads) <= set(HEADS), "HEAD_UNKNOWN")
        done = sum(fit_place(frame, args.arm, y, seeds, heads) for y in years)
    else:
        done = sum(fit_win(frame, args.arm, y, seeds) for y in years)
    print(json.dumps({"target": args.target, "arm": args.arm, "years": years, "seeds": seeds, "fits": done}))


if __name__ == "__main__":
    main()
