"""218: research refits of the place heads (top2 / top3). Reads pinned datasets, writes only its own tree.

    live/.venv/bin/python -m scripts.place_accuracy218.fit --arm BASE --years 2019,2020 --seeds 4-15

``BASE`` is the registered recipe of ``source_exclusive180.runner`` (77 columns, 300 rounds, same
parameters, same eligible rows), so ``BASE`` seed 1..3 must reproduce the registered predictions
(``verify.py``). Other arms change only the feature columns. Nothing here is read by production.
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
from horseracing_training.jrdb_feature_cycle179.model import (
    FIXED_PARAMS,
    category_maps,
    design_matrix,
)
from horseracing_training.source_exclusive180 import runner as R180

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/place-accuracy218"
ROWS100 = ROOT / "artifacts/source-exclusive180/dataset/features100.parquet"
ROWS112 = ROOT / "artifacts/jrdb-clr-probe192/dataset/rows.parquet"
FEATURES197 = ROOT / "artifacts/jrdb-loop-probe197/features"
HEADS = {"top2": 2, "top3": 3}
ROUNDS = R180.ROUNDS
KEYS = ["race_id", "horse_id"]
KEEP = [
    "race_id",
    "horse_id",
    "horse_number",
    "race_date",
    "finish_order",
    "result_status",
    "field_size",
]
ARMS = ("BASE", "C1", "C2", "C3")


def require(value, code):
    if not value:
        raise ValueError(code)


def schema(arm):
    """(numeric, categorical, rows file, extra 197 groups) of one arm."""
    require(arm in ARMS, "ARM_NOT_REGISTERED")
    if arm == "BASE":
        return (*R180.features_for("top2"), ROWS100, ())
    if (
        arm == "C1"
    ):  # + T2 mid-week workouts + M1 stable entry / rest: the win100 recipe
        return (*R180.features_for("win100"), ROWS100, ())
    from scripts.jrdb_clr_probe192 import (
        runner as R192,
    )  # the production 112 columns, C112 order
    from scripts.jrdb_loop_probe197 import groups as G

    numeric, categorical = list(R192.BASELINE_NUM), list(R192.BASELINE_CAT)
    groups = ("S", "K") if arm == "C3" else ()
    for group in groups:
        numeric += list(G.GROUPS[group]["numeric"])
    require(
        len(set(numeric + categorical)) == len(numeric + categorical),
        "FEATURE_DUPLICATED",
    )
    return numeric, categorical, ROWS112, groups


def load(arm):
    numeric, categorical, rows, groups = schema(arm)
    extra = {c for group in groups for c in _group(group)["numeric"]}
    wanted = [c for c in dict.fromkeys(numeric + categorical) if c not in extra]
    base = [
        "race_id",
        "horse_id",
        "horse_number",
        "race_date",
        "finish_order",
        "result_status",
    ]
    base += ["won", "odds", "field_size", "race_ok", "complete_results"]
    frame = pd.read_parquet(rows, columns=list(dict.fromkeys(base + wanted)))
    keys = frame[KEYS].copy()
    for group in groups:
        spec = _group(group)
        part = pd.read_parquet(
            FEATURES197 / spec["file"], columns=KEYS + list(spec["numeric"])
        )
        frame = frame.merge(part, on=KEYS, how="left", validate="one_to_one")
        require(frame[KEYS].equals(keys), "FEATURE_JOIN_CHANGED_ROWS")
    return R180._eligible(frame)


def _group(name):
    from scripts.jrdb_loop_probe197 import groups as G

    return G.GROUPS[name]


def out_path(arm, head, year, seed):
    return ART / f"fits/{arm}/{head}/year={year}/seed={seed}.parquet"


def model_dir(arm, head, year, seed):
    return ART / f"models/{arm}/{head}/year={year}/seed={seed}"


def fit_limit():
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    return protocol["limits"]["max_fit_starts"]


def ledger(event, **facts):
    """Append one event. A ``start`` is refused once the protocol's fit budget is used up
    (counted and written under one lock, so parallel jobs cannot overshoot)."""
    line = json.dumps(
        {"event": event, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **facts},
        ensure_ascii=False,
    )
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / "ledger.jsonl").open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        if event == "start":
            stream.seek(0)
            used = sum(
                json.loads(row)["event"] == "start" for row in stream if row.strip()
            )
            require(used < fit_limit(), "FIT_BUDGET_EXHAUSTED")
        stream.write(line + "\n")


def labels_of(frame, head):
    return (
        frame.result_status.eq("finished") & frame.finish_order.le(HEADS[head])
    ).to_numpy(float)


def fit_year(frame, arm, year, seeds, heads, models=False):
    """``models``: also keep the booster (for replays on other inputs). A fit whose prediction is
    already stored is then repeated and must reproduce it exactly."""
    numeric, categorical, _rows, _groups = schema(arm)
    todo = [
        (h, s)
        for h in heads
        for s in seeds
        if not out_path(arm, h, year, s).exists()
        or (models and not (model_dir(arm, h, year, s) / "model.txt").exists())
    ]
    if not todo:
        return 0
    dates = pd.to_datetime(frame.race_date)
    train, target = frame.loc[dates.dt.year.lt(year)], frame.loc[dates.dt.year.eq(year)]
    require(len(train) >= 50000 and len(target) > 0, "FIT_DATA_INSUFFICIENT")
    require(pd.to_datetime(train.race_date).max().year < year, "FUTURE_TRAINING")
    maps, observed = category_maps(train, categorical)
    columns = numeric + categorical
    manifest = {
        "numeric": numeric,
        "categorical": categorical,
        "features": columns,
        "cat_maps": maps,
        "observed_categories": observed,
    }
    x, xt = design_matrix(train, manifest), design_matrix(target, manifest)
    for head, seed in todo:
        started = time.monotonic()
        path = out_path(arm, head, year, seed)
        repeat = path.exists()
        ledger("start", arm=arm, head=head, year=year, seed=seed, repeat=repeat)
        dataset = lgb.Dataset(
            x,
            label=labels_of(train, head),
            feature_name=columns,
            categorical_feature=list(range(len(numeric), len(columns))),
            free_raw_data=True,
        )
        booster = lgb.train(
            {**FIXED_PARAMS, "seed": seed}, dataset, num_boost_round=ROUNDS
        )
        values = np.asarray(booster.predict(xt, num_threads=1), float)
        require(
            np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
            "INVALID_PROBABILITY",
        )
        prediction = target[KEEP].copy()
        prediction["p_raw"] = values
        if repeat:
            stored = pd.read_parquet(path)
            require(
                all(stored[key].tolist() == prediction[key].tolist() for key in KEYS)
                and np.array_equal(stored.p_raw.to_numpy(float), values),
                "REPEATED_FIT_DIFFERS",
            )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")
            prediction.to_parquet(partial, index=False)
            partial.rename(path)
        if models:
            out = model_dir(arm, head, year, seed)
            out.mkdir(parents=True, exist_ok=True)
            (out / "feature_spec.json").write_text(json.dumps(manifest))
            booster.save_model(str(out / "model.partial"))
            (out / "model.partial").rename(out / "model.txt")
        ledger(
            "end",
            arm=arm,
            head=head,
            year=year,
            seed=seed,
            seconds=round(time.monotonic() - started, 1),
            features=len(columns),
            training_rows=len(train),
            target_rows=len(target),
        )
    return len(todo)


def _span(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--years", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--heads", default="top2,top3")
    p.add_argument("--models", action="store_true")
    args = p.parse_args(argv)
    years, seeds, heads = _span(args.years), _span(args.seeds), args.heads.split(",")
    require(
        set(heads) <= set(HEADS) and all(2019 <= y <= 2026 for y in years),
        "JOB_NOT_ALLOWED",
    )
    frame = load(args.arm)
    done = sum(
        fit_year(frame, args.arm, year, seeds, heads, models=args.models)
        for year in years
    )
    print(json.dumps({"arm": args.arm, "years": years, "seeds": seeds, "fits": done}))


if __name__ == "__main__":
    main()
