"""Fit a winner head with finishing-order and beaten-time auxiliary targets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from pathlib import Path
import sys
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, design_matrix

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "sk-10am-market204"))
import experiment as E  # noqa: E402
from relative_evaluation import movement  # noqa: E402

REG = OUT / "registration.json"
SEED_COUNT = 15
RANK_WEIGHT, GAP_WEIGHT = 0.20, 0.10
RANK_SCALE, GAP_SCALE_SECONDS = 3.0, 1.0


def subset_targets(mask, utilities, sizes):
    """Build one conditional distribution per race on eligible non-winners."""
    counts = np.add.reduceat(mask.astype(np.int64), np.r_[0, sizes.cumsum()[:-1]])
    use = counts >= 2
    indices = np.flatnonzero(mask & np.repeat(use, sizes))
    sizes_sub = counts[use]
    assert len(indices) > 0
    counts, starts = E.O.layout(sizes_sub, len(indices))
    target = E.O._probabilities(utilities[indices], counts, starts)
    return indices, counts, starts, target


def teachers(train, margins):
    sizes = E.O.sizes_from_ids(train.race_id.to_numpy())
    winner = train.won.to_numpy(bool)
    ranks = train.finish_order.to_numpy(float)
    known_rank = ~winner & train.result_status.eq("finished").to_numpy()
    known_rank &= np.isfinite(ranks) & (ranks >= 2)
    known_gap = known_rank & np.isfinite(margins) & (margins >= 0)
    rank = subset_targets(known_rank, -(ranks - 2) / RANK_SCALE, sizes)
    gap = subset_targets(known_gap, -margins / GAP_SCALE_SECONDS, sizes)
    return rank, gap


def objective_for(train, margin):
    sizes = E.O.sizes_from_ids(train.race_id.to_numpy())
    winner_loss = E.O.conditional_objective(sizes, train.won.to_numpy(float))
    rank, gap = teachers(train, margin)

    def objective(raw, dataset):
        grad, hess = winner_loss(raw, dataset)
        for (indices, counts, starts, target), weight in ((rank, RANK_WEIGHT), (gap, GAP_WEIGHT)):
            probability = E.O._probabilities(raw[indices], counts, starts)
            grad[indices] += weight * (probability - target)
            hess[indices] += weight * probability * (1 - probability)
        return grad, hess

    return objective


def prepare():
    assert not REG.exists()
    register204 = E.registration()
    report204_path = E.OUT / "relative-report.json"
    report204 = E.read(report204_path)
    assert report204["status"] == "COMPARED"
    assert report204["evaluation_registration_sha"] == E.sha(E.OUT / "relative-evaluation-registration.json")
    reference = pd.read_parquet(E.verified(report204["prediction"]))
    train = pd.read_parquet(E.verified(register204["data"]["training"]))
    test = pd.read_parquet(E.verified(register204["data"]["evaluation"]))
    assert reference[E.FIELDS].equals(test[E.FIELDS])
    assert len(train) == 440452 and train.race_id.nunique() == 31356 and test.race_id.nunique() == 6249
    assert train.race_date.max() < test.race_date.min()
    assert E.sha(E.C.BASE_ROWS) == register204["canonical_base_sha"]
    labels = E.C.load_base(E.C.KEYS + ["margin_sec", "won", "finish_order", "result_status"])
    joined = train[E.C.KEYS].merge(labels, on=E.C.KEYS, validate="one_to_one", how="left")
    assert joined[E.C.KEYS].equals(train[E.C.KEYS])
    for col in ("won", "finish_order", "result_status"):
        pd.testing.assert_series_equal(joined[col], train[col], check_dtype=False)
    winner = train.won.to_numpy(bool)
    margins = joined.margin_sec.to_numpy(float)
    assert np.all(margins[winner] == 0)
    rank, gap = teachers(train, margins)
    tie = train.duplicated(["race_id", "finish_order"], keep=False)
    fields = register204["numeric"] + register204["categorical"]
    assert not set(fields).intersection({"margin_sec", "finish_order", "won", "result_status"})
    label_path = OUT / "training-margins.parquet"
    joined[E.C.KEYS + ["margin_sec"]].to_parquet(label_path, index=False)
    E.write(REG, {
        "comparison": "204 long-market vs 204 with an auxiliary rank and margin winner head",
        "code_sha": E.sha(__file__),
        "registration204": E.as_ref(E.REGISTRATION),
        "report204": E.as_ref(report204_path),
        "training_margins": E.as_ref(label_path),
        "current_model": report204["prediction"],
        "training_years": [2010, 2023],
        "evaluation_races": 6249,
        "training_races": 31356,
        "training_runners": len(train),
        "train_only_auxiliary_labels": True,
        "ties_with_equal_rank_targets": int(tie.sum()),
        "ties_in_races": train.loc[tie, "race_id"].nunique(),
        "negative_gap_rows_masked": int((margins < 0).sum()),
        "rank_auxiliary_runners": len(rank[0]),
        "gap_auxiliary_runners": len(gap[0]),
        "rank_auxiliary_races": len(rank[1]),
        "gap_auxiliary_races": len(gap[1]),
        "objective": {
            "winner": "race-conditional one-hot win loss for whole race",
            "rank": "race-normalized exp(-(official finish place-2)/scale) among known finishers excluding winner",
            "margin": "race-normalized exp(-gap to winner in seconds/scale) among known nonwinning finishers",
            "gap_scale_seconds": GAP_SCALE_SECONDS, "rank_scale": RANK_SCALE,
            "rank_weight": RANK_WEIGHT, "gap_weight": GAP_WEIGHT,
        },
        "fit_config": {**FIXED_PARAMS, "boost_from_average": False, "metric": "None"},
        "rounds": E.F.ROUNDS,
        "seed_counts": E.SEEDS,
        "market_correction": "identical saved 204 long_market seeds, relative normalization, weight and cap",
        "conditional_weight": E.CONDITIONAL_WEIGHT,
        "unchanged_base_weight": 1 - E.CONDITIONAL_WEIGHT,
    })
    E.emit("prepared", training_races=31356, rank_runners=len(rank[0]), gap_runners=len(gap[0]))


def registered():
    reg = E.read(REG)
    assert reg["code_sha"] == E.sha(__file__)
    assert E.verified(reg["registration204"]) == E.REGISTRATION
    E.verified(reg["report204"])
    return reg, E.registration()


def train_seeds(seeds):
    reg, reference = registered()
    train = pd.read_parquet(E.verified(reference["data"]["training"]))
    target = pd.read_parquet(E.verified(reference["data"]["evaluation"]))
    labels = pd.read_parquet(E.verified(reg["training_margins"]))
    assert labels[E.C.KEYS].equals(train[E.C.KEYS])
    schema = {
        "numeric": reference["numeric"], "categorical": reference["categorical"],
        "cat_maps": reference["long_category_maps"],
        "observed_categories": reference["long_observed_categories"],
    }
    x, xt = design_matrix(train, schema), design_matrix(target, schema)
    objective = objective_for(train, labels.margin_sec.to_numpy(float))
    sizes = E.O.sizes_from_ids(target.race_id.to_numpy())
    n_num = len(schema["numeric"])
    feature_names = schema["numeric"] + schema["categorical"]
    for seed in seeds:
        root = OUT / "fits" / str(seed)
        root.mkdir(parents=True, exist_ok=True)
        result_path = root / "result.json"
        if result_path.exists():
            cached = E.read(result_path)
            assert cached["registration_sha"] == E.sha(REG)
            E.verified(cached["model"])
            E.verified(cached["prediction"])
            continue
        assert not any(root.iterdir()), "UNCONFIRMED_SEED"
        E.write(root / "start.json", {"seed": seed, "at": dt.datetime.now(dt.UTC).isoformat()})
        E.emit("fit_start", seed=seed)
        timer = monotonic()
        ds = lgb.Dataset(
            x, label=train.won.to_numpy(float), feature_name=feature_names,
            categorical_feature=list(range(n_num, len(feature_names))),
        )
        model = lgb.train(
            {**reg["fit_config"], "objective": objective, "seed": seed}, ds,
            num_boost_round=reg["rounds"],
        )
        raw = model.predict(xt, raw_score=True, num_threads=1)
        assert model.current_iteration() == reg["rounds"] and np.isfinite(raw).all()
        model_path = root / "model.txt"
        model.save_model(str(model_path))
        reloaded = lgb.Booster(model_file=str(model_path))
        np.testing.assert_array_equal(raw, reloaded.predict(xt, raw_score=True, num_threads=1))
        path = root / "predictions.parquet"
        target[E.FIELDS].assign(p_parent=E.O.probabilities(raw, sizes)).to_parquet(path, index=False)
        timing = monotonic() - timer
        E.write(result_path, {"seed": seed, "model": E.as_ref(model_path), "prediction": E.as_ref(path),
                             "registration_sha": E.sha(REG), "elapsed": timing, "native_replay_equal": True})
        E.emit("fit_done", seed=seed, elapsed=timing)


def evaluate():
    reg, setup = registered()
    target = pd.read_parquet(E.verified(setup["data"]["evaluation"]))
    baseline = pd.read_parquet(E.verified(reg["current_model"]))
    assert baseline[E.FIELDS].equals(target[E.FIELDS])
    for203 = pd.read_parquet(E.verified(setup["baseline"]))
    assert for203[E.FIELDS].equals(baseline[E.FIELDS])
    p_short = E.short_parents(for203, setup["baseline_registration_sha"])
    p_long = E.predictions("long_win", for203, range(1, 16))
    delta = E.predictions("long_market", for203, E.MARKET_SEEDS).mean(axis=0)
    finish = []
    for seed in range(1, SEED_COUNT + 1):
        result = E.read(OUT / "fits" / str(seed) / "result.json")
        assert result["registration_sha"] == E.sha(REG) and result["seed"] == seed
        E.verified(result["model"])
        frame = pd.read_parquet(E.verified(result["prediction"]))
        assert frame[E.FIELDS].equals(baseline[E.FIELDS])
        finish.append(frame.p_parent.to_numpy(float))
    finish = np.asarray(finish)
    year_values = pd.to_datetime(target.race_date).dt.year.to_numpy()
    years = {}
    for year, count in E.SEEDS.items():
        rows = year_values == year
        group = target.loc[rows, E.FIELDS].copy()
        sizes = E.O.sizes_from_ids(group.race_id.to_numpy())
        q10 = target.loc[rows, "q"].to_numpy(float)
        adjustment = E.CORRECTION_WEIGHT * movement(delta[rows], q10, sizes)
        old = for203.loc[rows, "p_raw"].to_numpy(float) - E.CONDITIONAL_WEIGHT * p_short[:count, rows].mean(axis=0)
        expected = baseline.loc[rows, "long_market"].to_numpy(float)
        reconstructed = old + E.CONDITIONAL_WEIGHT * E.O.probabilities(
            np.log(p_long[:count, rows].mean(axis=0)) + adjustment, sizes,
        )
        np.testing.assert_allclose(reconstructed, expected, rtol=0, atol=1e-12)
        group["control"] = expected
        group["candidate"] = old + E.CONDITIONAL_WEIGHT * E.O.probabilities(
            np.log(finish[:count, rows].mean(axis=0)) + adjustment, sizes,
        )
        years[str(year)] = group
    years["pooled"] = pd.concat(years.values(), ignore_index=True)
    path = OUT / "paired-predictions.parquet"
    assert years["pooled"][E.FIELDS].equals(baseline[E.FIELDS])
    np.testing.assert_array_equal(years["pooled"].control, baseline.long_market)
    years["pooled"].to_parquet(path, index=False)
    scores = {
        year: E.compare_pair(
            group[E.FIELDS].assign(p_raw=group.candidate),
            group[E.FIELDS].assign(p_raw=group.control),
        )
        for year, group in years.items()
    }
    E.write(OUT / "report.json", {
        "status": "COMPARED", "registration_sha": E.sha(REG), "prediction": E.as_ref(path),
        "new_fits": SEED_COUNT, "production_changed": False, "results": scores,
    })
    E.emit("completed", report=str(OUT / "report.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "fit", "evaluate"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "fit":
        with ProcessPoolExecutor(max_workers=2) as pool:
            seeds = list(range(1, SEED_COUNT + 1))
            jobs = [pool.submit(train_seeds, seeds[offset::2]) for offset in range(2)]
            for job in jobs:
                job.result()
    else:
        evaluate()


if __name__ == "__main__":
    main()
