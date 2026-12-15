"""Compare training span and a closing-market auxiliary model on the frozen 203 cohort."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
import json
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix
from scripts.jrdb_feature_probe181.evaluate import FIELDS, compare
from scripts.jrdb_loop_probe197 import common as C, fit as F, odds_timing as T
from scripts.jrdb_race_probe190 import objective as O

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "sk-10am-retrain203"
REGISTRATION = OUT / "registration.json"
SEEDS = {2024: 3, 2025: 3, 2026: 15}
MARKET_SEEDS = (1, 2, 3)
CONDITIONAL_WEIGHT = 0.648
CORRECTION_WEIGHT = 0.5
MOVE_LIMIT = 0.35
MARKET_ROUNDS = 160
MARKET_PARAMS = {
    **FIXED_PARAMS, "num_leaves": 31, "min_data_in_leaf": 500,
    "metric": "None", "boost_from_average": False,
}
MODES = ("long_win", "short_market", "long_market")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def as_ref(path):
    return {"path": str(path), "sha256": sha(path)}


def verified(ref):
    path = Path(ref["path"])
    assert sha(path) == ref["sha256"], f"ARTIFACT_CHANGED: {path}"
    return path


def older_prices():
    rows, pins = [], {}
    for day, path in C.raw_days("SED", dt.date(2010, 1, 1), dt.date(2020, 12, 31)):
        pins[str(path)] = sha(path)
        for raw in C.records("SED", path):
            race, horse = C.race_and_horse(raw, day)
            if race is not None:
                rows.append((race, horse, C.number(raw, 297, 6), C.number(raw, 371, 4), day))
    archive = pd.DataFrame(rows, columns=C.KEYS + ["odds10", "post_hhmm", "source_day"])
    assert not archive.duplicated(C.KEYS).any()
    return archive, pins


def older_training(final, archive, columns):
    rows = final.merge(archive, on=C.KEYS, how="left", validate="one_to_one")
    race = rows.race_id
    available = np.isfinite(archive.odds10) & archive.odds10.ge(1)
    price_count = archive.loc[available].groupby("race_id").size()
    eligible = (
        np.isfinite(rows.odds10)
        & rows.odds10.ge(1)
        & rows.post_hhmm.between(1130, 2359)
        & rows.post_hhmm.mod(100).lt(60)
        & rows.post_hhmm.mod(1).eq(0)
        & pd.to_datetime(rows.race_date).eq(pd.to_datetime(rows.source_day))
        & race.map(price_count).eq(rows.field_size)
    )
    complete = eligible.groupby(race).transform("all")
    complete &= rows.post_hhmm.groupby(race).transform("nunique").eq(1)
    older = rows.loc[complete].sort_values(C.KEYS).reset_index(drop=True)
    older["year"] = pd.to_datetime(older.race_date).dt.year
    assert older.race_id.nunique() == 24609
    return T.swap(older, older.odds10)[columns]


def prepare():
    assert not REGISTRATION.exists()
    reg203 = read(PREVIOUS / "registration.json")
    report203 = read(PREVIOUS / "report.json")
    assert report203["registration_sha"] == sha(PREVIOUS / "registration.json")
    assert reg203["conditional_weight"] == CONDITIONAL_WEIGHT
    assert reg203["data_and_model_source_hashes"][str(C.BASE_ROWS)] == sha(C.BASE_ROWS)
    for key in ("S", "K"):
        path = C.ART / f"features/{key}.parquet"
        assert reg203["data_and_model_source_hashes"][str(path)] == sha(path)
    old_cohort = PREVIOUS / "priced-cohort.parquet"
    assert sha(old_cohort) == reg203["cohort_file_sha"]
    cohort = pd.read_parquet(old_cohort)
    eligible = cohort.year.between(2021, 2023)
    short, target = cohort.loc[eligible].copy(), cohort.loc[~eligible].copy().reset_index(drop=True)
    exact = report203["prediction_files"]["refit"]
    baseline = pd.read_parquet(verified(exact))
    assert target[FIELDS].equals(baseline[FIELDS])
    assert target.race_id.nunique() == 6249 and short.race_id.nunique() == 6747

    final = F.load("S+K")
    year = pd.to_datetime(final.race_date).dt.year
    final = final.loc[year.le(2023)]
    archive, pins = older_prices()
    older = older_training(final.loc[year.loc[final.index].le(2020)], archive, list(short))
    train = pd.concat([older, short], ignore_index=True)
    assert train.race_date.max() < target.race_date.min()
    O.group_profile(train)
    O.group_profile(target)
    final_refs = final[C.KEYS + ["odds"]].rename(columns={"odds": "close"})
    label = train[C.KEYS].merge(final_refs, on=C.KEYS, how="left", validate="one_to_one")
    assert label[C.KEYS].equals(train[C.KEYS])
    assert np.isfinite(label.close).all() and label.close.ge(1).all()
    inv = 1 / label.close
    # Separate file contains training labels only and can never populate inference matrices.
    label = label[C.KEYS].assign(q_close=inv / inv.groupby(label.race_id).transform("sum"))
    assert len(label) == len(train)
    assert not set(train.race_id).intersection(target.race_id)

    numeric, categorical = F.schema("S+K")
    assert numeric == reg203["numeric"] and categorical == reg203["categorical"]
    assert not {"close", "q_close", "won", "finish_order"}.intersection(numeric + categorical)
    maps, observed = category_maps(train, categorical)
    assert train.race_id.nunique() == 31356
    coverage = train.groupby("year").race_id.nunique().to_dict()
    data_paths = {}
    for name, frame in (("training", train), ("closing-labels", label), ("evaluation", target)):
        path = OUT / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        data_paths[name] = as_ref(path)
    write(REGISTRATION, {
        "comparison": MODES,
        "baseline": exact,
        "baseline_registration_sha": sha(PREVIOUS / "registration.json"),
        "early_hhmm": 1000,
        "min_post_hhmm": 1130,
        "source_prices": "JRDB SED historical archive 10:00 and canonical closing prices as train targets only",
        "evidence_of_complete_point_in_time_features": False,
        "raw_odds_source_shas_2010_2020": pins,
        "canonical_base_sha": sha(C.BASE_ROWS),
        "model_seeds_per_evaluation_year": SEEDS,
        "short_training_years": [2021, 2022, 2023],
        "long_training_years": list(range(2010, 2024)),
        "train_races_by_year": coverage,
        "data": data_paths,
        "numeric": numeric,
        "categorical": categorical,
        "long_category_maps": maps,
        "long_observed_categories": observed,
        "short_category_maps": reg203["cat_maps"],
        "short_observed_categories": reg203["observed_categories"],
        "conditional_weight": CONDITIONAL_WEIGHT,
        "market_rounds": MARKET_ROUNDS,
        "market_fixed_params": MARKET_PARAMS,
        "market_seeds": MARKET_SEEDS,
        "correction_weight": CORRECTION_WEIGHT,
        "market_log_change_cap": MOVE_LIMIT,
        "code_sha": sha(__file__),
    })
    emit("prepared", train_races=train.race_id.nunique(), eval_races=target.race_id.nunique(), by_year=coverage)


def registration():
    reg = read(REGISTRATION)
    assert reg["code_sha"] == sha(__file__)
    assert reg["baseline_registration_sha"] == sha(PREVIOUS / "registration.json")
    return reg


def market_objective(sizes, expected):
    counts, starts = O.layout(sizes, len(expected))
    assert np.isfinite(expected).all() and (expected > 0).all()
    np.testing.assert_allclose(np.add.reduceat(expected.astype(float), starts), 1, rtol=0, atol=1e-6)

    def objective(scores, dataset):
        np.testing.assert_array_equal(expected, dataset.get_label())
        probabilities = O.probabilities(scores, counts)
        return probabilities - expected, np.maximum(probabilities * (1 - probabilities), 1e-6)

    return objective


def fit(mode, seeds):
    reg = registration()
    train = pd.read_parquet(verified(reg["data"]["training"]))
    test = pd.read_parquet(verified(reg["data"]["evaluation"]))
    market = mode.endswith("_market")
    if market:
        labels = pd.read_parquet(verified(reg["data"]["closing-labels"]))
        assert labels[C.KEYS].equals(train[C.KEYS])
    if mode.startswith("short"):
        use = train.year.ge(2021)
        train = train.loc[use]
        labels = labels.loc[use]
    span = mode.split("_")[0]
    numeric, categorical = reg["numeric"], reg["categorical"]
    if market:
        train = train.assign(lead_minutes=(train.post_hhmm // 100 - 10) * 60 + train.post_hhmm % 100)
        test = test.assign(lead_minutes=(test.post_hhmm // 100 - 10) * 60 + test.post_hhmm % 100)
        numeric = numeric + ["lead_minutes"]
    schema = {
        "numeric": numeric, "categorical": categorical,
        "cat_maps": reg[f"{span}_category_maps"], "observed_categories": reg[f"{span}_observed_categories"],
    }
    x, xt = design_matrix(train, schema), design_matrix(test, schema)
    train_sizes = O.sizes_from_ids(train.race_id.to_numpy())
    test_sizes = O.sizes_from_ids(test.race_id.to_numpy())
    if market:
        target = labels.q_close.to_numpy(dtype=np.float32)
        initial = np.log(train.q.to_numpy(float))
        objective = market_objective(train_sizes, target)
        params, rounds = MARKET_PARAMS, MARKET_ROUNDS
    else:
        target = train.won.to_numpy(float)
        initial = None
        objective = O.conditional_objective(train_sizes, target)
        params, rounds = {**FIXED_PARAMS, "metric": "None", "boost_from_average": False}, F.ROUNDS
    for seed in seeds:
        root = OUT / "fits" / mode / str(seed)
        root.mkdir(parents=True, exist_ok=True)
        result = root / "result.json"
        if result.exists():
            cached = read(result)
            assert cached["reg_sha"] == sha(REGISTRATION)
            verified(cached["model"])
            verified(cached["prediction"])
            continue
        assert not any(root.iterdir()), f"UNCONFIRMED_FIT: {root}"
        write(root / "start.json", {"started": dt.datetime.now(dt.UTC).isoformat(), "mode": mode, "seed": seed})
        emit("fit_start", mode=mode, seed=seed, races=len(train_sizes))
        started = monotonic()
        dataset = lgb.Dataset(
            x, label=target, init_score=initial, feature_name=numeric + categorical,
            categorical_feature=list(range(len(numeric), len(numeric) + len(categorical))),
        )
        booster = lgb.train({**params, "objective": objective, "seed": seed}, dataset, num_boost_round=rounds)
        scores = booster.predict(xt, raw_score=True, num_threads=1)
        assert booster.current_iteration() == rounds and np.isfinite(scores).all()
        model_path = root / "model.txt"
        booster.save_model(str(model_path))
        replay = lgb.Booster(model_file=str(model_path)).predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(scores, replay)
        res = test[FIELDS].assign(value=scores if market else O.probabilities(scores, test_sizes))
        prediction_path = root / "predictions.parquet"
        res.to_parquet(prediction_path, index=False)
        elapsed = monotonic() - started
        write(result, {
            "mode": mode, "seed": seed, "reg_sha": sha(REGISTRATION), "rounds": rounds,
            "model": as_ref(model_path), "prediction": as_ref(prediction_path),
            "native_replay_equal": True, "elapsed_seconds": elapsed,
        })
        emit("fit_done", mode=mode, seed=seed, elapsed=elapsed)


def predictions(mode, baseline, seeds):
    forecasts = []
    for seed in seeds:
        value = read(OUT / "fits" / mode / str(seed) / "result.json")
        assert value["mode"] == mode and value["seed"] == seed and value["reg_sha"] == sha(REGISTRATION)
        verified(value["model"])
        frame = pd.read_parquet(verified(value["prediction"]))
        assert frame[FIELDS].equals(baseline[FIELDS])
        forecasts.append(frame.value.to_numpy(float))
    return np.asarray(forecasts)


def short_parents(baseline, reference):
    predictions = []
    for seed in range(1, 16):
        path = PREVIOUS / "fits" / f"seed-{seed:02d}"
        meta = read(path / "result.json")
        assert meta["registration_sha"] == reference and meta["seed"] == seed
        assert sha(path / "prediction.parquet") == meta["prediction_sha"]
        frame = pd.read_parquet(path / "prediction.parquet")
        assert frame[FIELDS].equals(baseline[FIELDS])
        predictions.append(frame.p_parent.to_numpy(float))
    return np.asarray(predictions)


def compare_pair(a, b):
    result = compare(a, b, bootstrap=True)
    return {key: result[key] for key in (
        "candidate", "control", "delta_nll", "ci_low", "ci_high",
        "raw_quality_pass", "improvement_supported",
    )}


def evaluate():
    reg = registration()
    baseline = pd.read_parquet(verified(reg["baseline"]))
    eval_inputs = pd.read_parquet(verified(reg["data"]["evaluation"]))
    assert baseline[FIELDS].equals(eval_inputs[FIELDS])
    evaluation_year = pd.to_datetime(baseline.race_date).dt.year
    p_short = short_parents(baseline, reg["baseline_registration_sha"])
    p_long = predictions("long_win", baseline, range(1, 16))
    short_move = predictions("short_market", baseline, MARKET_SEEDS).mean(axis=0)
    long_move = predictions("long_market", baseline, MARKET_SEEDS).mean(axis=0)
    output = []
    for year, count in SEEDS.items():
        use = evaluation_year.eq(year).to_numpy()
        field = baseline.loc[use, FIELDS].copy()
        sizes = O.sizes_from_ids(field.race_id.to_numpy())
        short = p_short[:count, use].mean(axis=0)
        long = p_long[:count, use].mean(axis=0)
        current = baseline.p_raw.to_numpy()[use]
        # Recover the identical, already scored C112 vector before modifying the other parent.
        c112 = (current - CONDITIONAL_WEIGHT * short) / (1 - CONDITIONAL_WEIGHT)
        assert np.isfinite(c112).all() and ((c112 >= 0) & (c112 <= 1)).all()
        short_adjusted = O.probabilities(
            np.log(short) + CORRECTION_WEIGHT * short_move[use].clip(-MOVE_LIMIT, MOVE_LIMIT), sizes
        )
        long_adjusted = O.probabilities(
            np.log(long) + CORRECTION_WEIGHT * long_move[use].clip(-MOVE_LIMIT, MOVE_LIMIT), sizes
        )
        field["current"] = current
        field["long"] = (1 - CONDITIONAL_WEIGHT) * c112 + CONDITIONAL_WEIGHT * long
        field["short_market"] = (1 - CONDITIONAL_WEIGHT) * c112 + CONDITIONAL_WEIGHT * short_adjusted
        field["long_market"] = (1 - CONDITIONAL_WEIGHT) * c112 + CONDITIONAL_WEIGHT * long_adjusted
        output.append(field)
    pooled = pd.concat(output, ignore_index=True)
    assert pooled[FIELDS].equals(baseline[FIELDS])
    np.testing.assert_array_equal(pooled.current, baseline.p_raw)
    path = OUT / "paired-predictions.parquet"
    pooled.to_parquet(path, index=False)
    all_cases = {}
    for name, frame in [*(zip(map(str, SEEDS), output, strict=True)), ("pooled", pooled)]:
        base = frame[FIELDS]
        sets = {arm: base.assign(p_raw=frame[arm]) for arm in ("current", "long", "short_market", "long_market")}
        all_cases[name] = {
            "long_vs_current": compare_pair(sets["long"], sets["current"]),
            "short_market_vs_current": compare_pair(sets["short_market"], sets["current"]),
            "long_market_vs_current": compare_pair(sets["long_market"], sets["current"]),
            "long_market_vs_long": compare_pair(sets["long_market"], sets["long"]),
        }
    write(OUT / "report.json", {
        "status": "COMPARED", "registration_sha": sha(REGISTRATION), "prediction": as_ref(path),
        "training_races": {"short": 6747, "long": 31356},
        "evaluation_races": pooled.race_id.nunique(), "closing_prices_used_at_inference": False,
        "new_fits": {"long_win": 15, "short_market": 3, "long_market": 3},
        "results": all_cases,
    })
    emit("completed", report=str(OUT / "report.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "fit", "evaluate"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "fit":
        winner = list(range(1, 16))
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(fit, "long_win", winner[::2]),
                pool.submit(fit, "long_win", winner[1::2]),
                pool.submit(fit, "short_market", MARKET_SEEDS),
                pool.submit(fit, "long_market", MARKET_SEEDS),
            ]
            for job in jobs:
                job.result()
    else:
        evaluate()


if __name__ == "__main__":
    main()
