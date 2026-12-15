"""Compare expanding the S+K winner training population without current market inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.jrdb_production204 import CALIBRATION_EXPONENT, calibrate_win
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix

OUT = Path(__file__).resolve().parent
MARKET = OUT.parent / "sk-10am-market204"
sys.path.insert(0, str(MARKET))
import relative_evaluation as R  # noqa: E402

E = R.E
REG = OUT / "registration.json"
ARMS = {"match31356": (31356, 440452), "full44580": (44580, 632370)}
SEEDS = tuple(range(1, 16))
PARAMS = {**FIXED_PARAMS, "metric": "None", "boost_from_average": False}
ROUNDS = E.F.ROUNDS
REMOVED = [*E.T.MARKET, E.T.RATIO]


def registered():
    reg = E.read(REG)
    assert E.verified(reg["code"]) == Path(__file__).resolve()
    assert E.verified(reg["source204"]) == E.REGISTRATION
    return reg



def calibrate(frame, raw):
    sizes = E.O.sizes_from_ids(frame.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()]
    result = np.empty_like(raw)
    fallbacks = 0
    for begin, end in zip(starts[:-1], starts[1:], strict=True):
        values, applied = calibrate_win(raw[begin:end].tolist(), CALIBRATION_EXPONENT)
        result[begin:end] = values
        fallbacks += int(not applied)
    np.testing.assert_allclose(
        np.add.reduceat(result, starts[:-1]), np.add.reduceat(raw, starts[:-1]), atol=1e-12, rtol=0,
    )
    return result, fallbacks


def incumbent_inputs(reg, held):
    source = E.registration()
    baseline = pd.read_parquet(E.verified(source["baseline"]))
    reference = E.read(E.verified(reg["relative204"]))
    published = pd.read_parquet(E.verified(reference["prediction"]))
    other = E.read(E.verified(reg["replay208"]))
    paired = pd.read_parquet(E.verified(other["prediction"]))
    assert all(held[E.FIELDS].equals(frame[E.FIELDS]) for frame in (baseline, published, paired))

    short = E.short_parents(baseline, source["baseline_registration_sha"])
    long = E.predictions("long_win", baseline, SEEDS)
    move = E.predictions("long_market", baseline, E.MARKET_SEEDS).mean(axis=0)
    market_share = held.q.to_numpy(float)
    panels = {}
    for year, count in E.SEEDS.items():
        use = held.year.eq(year).to_numpy()
        field = held.loc[use, E.FIELDS].copy()
        sizes = E.O.sizes_from_ids(field.race_id.to_numpy())
        bump = E.CORRECTION_WEIGHT * R.movement(move[use], market_share[use], sizes)
        c112_contribution = baseline.loc[use, "p_raw"].to_numpy(float) - E.CONDITIONAL_WEIGHT * short[:count, use].mean(axis=0)
        assert np.isfinite(c112_contribution).all() and (c112_contribution >= 0).all()
        parent = E.O.probabilities(np.log(long[:count, use].mean(axis=0)) + bump, sizes)
        raw = c112_contribution + E.CONDITIONAL_WEIGHT * parent
        np.testing.assert_allclose(raw, published.loc[use, "long_market"], atol=1e-12, rtol=0)
        current, fallbacks = calibrate(field, raw)
        np.testing.assert_allclose(current, paired.loc[use, "current"], atol=1e-12, rtol=0)
        assert len(field) and int(field.won.sum()) == other["results"][str(year)]["morning_vs_current"]["control"]["n_races"]
        panels[year] = (use, field, sizes, bump, c112_contribution, current, fallbacks)
    return panels


def prepare():
    assert not REG.exists()
    source = E.registration()
    assert E.sha(E.C.BASE_ROWS) == source["canonical_base_sha"]
    original = source["numeric"] + source["categorical"]
    assert len(set(original)) == 234 and set(REMOVED) <= set(original)
    numeric = [name for name in source["numeric"] if name not in REMOVED]
    categorical = [name for name in source["categorical"] if name not in REMOVED]
    features = numeric + categorical
    assert len(features) == 221
    assert not set(features).intersection({"won", "finish_order", "result_status", "q_close"})
    columns = list(dict.fromkeys(E.FIELDS + ["race_number"] + features))

    held = pd.read_parquet(E.verified(source["data"]["evaluation"]))
    match = pd.read_parquet(E.verified(source["data"]["training"]), columns=columns)
    base = E.F.load("S+K")
    year = pd.to_datetime(base.race_date).dt.year
    full = base.loc[year.between(2010, 2023), columns].sort_values(E.C.KEYS).reset_index(drop=True)
    del base
    match_keys = pd.MultiIndex.from_frame(match[E.C.KEYS])
    from_full = full.set_index(E.C.KEYS).loc[match_keys].reset_index()
    matching_columns = [name for name in columns if name != "odds"]
    pd.testing.assert_frame_equal(from_full[matching_columns], match[matching_columns], check_dtype=False)
    assert held.race_id.nunique() == 6249 and len(held) == 85515
    assert held.year.eq(pd.to_datetime(held.race_date).dt.year).all()
    assert held.odds.ge(1).all() and np.isfinite(held.odds).all()
    q = 1 / held.odds
    np.testing.assert_allclose(held.q, q / q.groupby(held.race_id).transform("sum"), atol=1e-12, rtol=0)
    altered = E.T.swap(held, np.maximum(held.odds * np.linspace(1.8, 0.7, len(held)), 1.0))
    assert not altered[E.T.MARKET].equals(held[E.T.MARKET])
    pd.testing.assert_frame_equal(held[features], altered[features], check_exact=True)
    del altered

    reg = {
        "status": "REGISTERED_BEFORE_FITS",
        "code": E.as_ref(Path(__file__).resolve()),
        "source204": E.as_ref(E.REGISTRATION),
        "relative204": E.as_ref(MARKET / "relative-report.json"),
        "replay208": E.as_ref(OUT.parent / "sk-10am-c112-retrain208/report.json"),
        "source_files": {"canonical": E.as_ref(E.C.BASE_ROWS), **{
            group: E.as_ref(E.C.ART / "features" / E.F.G.GROUPS[group]["file"])
            for group in ("S", "K")
        }},
        "market_features_removed": REMOVED,
        "features": features,
        "training_span": [2010, 2023],
        "evaluation_span": [str(held.race_date.min())[:10], str(held.race_date.max())[:10]],
        "evaluation_rows": len(held),
        "evaluation_races": held.race_id.nunique(),
        "seeds": SEEDS,
        "seeds_by_evaluation_year": E.SEEDS,
        "parameters": PARAMS,
        "rounds": ROUNDS,
        "production_calibration": CALIBRATION_EXPONENT,
        "conditional_weight": E.CONDITIONAL_WEIGHT,
        "market_weight": E.CORRECTION_WEIGHT,
        "market_log_change_cap": E.MOVE_LIMIT,
        "historical_point_in_time_proven": False,
    }
    incumbent_inputs(reg, held)
    reg["reference_replay_pass"] = True
    reg["data"] = {}
    reg["schemas"] = {}
    reg["training_race_counts"] = {}
    market_columns = list(dict.fromkeys(E.FIELDS + ["q", "year", "race_number", *features]))
    datasets = {"evaluation": held[market_columns]}
    fit_columns = [*E.C.KEYS, "race_date", "won", *features]
    for name, rows in [("match31356", from_full), ("full44580", full)]:
        assert (rows.race_id.nunique(), len(rows)) == ARMS[name]
        assert rows.race_date.max() < held.race_date.min()
        assert not set(rows.race_id).intersection(held.race_id)
        assert pd.to_datetime(rows.race_date).dt.year.agg(["min", "max"]).tolist() == [2010, 2023]
        maps, observed = category_maps(rows, categorical)
        reg["schemas"][name] = {
            "numeric": numeric, "categorical": categorical,
            "cat_maps": maps, "observed_categories": observed,
        }
        reg["training_race_counts"][name] = (
            rows.groupby(pd.to_datetime(rows.race_date).dt.year).race_id.nunique().to_dict()
        )
        assert len(set(fit_columns)) == len(fit_columns)
        datasets[name] = rows[fit_columns]
    for name, rows in datasets.items():
        path = OUT / f"{name}.parquet"
        with TemporaryDirectory(dir=OUT) as temporary:
            staged = Path(temporary) / path.name
            rows.to_parquet(staged, index=False)
            staged.replace(path)
        reg["data"][name] = E.as_ref(path)
    E.write(REG, reg)
    E.emit("registered", training=ARMS, removed=REMOVED, evaluation=reg["evaluation_races"])


def fit_arm(arm):
    reg = registered()
    binding = E.sha(REG)
    schema = reg["schemas"][arm]
    train = pd.read_parquet(E.verified(reg["data"][arm]))
    held = pd.read_parquet(E.verified(reg["data"]["evaluation"]))
    features = reg["features"]
    assert not set(REMOVED).intersection(train.columns)
    x, xt = design_matrix(train, schema), design_matrix(held, schema)
    train_sizes = E.O.sizes_from_ids(train.race_id.to_numpy())
    test_sizes = E.O.sizes_from_ids(held.race_id.to_numpy())
    labels = train.won.to_numpy(float)
    objective = E.O.conditional_objective(train_sizes, labels)
    indices = list(range(len(schema["numeric"]), len(features)))
    del train

    root = OUT / "fits" / arm
    root.mkdir(parents=True, exist_ok=True)
    with (root / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in SEEDS:
            folder = root / f"seed-{seed:02d}"
            if folder.exists():
                checked = E.read(folder / "result.json")
                assert (checked["registration_sha"], checked["arm"], checked["seed"]) == (binding, arm, seed)
                E.verified(checked["model"])
                E.verified(checked["prediction"])
                continue

            E.emit("fit_start", arm=arm, seed=seed, races=len(train_sizes))
            start = monotonic()
            ds = lgb.Dataset(x, label=labels, feature_name=features, categorical_feature=indices)
            booster = lgb.train({**PARAMS, "objective": objective, "seed": seed}, ds, num_boost_round=ROUNDS)
            score = booster.predict(xt, raw_score=True, num_threads=1)
            assert booster.current_iteration() == ROUNDS and np.isfinite(score).all()
            probability = E.O.probabilities(score, test_sizes)
            assert ((probability > 0) & (probability <= 1)).all()
            with TemporaryDirectory(dir=root, prefix=f".seed-{seed:02d}-") as temp:
                staged = Path(temp) / folder.name
                staged.mkdir()
                model = staged / "model.txt"
                booster.save_model(str(model))
                replay = lgb.Booster(model_file=str(model))
                assert replay.feature_name() == features
                np.testing.assert_array_equal(replay.predict(xt, raw_score=True, num_threads=1), score)
                prediction = staged / "prediction.parquet"
                held[E.FIELDS].assign(parent=probability).to_parquet(prediction, index=False)
                elapsed = monotonic() - start
                E.write(staged / "result.json", {
                    "registration_sha": binding, "arm": arm, "seed": seed,
                    "rounds": ROUNDS, "model_replay_equal": True, "elapsed_seconds": elapsed,
                    "model": {"path": str(folder / model.name), "sha256": E.sha(model)},
                    "prediction": {"path": str(folder / prediction.name), "sha256": E.sha(prediction)},
                })
                staged.rename(folder)
            E.emit("fit_done", arm=arm, seed=seed, elapsed=elapsed)
            del ds, booster, replay


def fitted_probabilities(arm, held):
    predictions = []
    binding = E.sha(REG)
    for seed in SEEDS:
        meta = E.read(OUT / "fits" / arm / f"seed-{seed:02d}" / "result.json")
        assert (meta["registration_sha"], meta["arm"], meta["seed"]) == (binding, arm, seed)
        assert meta["model_replay_equal"] and meta["rounds"] == ROUNDS
        E.verified(meta["model"])
        values = pd.read_parquet(E.verified(meta["prediction"]))
        assert values[E.FIELDS].equals(held[E.FIELDS])
        predictions.append(values.parent.to_numpy(float))
    return np.asarray(predictions)


def evaluate():
    reg = registered()
    assert not (OUT / "report.json").exists()
    held = pd.read_parquet(E.verified(reg["data"]["evaluation"]))
    panels = incumbent_inputs(reg, held)
    forecasts = {arm: fitted_probabilities(arm, held) for arm in ARMS}
    parts, audits = {}, {}
    for year, (use, frame, sizes, bump, c112, current, fallbacks) in panels.items():
        frame["current"] = current
        frame["race_number"] = held.loc[use, "race_number"]
        audit = {"current": fallbacks}
        for arm in ARMS:
            parent = forecasts[arm][:E.SEEDS[year], use].mean(axis=0)
            corrected = E.O.probabilities(np.log(parent) + bump, sizes)
            raw = c112 + E.CONDITIONAL_WEIGHT * corrected
            frame[arm], audit[arm] = calibrate(frame, raw)
        parts[str(year)], audits[str(year)] = frame, audit

    pooled = pd.concat(parts.values(), ignore_index=True)
    assert pooled[E.FIELDS].equals(held[E.FIELDS])
    parts["pooled"] = pooled
    results = {}
    for period, frame in parts.items():
        predictions = {name: frame[E.FIELDS].assign(p_raw=frame[name]) for name in ("current", *ARMS)}
        results[period] = {
            f"{a}_vs_{b}": E.compare_pair(predictions[a], predictions[b])
            for a, b in [
                ("match31356", "current"), ("full44580", "current"), ("full44580", "match31356"),
            ]
        }
    path = OUT / "paired-predictions.parquet"
    pooled.to_parquet(path, index=False)
    E.write(OUT / "report.json", {
        "status": "COMPARED",
        "registration": E.as_ref(REG),
        "prediction": E.as_ref(path),
        "evaluation_span": reg["evaluation_span"],
        "training_races_and_rows": ARMS,
        "new_fits": len(ARMS) * len(SEEDS),
        "same_quote_and_field_all_arms": True,
        "existing_204_replay_pass": True,
        "calibration_fallbacks": audits,
        "results": results,
    })
    E.emit("evaluated", report=str(OUT / "report.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "fit", "evaluate"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "fit":
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(fit_arm, ARMS))
    else:
        evaluate()
