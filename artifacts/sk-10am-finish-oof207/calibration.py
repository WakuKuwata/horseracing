"""Build a later-year calibration control using only a held-out 2023 replay."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix
from scipy.optimize import minimize_scalar

from teachers import E, F, OUT

BASE = OUT / "calibration"


def fit(kind, registration_sha):
    setup = E.registration()
    data = pd.read_parquet(E.verified(setup["data"]["training"]))
    train = data.loc[data.year.lt(2023)]
    test = data.loc[data.year.eq(2023)].reset_index(drop=True)
    assert train.race_date.max() < test.race_date.min() and len(test) > 0
    path = BASE / kind
    path.mkdir(parents=True, exist_ok=True)
    receipt_path = path / "result.json"
    if receipt_path.exists():
        receipt = E.read(receipt_path)
        assert receipt["registration_sha"] == registration_sha
        E.verified(receipt["model"])
        E.verified(receipt["prediction"])
        return
    assert not any(path.iterdir())
    E.write(path / "start.json", {"kind": kind, "train_end_year": 2022})
    E.emit("calibration_fit_start", kind=kind)
    numeric = setup["numeric"]
    categorical = setup["categorical"]
    sizes = E.O.sizes_from_ids(train.race_id.to_numpy())
    initial = None
    if kind == "market":
        closing = pd.read_parquet(E.verified(setup["data"]["closing-labels"]))
        assert closing[E.C.KEYS].equals(data[E.C.KEYS])
        labels = closing.loc[train.index, "q_close"].to_numpy(np.float32)
        initial = np.log(train.q.to_numpy(float))
        train = train.assign(lead_minutes=(train.post_hhmm // 100 - 10) * 60 + train.post_hhmm % 100)
        test = test.assign(lead_minutes=(test.post_hhmm // 100 - 10) * 60 + test.post_hhmm % 100)
        numeric = numeric + ["lead_minutes"]
        params, rounds = E.MARKET_PARAMS, E.MARKET_ROUNDS
        objective = E.market_objective(sizes, labels)
    else:
        labels = train.won.to_numpy(float)
        params = {**FIXED_PARAMS, "boost_from_average": False, "metric": "None"}
        rounds = E.F.ROUNDS
        objective = E.O.conditional_objective(sizes, labels)
    maps, observed = category_maps(train, categorical)
    spec = {
        "numeric": numeric, "categorical": categorical,
        "cat_maps": maps, "observed_categories": observed,
    }
    names = numeric + categorical
    x, xt = design_matrix(train, spec), design_matrix(test, spec)
    dataset = lgb.Dataset(
        x, label=labels, init_score=initial, feature_name=names,
        categorical_feature=list(range(len(numeric), len(names))),
    )
    model = lgb.train({**params, "objective": objective, "seed": 1}, dataset, num_boost_round=rounds)
    scores = model.predict(xt, raw_score=True, num_threads=1)
    assert model.current_iteration() == rounds and np.isfinite(scores).all()
    model_path = path / "model.txt"
    model.save_model(str(model_path))
    replay = lgb.Booster(model_file=str(model_path)).predict(xt, raw_score=True, num_threads=1)
    np.testing.assert_array_equal(scores, replay)
    prediction = path / "predictions.parquet"
    test[E.FIELDS].assign(raw_score=scores).to_parquet(prediction, index=False)
    E.write(path / "encoder.json", spec)
    E.write(receipt_path, {
        "training_through": str(train.race_date.max())[:10],
        "forecast_year": 2023, "registration_sha": registration_sha,
        "model": E.as_ref(model_path), "prediction": E.as_ref(prediction),
    })
    E.emit("calibration_fit_done", kind=kind)


def current_112(rows):
    values = []
    for seed in (1, 2, 3):
        directory = E.T._saved_dir("jrdb-feature-probe182", "C112", 2023, seed)
        spec = E.read(directory / "feature_spec.json")
        assert spec["training_cutoff"] == "2022-12-31"
        booster = lgb.Booster(model_file=str(directory / "model.txt"))
        values.append(booster.predict(design_matrix(rows, spec), num_threads=1))
    return np.mean(values, axis=0)


def weight_from_2023(registration_sha):
    setup = E.registration()
    data = pd.read_parquet(E.verified(setup["data"]["training"]))
    test = data.loc[data.year.eq(2023)].reset_index(drop=True)
    assert test.race_id.nunique() == 2248
    arrays = {}
    for kind in ("winner", "market"):
        meta = E.read(BASE / kind / "result.json")
        assert meta["registration_sha"] == registration_sha and meta["training_through"] < "2023-01-01"
        E.verified(meta["model"])
        values = pd.read_parquet(E.verified(meta["prediction"]))
        assert test[E.FIELDS].equals(values[E.FIELDS])
        arrays[kind] = values.raw_score.to_numpy(float)
    sizes = E.O.sizes_from_ids(test.race_id.to_numpy())
    adjusted = E.O.probabilities(
        arrays["winner"] + E.CORRECTION_WEIGHT * F.movement(arrays["market"], test.q.to_numpy(float), sizes),
        sizes,
    )
    raw = (1 - E.CONDITIONAL_WEIGHT) * current_112(test) + E.CONDITIONAL_WEIGHT * adjusted
    winner = test.won.to_numpy(bool)

    def loss(exponent):
        return float(-np.log(E.O.probabilities(exponent * np.log(raw), sizes)[winner]).mean())

    chosen = minimize_scalar(loss, bounds=(0.5, 2.0), method="bounded")
    assert chosen.success
    evidence = {
        "calibration_year": 2023, "calibration_races": int(winner.sum()),
        "calibration_forecast_training_cutoff": "2022-12-31",
        "exponent": float(chosen.x),
        "calibration_nll_before": loss(1.0), "calibration_nll_after": loss(chosen.x),
        "winner_seeds_for_calibration": 1, "market_seeds_for_calibration": 1,
        "C112_seeds_for_calibration": 3,
    }
    return evidence


def apply(frame, win, exponent):
    sizes = E.O.sizes_from_ids(frame.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    total = np.add.reduceat(win, starts)
    adjusted = E.O.probabilities(exponent * np.log(win), sizes) * np.repeat(total, sizes)
    outside = np.maximum.reduceat(adjusted, starts) > 1
    return np.where(np.repeat(outside, sizes), win, adjusted), int(outside.sum())
