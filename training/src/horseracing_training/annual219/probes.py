"""C112(182)・P128(185)・CLR(190)の年次版の学習。

固定された各 runner の `fit_one` は年 2019〜2026・対象年の行 > 0 を要求する(`validate_job`・`fit_inputs`)。
ここでは同じ部品(`input_schema`・`_eligible`・`category_maps`・`design_matrix`・学習の設定・`native_predict`)を使い、
提供年とデータの終端を引数で受ける。3 つとも重みなし(C112 は重みの仕組みが無い・P128 と CLR は uniform)。

提供年 2026・データの終端 2025-12-31 で回すと、本番の 2026 年版と model.txt・predictions.parquet・feature_spec.json が同じバイトになる(G1)。
提供年 2027 では対象年の行が無いので予測のファイルは作らず、対象の集まりの要約(190)は空の集まりで書く。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import require

SCHEMA = "annual219-probe-v1"
MODULES = {
    "C112": "scripts.jrdb_feature_probe182.runner",
    "P128": "scripts.jrdb_feature_probe185.runner",
    "CLR": "scripts.jrdb_race_probe190.runner",
}
START_YEAR = 2007


def module(arm):
    require(arm in MODULES, "ANNUAL_ARM_NOT_DEFINED")
    return importlib.import_module(MODULES[arm])


def weight_audit(R, arm, train, cutoff):
    """185・190 の training_weights と同じ記録(重みなしの arm だけ)。validate_job を通らない年でも同じ形で書く。"""
    require(R.WEIGHT_DEFINITION[arm] == "uniform", "ANNUAL_WEIGHTED_ARM")
    dates = pd.to_datetime(train.race_date)
    require(
        len(train) > 0
        and dates.notna().all()
        and (dates <= cutoff).all()
        and (dates >= pd.Timestamp("2007-01-01")).all(),
        "WEIGHT_TRAINING_WINDOW_INVALID",
    )
    require(
        train.groupby("race_id", sort=False).race_date.nunique().eq(1).all(),
        "WEIGHT_RACE_DATE_CONFLICT",
    )
    values = np.ones(len(train), dtype=np.float64)
    return {
        "definition": R.WEIGHT_DEFINITION[arm],
        "cutoff": cutoff.date().isoformat(),
        "rows": len(values),
        "sha256_float64_le": hashlib.sha256(values.astype("<f8").tobytes()).hexdigest(),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "applied_to_dataset": False,
    }


def fit(reg, *, arm, seed, serving_year, data_through, output):
    R = module(arm)
    require(type(seed) is int and 1 <= seed <= 15, "ANNUAL_SEED_INVALID")
    require(type(serving_year) is int and 2019 <= serving_year <= 2030, "ANNUAL_YEAR_INVALID")
    through = dt.date.fromisoformat(data_through)
    require(through < dt.date(serving_year, 1, 1), "ANNUAL_DATA_AFTER_SERVING_START")
    store = ArtifactStore(output)
    require(not any(store.root.iterdir()), "ANNUAL_OUTPUT_NOT_EMPTY")
    started = time.monotonic()
    job = {"arm": arm, "year": serving_year, "seed": seed}
    data, numeric, categorical = R.input_schema(reg, arm)
    frame = R._eligible(pd.read_parquet(data["path"]))
    require(set(numeric + categorical + list(R.KEEP)) <= set(frame), "FIT_COLUMNS_MISSING")
    dates = pd.to_datetime(frame.race_date)
    require(dates.ge("2007-01-01").all(), "FIT_WINDOW_INVALID")
    train = frame.loc[
        dates.dt.year.between(START_YEAR, serving_year - 1) & dates.le(pd.Timestamp(through))
    ].copy()
    target = frame.loc[dates.dt.year.eq(serving_year)].copy()
    require(len(train) >= 50000, "FIT_DATA_INSUFFICIENT")
    require(
        pd.to_datetime(train.race_date).max().date() <= through
        and pd.to_datetime(train.race_date).min().year >= START_YEAR,
        "FUTURE_TRAINING",
    )
    maps, observed = R.category_maps(train, categorical)
    cutoff = pd.Timestamp(through)
    m = {
        "schema_version": SCHEMA,
        "job": job,
        "arm": arm,
        "year": serving_year,
        "seed": seed,
        "registration_sha": reg["registration_sha"],
        "rows_file_sha": data["file_sha"],
        "numeric": numeric,
        "categorical": categorical,
        "features": numeric + categorical,
        "cat_maps": maps,
        "observed_categories": observed,
        "runtime": R.runtime(),
        "train_from": f"{START_YEAR}-01-01",
        "training_cutoff": data_through,
        "source_contract_sha": R.CONTRACT_SHA,
        "training_rows": len(train),
        "target_rows": len(target),
        "train_keys_sha": R.ordered_keys_sha(train),
    }
    if arm == "CLR":
        recipe = R.recipe_for(arm)
        m.update(
            params={**recipe["params"], "seed": seed},
            rounds=recipe["rounds"],
            recipe=recipe,
            objective_profile=R.objective_profile(arm),
            training_group_profile=R.O.group_profile(train),
            target_group_profile=R.O.group_profile(target) if len(target) else None,
        )
    else:
        m.update(params={**R.FIXED_PARAMS, "seed": seed}, rounds=R.ROUNDS)
    if arm != "C112":
        m["training_weights"] = weight_audit(R, arm, train, cutoff)
    dataset = lgb.Dataset(
        R.design_matrix(train, m),
        label=train.won.to_numpy(float),
        feature_name=m["features"],
        categorical_feature=list(range(len(numeric), len(m["features"]))),
        free_raw_data=True,
    )
    params = dict(m["params"])
    if arm == "CLR" and arm in R.COND_ARMS:
        params["objective"] = R.O.conditional_objective(
            R.O.sizes_from_ids(train.race_id.to_numpy()), train.won.to_numpy(float)
        )
        params["metric"] = "None"
        params["boost_from_average"] = False
    booster = lgb.train(params, dataset, num_boost_round=m["rounds"])
    raw = booster.model_to_string().encode()
    store.write_bytes("model.txt", raw)
    if len(target):
        xt = R.design_matrix(target, m)

        def predict(b):
            return (
                R.native_predict(b, xt, target, arm)
                if arm == "CLR"
                else np.asarray(b.predict(xt, num_threads=1), dtype=float)
            )

        values, again = predict(booster), predict(lgb.Booster(model_str=raw.decode()))
        require(
            np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
            "INVALID_PREDICTION",
        )
        require(np.allclose(values, again, atol=1e-12, rtol=0), "NATIVE_SAVE_REPLAY_FAILED")
        prediction = target[list(R.KEEP)].copy()
        prediction["p_raw"] = values
        prediction["seed"] = seed
        store.write_parquet("predictions.parquet", prediction)
        m["target_keys_sha"] = R.ordered_keys_sha(target)
    keys = [
        "features",
        "numeric",
        "categorical",
        "cat_maps",
        "observed_categories",
        "job",
        "train_from",
        "training_cutoff",
        "source_contract_sha",
        "registration_sha",
    ]
    keys += [] if arm == "C112" else ["training_weights"]
    keys += (
        ["recipe", "objective_profile", "training_group_profile", "target_group_profile"]
        if arm == "CLR"
        else []
    )
    store.write_json("feature_spec.json", {k: m[k] for k in keys})
    m.update(
        model_sha=hashlib.sha256(raw).hexdigest(),
        actual_iterations=booster.current_iteration(),
        feature_spec_sha=R.file_sha(store.path("feature_spec.json")),
        serving_year=serving_year,
        model_vintage=serving_year,
        data_through=data_through,
        training_last_race_date=str(pd.to_datetime(train.race_date).max().date()),
    )
    if len(target):
        m["prediction_file_sha"] = R.file_sha(store.path("predictions.parquet"))
    m["annual_sha"] = identity_sha(m)
    m["elapsed_seconds"] = round(time.monotonic() - started, 1)
    store.write_json("annual.json", m)
    return m
