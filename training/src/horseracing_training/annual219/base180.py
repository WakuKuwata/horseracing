"""180 の基礎ヘッド(win77・win100・top2・top3)の年次版の学習。

固定された `source_exclusive180.runner.fit_one` は提供年 2019〜2026 と対象年の行 > 0 を要求するので、2027 年版を作れない。
ここでは同じ部品(`_eligible`・`features_for`・`category_maps`・`design_matrix`・`FIXED_PARAMS`・`ROUNDS`)で、
提供年とデータの終端を引数で受ける。学習の行 = 提供年より前 かつ データの終端以前。

- 提供年 2026・データの終端 2025-12-31 で回すと、本番の 2026 年版と同じバイト(model.txt・predictions.parquet・feature_spec.json)になる(G1)。
- 提供年 2027 では対象年の行が無いので、予測のファイルは作らない。
- feature_spec.json は従来の形(year = 提供年・training_cutoff = データの終端)。年次の項目は annual.json に書く。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180 import runner as R
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, require

SCHEMA = "annual219-base180-v1"
TRAIN_FROM = "2007-01-01"
KEEP = (
    "race_id",
    "horse_id",
    "horse_number",
    "race_date",
    "won",
    "finish_order",
    "result_status",
    "odds",
    "field_size",
)


def seeds(head):
    return 15 if head.startswith("win") else 3


def split(frame, *, serving_year, data_through):
    """学習の行と対象年の行。対象年の行は、データの終端が対象年の前日以前のときだけ使う(2026 の再現用)。"""
    require(type(serving_year) is int and 2019 <= serving_year <= 2030, "ANNUAL_YEAR_INVALID")
    through = dt.date.fromisoformat(data_through)
    require(through < dt.date(serving_year, 1, 1), "ANNUAL_DATA_AFTER_SERVING_START")
    frame = R._eligible(frame)
    dates = pd.to_datetime(frame.race_date)
    require(dates.ge(TRAIN_FROM).all(), "ANNUAL_ROWS_BEFORE_WINDOW")
    train = frame.loc[dates.dt.year.lt(serving_year) & dates.le(pd.Timestamp(through))].copy()
    target = frame.loc[dates.dt.year.eq(serving_year)].copy()
    require(pd.to_datetime(train.race_date).max().date() <= through, "FUTURE_TRAINING")
    return train, target


def fit(frame, *, head, seed, serving_year, data_through, output, rows_file_sha, smoke=False):
    require(
        head in R.HEADS and type(seed) is int and 1 <= seed <= seeds(head), "ANNUAL_FIT_NOT_DEFINED"
    )
    train, target = split(frame, serving_year=serving_year, data_through=data_through)
    require(len(train) >= (100 if smoke else 50000), "FIT_DATA_INSUFFICIENT")
    numeric, categorical = R.features_for(head)
    columns = numeric + categorical
    require(set(columns) <= set(frame), "FIT_FEATURES_MISSING")
    store = ArtifactStore(output)
    require(not any(store.root.iterdir()), "ANNUAL_OUTPUT_NOT_EMPTY")
    maps, observed = R.category_maps(train, categorical)
    model = {
        "numeric": numeric,
        "categorical": categorical,
        "cat_maps": maps,
        "observed_categories": observed,
    }
    params = {**R.FIXED_PARAMS, "seed": seed}
    if head.startswith("win"):
        labels = train.won.to_numpy(float)
    else:
        cutoff = 2 if head == "top2" else 3
        labels = (train.result_status.eq("finished") & train.finish_order.le(cutoff)).to_numpy(
            float
        )
    started = time.monotonic()
    dataset = lgb.Dataset(
        R.design_matrix(train, model),
        label=labels,
        feature_name=columns,
        categorical_feature=list(range(len(numeric), len(columns))),
        free_raw_data=True,
    )
    booster = lgb.train(params, dataset, num_boost_round=R.ROUNDS)
    raw = booster.model_to_string().encode()
    store.write_bytes("model.txt", raw)
    record = {
        "schema_version": SCHEMA,
        "head": head,
        "seed": seed,
        "serving_year": serving_year,
        "model_vintage": serving_year,
        "data_through": data_through,
        "training_last_race_date": str(pd.to_datetime(train.race_date).max().date()),
        "train_from": TRAIN_FROM,
        "training_rows": len(train),
        "target_rows": len(target),
        "rows_file_sha": rows_file_sha,
        "source_contract_sha": CONTRACT_SHA,
        "runtime": R.runtime(),
        "params": params,
        "rounds": R.ROUNDS,
        "actual_iterations": booster.current_iteration(),
        "numeric": numeric,
        "categorical": categorical,
        "cat_maps": maps,
        "observed_categories": observed,
        "model_sha": hashlib.sha256(raw).hexdigest(),
        "smoke": smoke,
    }
    if len(target):
        keep = [c for c in KEEP if c in target]
        xt = R.design_matrix(target, model)
        values = np.asarray(booster.predict(xt, num_threads=1), float)
        again = lgb.Booster(model_str=raw.decode()).predict(xt, num_threads=1)
        require(
            np.isfinite(values).all() and np.allclose(values, again, atol=1e-12, rtol=0),
            "SAVED_NATIVE_PARITY_FAILED",
        )
        prediction = target[keep].copy()
        prediction["p_raw"] = values
        prediction["seed"] = seed
        store.write_parquet("predictions.parquet", prediction)
        record["prediction_file_sha"] = R.file_sha(store.path("predictions.parquet"))
    store.write_json(
        "feature_spec.json",
        {
            "features": columns,
            "cat_maps": maps,
            "head": head,
            "year": serving_year,
            "seed": seed,
            "training_cutoff": data_through,
            "source_contract_sha": CONTRACT_SHA,
        },
    )
    record["feature_spec_sha"] = R.file_sha(store.path("feature_spec.json"))
    record["elapsed_seconds"] = round(time.monotonic() - started, 1)
    record["annual_sha"] = identity_sha({k: v for k, v in record.items() if k != "elapsed_seconds"})
    store.write_json("annual.json", record)
    return record
