"""S+K(197・本番 201 の元)の年次版の学習。

固定された `scripts.jrdb_loop_probe197.fit.fit_one` は対象年の行 > 0 を要求し、出力先も研究用の場所に固定されている。
ここでは同じ部品(`schema`・`load`・`category_maps`・`design_matrix`・条件付きロジットの目的関数)で、
提供年・データの終端・出力先を引数で受ける。

提供年 2026・データの終端 2025-12-31 で回すと、本番が読む 2026 年版と model.txt・predictions.parquet が同じバイトになる(G1)。
提供年 2027 では対象年の行が無いので予測のファイルは作らない。
"""

from __future__ import annotations

import datetime as dt
import hashlib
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
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.contract import require

SCHEMA = "annual219-sk-v1"
ARM = "S+K"


def fit(frame, *, seed, serving_year, data_through, output):
    from scripts.jrdb_loop_probe197 import fit as F
    from scripts.jrdb_race_probe190 import objective as O

    require(type(seed) is int and 1 <= seed <= 15, "ANNUAL_SEED_INVALID")
    require(type(serving_year) is int and 2019 <= serving_year <= 2030, "ANNUAL_YEAR_INVALID")
    through = dt.date.fromisoformat(data_through)
    require(through < dt.date(serving_year, 1, 1), "ANNUAL_DATA_AFTER_SERVING_START")
    output = Path(output)
    require(output.is_dir() and not any(output.iterdir()), "ANNUAL_OUTPUT_NOT_EMPTY")
    started = time.monotonic()
    numeric, categorical = F.schema(ARM)
    dates = pd.to_datetime(frame.race_date)
    train = frame.loc[
        dates.dt.year.between(2007, serving_year - 1) & dates.le(pd.Timestamp(through))
    ]
    target = frame.loc[dates.dt.year.eq(serving_year)]
    require(len(train) >= 50000, "FIT_DATA_INSUFFICIENT")
    require(pd.to_datetime(train.race_date).max().date() <= through, "FUTURE_TRAINING")
    maps, observed = category_maps(train, categorical)
    model = {
        "numeric": numeric,
        "categorical": categorical,
        "features": numeric + categorical,
        "cat_maps": maps,
        "observed_categories": observed,
    }
    labels = train.won.to_numpy(float)
    dataset = lgb.Dataset(
        design_matrix(train, model),
        label=labels,
        feature_name=model["features"],
        categorical_feature=list(range(len(numeric), len(model["features"]))),
        free_raw_data=True,
    )
    params = {
        **FIXED_PARAMS,
        "metric": "None",
        "boost_from_average": False,
        "seed": seed,
        "objective": O.conditional_objective(O.sizes_from_ids(train.race_id.to_numpy()), labels),
    }
    booster = lgb.train(params, dataset, num_boost_round=F.ROUNDS)
    require(booster.current_iteration() == F.ROUNDS, "ACTUAL_ROUNDS_DIFFER")
    booster.save_model(str(output / "model.txt"))
    record = {
        "schema_version": SCHEMA,
        "arm": ARM,
        "seed": seed,
        "serving_year": serving_year,
        "model_vintage": serving_year,
        "data_through": data_through,
        "training_last_race_date": str(pd.to_datetime(train.race_date).max().date()),
        "rounds": F.ROUNDS,
        "features": model["features"],
        "n_numeric": len(numeric),
        "train_rows": len(train),
        "target_rows": len(target),
        "model_sha": hashlib.sha256((output / "model.txt").read_bytes()).hexdigest(),
    }
    if len(target):
        scores = booster.predict(design_matrix(target, model), raw_score=True, num_threads=1)
        p = O.probabilities(scores, O.sizes_from_ids(target.race_id.to_numpy()))
        require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "INVALID_PREDICTION")
        prediction = target[F.KEEP].copy()
        prediction["p_raw"] = p
        prediction["seed"] = seed
        prediction.to_parquet(output / "predictions.parquet", index=False)
        record["prediction_file_sha"] = hashlib.sha256(
            (output / "predictions.parquet").read_bytes()
        ).hexdigest()
    record["annual_sha"] = identity_sha(record)
    record["elapsed_seconds"] = round(time.monotonic() - started, 1)
    (output / "annual.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return record
