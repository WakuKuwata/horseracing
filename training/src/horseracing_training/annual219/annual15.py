"""annual15(10 時の 204 の勝ち馬の頭・15 seed)の年次版の学習。

固定された `artifacts/sk-10am-annual15-20261124/experiment.py` は YEAR = 2026 と行数を定数で持ち、
seed 1〜3 は walk-forward の expanding の学習(同じ手順)を流用している。
ここでは同じ部品(登録の pins・`read_rows`・`schema`・`design_matrix`・PARAMS・条件付きロジット)を使い、
提供年とデータの終端を引数で受ける。学習の行 = 2010 年から 提供年の前年 かつ データの終端以前。

提供年 2026・データの終端 2025-12-31 で回すと、本番が読む 2026 年版
(seed 1〜3 = walk-forward の fits/2026/expanding・seed 4〜15 = annual15 の fits)と model.txt・predictions.parquet が同じバイトになる(G1)。
提供年 2027 では対象年の行が無いので予測のファイルは作らない。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import runpy
import time
from functools import cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.contract import require

SCHEMA = "annual219-annual15-v1"
ROOT = Path(__file__).resolve().parents[4]
CODE = ROOT / "artifacts/sk-10am-annual15-20261124/experiment.py"
FIRST_YEAR = 2010


@cache
def parts():
    g = runpy.run_path(str(CODE))
    plan = g["registration"]()  # 固定された実験の pins の確認をそのまま通す
    return g, plan


def rows(serving_year, data_through):
    g, plan = parts()
    early = g["EARLY"]
    train = early["read_rows"](plan, FIRST_YEAR, serving_year - 1)
    train = train.loc[pd.to_datetime(train.race_date).le(pd.Timestamp(data_through))].reset_index(
        drop=True
    )
    held = early["read_rows"](plan, serving_year, serving_year) if serving_year <= 2026 else None
    return train, held


def fit(*, seed, serving_year, data_through, output):
    g, plan = parts()
    E, O, W, early = g["E"], g["O"], g["W"], g["EARLY"]
    require(type(seed) is int and 1 <= seed <= 15, "ANNUAL_SEED_INVALID")
    require(type(serving_year) is int and 2019 <= serving_year <= 2030, "ANNUAL_YEAR_INVALID")
    through = dt.date.fromisoformat(data_through)
    require(through < dt.date(serving_year, 1, 1), "ANNUAL_DATA_AFTER_SERVING_START")
    output = Path(output)
    require(output.is_dir() and not any(output.iterdir()), "ANNUAL_OUTPUT_NOT_EMPTY")
    started = time.monotonic()
    train, held = rows(serving_year, data_through)
    require(len(train) >= 50000 and str(train.race_date.max()) <= data_through, "FUTURE_TRAINING")
    if held is not None:
        require(
            train.race_date.max() < held.race_date.min()
            and not set(train.race_id) & set(held.race_id),
            "ANNUAL_TRAIN_TARGET_OVERLAP",
        )
    spec = early["schema"](plan, train)
    names = spec["numeric"] + spec["categorical"]
    labels = train.won.to_numpy(float)
    objective = O.conditional_objective(O.sizes_from_ids(train.race_id.to_numpy()), labels)
    dataset = lgb.Dataset(
        design_matrix(train, spec),
        label=labels,
        feature_name=names,
        categorical_feature=list(range(len(spec["numeric"]), len(names))),
    )
    model = lgb.train(
        {**plan["parameters"], "objective": objective, "seed": seed},
        dataset,
        num_boost_round=g["ROUNDS"],
    )
    require(model.current_iteration() == g["ROUNDS"], "ACTUAL_ROUNDS_DIFFER")
    model.save_model(str(output / "model.txt"))
    (output / "feature-spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, sort_keys=True) + "\n"
    )
    record = {
        "schema_version": SCHEMA,
        "seed": seed,
        "serving_year": serving_year,
        "model_vintage": serving_year,
        "data_through": data_through,
        "train_start": str(train.race_date.min()),
        "training_last_race_date": str(train.race_date.max()),
        "train_rows": len(train),
        "train_races": int(train.race_id.nunique()),
        "rounds": g["ROUNDS"],
        "parameters": plan["parameters"],
        "registration_sha": E.sha(g["REG"]),
        "model_sha": hashlib.sha256((output / "model.txt").read_bytes()).hexdigest(),
        "feature_spec_sha": hashlib.sha256((output / "feature-spec.json").read_bytes()).hexdigest(),
    }
    if held is not None and len(held):
        xt = design_matrix(held, spec)
        raw = model.predict(xt, raw_score=True, num_threads=1)
        require(np.isfinite(raw).all(), "INVALID_PREDICTION")
        replay = lgb.Booster(model_file=str(output / "model.txt"))
        np.testing.assert_array_equal(raw, replay.predict(xt, raw_score=True, num_threads=1))
        held[E.FIELDS].assign(
            parent=O.probabilities(raw, O.sizes_from_ids(held.race_id.to_numpy()))
        ).to_parquet(output / "predictions.parquet", index=False)
        record["prediction_file_sha"] = hashlib.sha256(
            (output / "predictions.parquet").read_bytes()
        ).hexdigest()
    record["annual_sha"] = identity_sha(record)
    record["elapsed_seconds"] = round(time.monotonic() - started, 1)
    (output / "annual.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return record, spec
