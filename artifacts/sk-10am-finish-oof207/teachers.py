"""Generate separate rank and gap predictions using only earlier race years."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix

OUT = Path(__file__).resolve().parent
FINISH = OUT.parent / "sk-10am-finish205"
sys.path.insert(0, str(FINISH))
import fit_finish as F  # noqa: E402

E = F.E
REG = OUT / "teacher-registration.json"
KINDS = ("rank", "gap")
ROUNDS = 90
PARAMS = {
    **FIXED_PARAMS, "objective": "huber", "metric": "None", "alpha": 0.9,
    "num_leaves": 31, "min_data_in_leaf": 500, "seed": 1,
}


def register():
    cfg, incumbent = F.registered()
    E.write(REG, {
        "code_sha": E.sha(__file__),
        "reference_registration": E.as_ref(E.REGISTRATION),
        "margin_labels": cfg["training_margins"],
        "data": incumbent["data"],
        "kinds": KINDS,
        "rank_target": "(official rank - 1)/(field size - 1), finished only",
        "gap_target": "log1p(seconds behind winner), nonnegative finished only",
        "missing_warmup_year": 2010,
        "oof_years": list(range(2011, 2024)),
        "eval_model_training_through": "2023-12-31",
        "rounds": ROUNDS, "parameters": PARAMS,
    })


def registration():
    reg = E.read(REG)
    assert reg["code_sha"] == E.sha(__file__)
    assert E.verified(reg["reference_registration"]) == E.REGISTRATION
    return reg, E.registration()


def fit(kind):
    reg, reference = registration()
    train = pd.read_parquet(E.verified(reg["data"]["training"]))
    test = pd.read_parquet(E.verified(reg["data"]["evaluation"]))
    margins = pd.read_parquet(E.verified(reg["margin_labels"]))
    assert margins[E.C.KEYS].equals(train[E.C.KEYS])
    numeric, categorical = reference["numeric"], reference["categorical"]
    assert not {"finish_order", "margin_sec", "result_status", "won"}.intersection(numeric + categorical)
    done = train.result_status.eq("finished")
    if kind == "rank":
        valid = done & train.finish_order.ge(1) & train.finish_order.le(train.field_size)
        values = (train.finish_order - 1) / (train.field_size - 1)
    else:
        valid = done & np.isfinite(margins.margin_sec) & margins.margin_sec.ge(0)
        values = np.log1p(margins.margin_sec.where(valid))
    oof = train[E.C.KEYS + ["year"]].copy()
    oof[kind] = np.nan
    output = OUT / "teachers" / kind
    output.mkdir(parents=True, exist_ok=True)
    for year in (*range(2011, 2024), "evaluation"):
        final = year == "evaluation"
        cutoff = 2024 if final else year
        lookback = train.year.lt(cutoff) & valid
        subset = train.loc[lookback]
        assert subset.year.max() < cutoff and len(subset) > 0
        use = None if final else train.year.eq(year)
        target = test if final else train.loc[use]
        assert pd.to_datetime(subset.race_date).max() < pd.to_datetime(target.race_date).min()
        fold = output / str(year)
        fold.mkdir(exist_ok=True)
        receipt_path = fold / "result.json"
        if receipt_path.exists():
            receipt = E.read(receipt_path)
            assert receipt["registration_sha"] == E.sha(REG)
            E.verified(receipt["model"])
            value = pd.read_parquet(E.verified(receipt["prediction"]))
            assert value[E.C.KEYS].equals(target[E.C.KEYS].reset_index(drop=True))
        else:
            assert not any(fold.iterdir())
            started = monotonic()
            E.write(fold / "start.json", {"kind": kind, "target_year": year})
            maps, observed = category_maps(subset, categorical)
            schema = {
                "numeric": numeric, "categorical": categorical,
                "cat_maps": maps, "observed_categories": observed,
            }
            feature_names = numeric + categorical
            x, xt = design_matrix(subset, schema), design_matrix(target, schema)
            ds = lgb.Dataset(
                x, label=values.loc[lookback].to_numpy(float), feature_name=feature_names,
                categorical_feature=list(range(len(numeric), len(feature_names))),
            )
            booster = lgb.train(PARAMS, ds, num_boost_round=ROUNDS)
            forecast = booster.predict(xt, num_threads=1)
            assert np.isfinite(forecast).all() and booster.current_iteration() == ROUNDS
            model_path = fold / "model.txt"
            booster.save_model(str(model_path))
            replay = lgb.Booster(model_file=str(model_path))
            np.testing.assert_array_equal(forecast, replay.predict(xt, num_threads=1))
            assert (target.race_id.str[:4].astype(int).ge(cutoff)).all()
            clipped = forecast.clip(0, 1) if kind == "rank" else forecast.clip(min=0)
            value = target[E.C.KEYS].reset_index(drop=True).assign(**{kind: clipped})
            path = fold / "predictions.parquet"
            value.to_parquet(path, index=False)
            E.write(fold / "encoder.json", schema)
            E.write(receipt_path, {
                "kind": kind, "target_year": year, "train_last": str(subset.race_date.max())[:10],
                "training_rows": len(subset), "target_rows": len(target),
                "model": E.as_ref(model_path), "prediction": E.as_ref(path),
                "encoder": E.as_ref(fold / "encoder.json"), "registration_sha": E.sha(REG),
            })
            E.emit("teacher_fit_done", kind=kind, target_year=year, seconds=monotonic() - started)
        if final:
            evaluation = value
        else:
            oof.loc[use, kind] = value[kind].to_numpy(float)
    assert oof[kind].isna().equals(oof.year.eq(2010))
    for tag, result in (("oof", oof), ("evaluation", evaluation)):
        path = output / f"{tag}.parquet"
        result.to_parquet(path, index=False)
    receipt = output / "complete.json"
    if not receipt.exists():
        E.write(receipt, {
            "oof": E.as_ref(output / "oof.parquet"),
            "evaluation": E.as_ref(output / "evaluation.parquet"),
            "registration_sha": E.sha(REG),
            "folds": 14,
        })
    else:
        proof = E.read(receipt)
        E.verified(proof["oof"])
        E.verified(proof["evaluation"])


def complete():
    registration()
    files = {}
    for kind in KINDS:
        receipt = E.read(OUT / "teachers" / kind / "complete.json")
        assert receipt["registration_sha"] == E.sha(REG)
        files[kind] = {key: E.verified(receipt[key]) for key in ("oof", "evaluation")}
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "fit"))
    if parser.parse_args().action == "register":
        register()
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(fit, name) for name in KINDS]
            for pending in jobs:
                pending.result()
