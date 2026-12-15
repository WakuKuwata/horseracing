"""Recreate chronological 204 parent forecasts for learning the blend."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.jrdb_production204 import CALIBRATION_EXPONENT
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, category_maps, design_matrix

OUT = Path(__file__).resolve().parent
MARKET = OUT.parent / "sk-10am-market204"
OLD_CALIBRATION = OUT.parent / "sk-10am-finish-oof207"
PAIRED_208 = OUT.parent / "sk-10am-c112-retrain208" / "report.json"
sys.path.insert(0, str(MARKET))
import relative_evaluation as R  # noqa: E402

E = R.E
REG = OUT / "registration.json"
YEARS = (2021, 2022, 2023)
KINDS = ("winner", "market")
SEEDS = (1, 2, 3)
RIDGE = 0.003
FEATURES = ("max_q10", "log_field_size", "js_market_current")


def prepare():
    E.registration()
    pins = {}
    for year in YEARS:
        models = []
        for seed in SEEDS:
            folder = E.T._saved_dir("jrdb-feature-probe182", "C112", year, seed)
            spec = E.read(folder / "feature_spec.json")
            manifest = E.read(folder / "manifest.json")
            assert spec["training_cutoff"] == f"{year - 1}-12-31"
            assert manifest["model_sha"] == E.sha(folder / "model.txt")
            assert manifest["feature_spec_sha"] == E.sha(folder / "feature_spec.json")
            models.append({
                "model": E.as_ref(folder / "model.txt"), "schema": E.as_ref(folder / "feature_spec.json"),
            })
        pins[str(year)] = models
    old = E.read(OLD_CALIBRATION / "registration.json")
    assert E.verified(old["source"]) == E.REGISTRATION
    reused = {}
    for kind in KINDS:
        path = OLD_CALIBRATION / "calibration" / kind / "result.json"
        check = E.read(path)
        assert check["training_through"] < "2023-01-01" and check["forecast_year"] == 2023
        assert check["registration_sha"] == E.sha(OLD_CALIBRATION / "registration.json")
        E.verified(check["model"])
        E.verified(check["prediction"])
        reused[kind] = E.as_ref(path)
    E.write(REG, {
        "status": "REGISTERED_BEFORE_OOF_FITS",
        "parent_code_sha": E.sha(__file__),
        "blend_code_sha": E.sha(OUT / "blend.py"),
        "source": E.as_ref(E.REGISTRATION), "existing_2023_seed1": reused,
        "previous_calibration_registration": E.as_ref(OLD_CALIBRATION / "registration.json"),
        "eval_reference": E.as_ref(PAIRED_208),
        "old112_models": pins, "oof_years": YEARS, "seeds": SEEDS,
        "blend_features": FEATURES, "slope_l2": RIDGE,
        "fit_objective": "race winner NLL after fixed production calibration",
        "controlled_weight": E.CONDITIONAL_WEIGHT, "production_exponent": CALIBRATION_EXPONENT,
        "gate": "one race-wide sigmoid weight on 204, complement on old112",
        "deviation": "Jensen-Shannon divergence between 10am implied probabilities and current calibrated probabilities normalized by race",
        "timestamps": "Each OOF base learner uses years strictly earlier than the forecast year. Gate is frozen before 2024.",
    })


def registration():
    reg = E.read(REG)
    assert reg["parent_code_sha"] == E.sha(__file__)
    assert reg["blend_code_sha"] == E.sha(OUT / "blend.py")
    assert E.verified(reg["source"]) == E.REGISTRATION
    return reg


def fit(year, kind):
    reg, source = registration(), E.registration()
    data = pd.read_parquet(E.verified(source["data"]["training"]))
    train = data.loc[data.year.lt(year)].copy()
    test = data.loc[data.year.eq(year)].reset_index(drop=True)
    assert train.year.max() == year - 1 and train.race_date.max() < test.race_date.min()
    numeric, categorical = source["numeric"], source["categorical"]
    sizes = E.O.sizes_from_ids(train.race_id.to_numpy())
    initial = None
    if kind == "market":
        closing = pd.read_parquet(E.verified(source["data"]["closing-labels"]))
        assert closing[E.C.KEYS].equals(data[E.C.KEYS])
        labels = closing.loc[train.index, "q_close"].to_numpy(np.float32)
        initial = np.log(train.q.to_numpy(float))
        for frame in (train, test):
            frame["lead_minutes"] = (frame.post_hhmm // 100 - 10) * 60 + frame.post_hhmm % 100
        numeric = numeric + ["lead_minutes"]
        params, rounds = E.MARKET_PARAMS, E.MARKET_ROUNDS
        objective = E.market_objective(sizes, labels)
    else:
        labels = train.won.to_numpy(float)
        params = {**FIXED_PARAMS, "boost_from_average": False, "metric": "None"}
        rounds = E.F.ROUNDS
        objective = E.O.conditional_objective(sizes, labels)
    maps, observed = category_maps(train, categorical)
    names = numeric + categorical
    spec = {"numeric": numeric, "categorical": categorical, "cat_maps": maps, "observed_categories": observed}
    x, xt = design_matrix(train, spec), design_matrix(test, spec)
    for seed in SEEDS:
        if year == 2023 and seed == 1:
            meta = E.read(E.verified(reg["existing_2023_seed1"][kind]))
            old = lgb.Booster(model_file=str(E.verified(meta["model"])))
            previous = pd.read_parquet(E.verified(meta["prediction"]))
            assert previous[E.FIELDS].equals(test[E.FIELDS]) and old.feature_name() == names
            np.testing.assert_array_equal(old.predict(xt, raw_score=True, num_threads=1), previous.raw_score)
            E.emit("reused_oof_fit", year=year, kind=kind, seed=seed)
            continue
        path = OUT / "fits" / str(year) / kind / str(seed)
        path.mkdir(parents=True, exist_ok=True)
        receipt = path / "result.json"
        if receipt.exists():
            record = E.read(receipt)
            assert record["registration_sha"] == E.sha(REG)
            E.verified(record["model"])
            E.verified(record["prediction"])
            continue
        assert not any(path.iterdir()), f"UNCONFIRMED_FIT: {path}"
        E.write(path / "start.json", {"year": year, "kind": kind, "seed": seed})
        E.emit("oof_fit_start", year=year, kind=kind, seed=seed)
        start = monotonic()
        dataset = lgb.Dataset(
            x, label=labels, init_score=initial, feature_name=names,
            categorical_feature=list(range(len(numeric), len(names))),
        )
        model = lgb.train({**params, "objective": objective, "seed": seed}, dataset, num_boost_round=rounds)
        raw = model.predict(xt, raw_score=True, num_threads=1)
        assert model.current_iteration() == rounds and np.isfinite(raw).all()
        model_path = path / "model.txt"
        model.save_model(str(model_path))
        replay = lgb.Booster(model_file=str(model_path)).predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(raw, replay)
        prediction = path / "predictions.parquet"
        test[E.FIELDS].assign(raw_score=raw).to_parquet(prediction, index=False)
        E.write(receipt, {
            "training_through": str(train.race_date.max())[:10],
            "training_races": len(sizes), "forecast_year": year, "kind": kind, "seed": seed,
            "registration_sha": E.sha(REG), "rounds": rounds, "replay_equal": True,
            "model": E.as_ref(model_path), "prediction": E.as_ref(prediction),
        })
        E.emit("oof_fit_done", year=year, kind=kind, seed=seed, seconds=monotonic() - start)


def read_oof(reg, year, kind, test):
    values = []
    for seed in SEEDS:
        if year == 2023 and seed == 1:
            meta = E.read(E.verified(reg["existing_2023_seed1"][kind]))
            assert meta["registration_sha"] == E.sha(E.verified(reg["previous_calibration_registration"]))
        else:
            meta = E.read(OUT / "fits" / str(year) / kind / str(seed) / "result.json")
            assert meta["registration_sha"] == E.sha(REG) and (meta["kind"], meta["seed"]) == (kind, seed)
        assert meta["forecast_year"] == year and meta["training_through"] < f"{year}-01-01"
        E.verified(meta["model"])
        frame = pd.read_parquet(E.verified(meta["prediction"]))
        assert frame[E.FIELDS].equals(test[E.FIELDS])
        values.append(frame.raw_score.to_numpy(float))
    return values


def make_oof():
    reg, source = registration(), E.registration()
    data = pd.read_parquet(E.verified(source["data"]["training"]))
    forecasts = []
    for year in YEARS:
        rows = data.loc[data.year.eq(year)].reset_index(drop=True)
        sizes = E.O.sizes_from_ids(rows.race_id.to_numpy())
        winner = read_oof(reg, year, "winner", rows)
        movement = np.mean(read_oof(reg, year, "market", rows), axis=0)
        parent = np.mean([E.O.probabilities(x, sizes) for x in winner], axis=0)
        p204 = E.O.probabilities(
            np.log(parent) + E.CORRECTION_WEIGHT * R.movement(movement, rows.q.to_numpy(float), sizes),
            sizes,
        )
        p112 = []
        for refs in reg["old112_models"][str(year)]:
            spec = E.read(E.verified(refs["schema"]))
            assert spec["training_cutoff"] < f"{year}-01-01" and len(spec["features"]) == 112
            model = lgb.Booster(model_file=str(E.verified(refs["model"])))
            p112.append(model.predict(design_matrix(rows, spec), num_threads=1))
        forecasts.append(rows[E.FIELDS + ["q"]].assign(p112=np.mean(p112, axis=0), p204=p204, year=year))
    oof = pd.concat(forecasts, ignore_index=True)
    assert oof.race_id.nunique() == 6747 and oof.race_date.max() < "2024-01-01"
    assert not (OUT / "out-of-fold.parquet").exists()
    oof.to_parquet(OUT / "out-of-fold.parquet", index=False)
    E.emit("oof_ready", races=oof.race_id.nunique(), rows=len(oof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "fit", "make-oof"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "fit":
        registration()
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(fit, year, kind) for year in YEARS for kind in KINDS]
            for job in jobs:
                job.result()
    else:
        make_oof()
