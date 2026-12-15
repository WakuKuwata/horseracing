"""Fit winner-only candidates with archived, chronological teacher forecasts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS, design_matrix

import calibration
import teachers
from teachers import E, F, OUT

REG = OUT / "registration.json"
CURRENT = E.OUT / "relative-report.json"
ARMS = {"rank_only": ("rank",), "gap_only": ("gap",), "both": ("rank", "gap")}
SEEDS = (1, 2, 3)


def register():
    teachers.complete()
    current = E.read(CURRENT)
    E.verified(current["prediction"])
    native112 = [
        E.as_ref(E.T._saved_dir("jrdb-feature-probe182", "C112", 2023, seed) / name)
        for seed in SEEDS for name in ("feature_spec.json", "model.txt")
    ]
    E.write(REG, {
        "status": "REGISTERED_BEFORE_CANDIDATE_WINNER_FITS",
        "winner_code_sha": E.sha(__file__),
        "calibration_code_sha": E.sha(Path(calibration.__file__)),
        "source": E.as_ref(E.REGISTRATION),
        "teacher_registration": E.as_ref(teachers.REG),
        "teacher_receipts": {
            kind: E.as_ref(OUT / "teachers" / kind / "complete.json") for kind in teachers.KINDS
        },
        "current_204": E.as_ref(CURRENT),
        "calibration_C112": native112,
        "calibration": {"fit_year": 2023, "forecast_train_end": 2022, "objective": "winner NLL",
                        "exponent_range": [0.5, 2.0], "preserve_race_probability_mass": True},
        "arms": ARMS,
        "candidate_seeds": SEEDS,
        "current_seeds_by_year": E.SEEDS,
        "market_seeds": E.MARKET_SEEDS,
        "C112_and_market_movement_fixed": True,
        "conditional_weight": E.CONDITIONAL_WEIGHT,
        "market_correction_weight": E.CORRECTION_WEIGHT,
        "training_objective": "race-conditional winner cross-entropy",
        "rounds": E.F.ROUNDS,
        "parameters": FIXED_PARAMS,
    })


def registration():
    reg = E.read(REG)
    assert reg["winner_code_sha"] == E.sha(__file__)
    assert reg["calibration_code_sha"] == E.sha(Path(calibration.__file__))
    assert E.verified(reg["source"]) == E.REGISTRATION
    assert E.verified(reg["teacher_registration"]) == teachers.REG
    E.verified(reg["current_204"])
    for ref in [*reg["teacher_receipts"].values(), *reg["calibration_C112"]]:
        E.verified(ref)
    return reg, E.registration()


def joined_inputs(names, source):
    train = pd.read_parquet(E.verified(source["data"]["training"]))
    test = pd.read_parquet(E.verified(source["data"]["evaluation"]))
    teacher = teachers.complete()
    for name in names:
        feature = f"teacher_{name}"
        assert feature not in train and feature not in test
        oof = pd.read_parquet(teacher[name]["oof"])
        held = pd.read_parquet(teacher[name]["evaluation"])
        assert train[E.C.KEYS + ["year"]].equals(oof[E.C.KEYS + ["year"]])
        assert test[E.C.KEYS].equals(held[E.C.KEYS])
        assert oof[name].isna().equals(train.year.eq(2010))
        assert np.isfinite(held[name]).all()
        train[feature], test[feature] = oof[name], held[name]
    assert train.race_id.nunique() == 31356 and test.race_id.nunique() == 6249
    return train, test


def fit(arm):
    _, source = registration()
    reg_sha = E.sha(REG)
    names = ARMS[arm]
    train, test = joined_inputs(names, source)
    numeric = source["numeric"] + [f"teacher_{name}" for name in names]
    categorical = source["categorical"]
    schema = {
        "numeric": numeric, "categorical": categorical,
        "cat_maps": source["long_category_maps"],
        "observed_categories": source["long_observed_categories"],
    }
    x, xt = design_matrix(train, schema), design_matrix(test, schema)
    target = train.won.to_numpy(float)
    objective = E.O.conditional_objective(E.O.sizes_from_ids(train.race_id.to_numpy()), target)
    eval_sizes = E.O.sizes_from_ids(test.race_id.to_numpy())
    for seed in SEEDS:
        path = OUT / "fits" / arm / f"seed-{seed}"
        path.mkdir(parents=True, exist_ok=True)
        receipt_path = path / "result.json"
        if receipt_path.exists():
            receipt = E.read(receipt_path)
            assert receipt["registration_sha"] == reg_sha
            E.verified(receipt["model"])
            E.verified(receipt["prediction"])
            continue
        assert not any(path.iterdir()), f"UNCONFIRMED_FIT: {path}"
        E.write(path / "start.json", {"arm": arm, "seed": seed})
        E.emit("winner_fit_start", arm=arm, seed=seed)
        started = monotonic()
        names_all = numeric + categorical
        data = lgb.Dataset(
            x, label=target, feature_name=names_all,
            categorical_feature=list(range(len(numeric), len(names_all))),
        )
        model = lgb.train(
            {**FIXED_PARAMS, "metric": "None", "boost_from_average": False, "seed": seed, "objective": objective},
            data, num_boost_round=E.F.ROUNDS,
        )
        raw = model.predict(xt, raw_score=True, num_threads=1)
        assert model.current_iteration() == E.F.ROUNDS and np.isfinite(raw).all()
        model_path = path / "model.txt"
        model.save_model(str(model_path))
        replay = lgb.Booster(model_file=str(model_path)).predict(xt, raw_score=True, num_threads=1)
        np.testing.assert_array_equal(raw, replay)
        prediction = path / "predictions.parquet"
        test[E.FIELDS].assign(value=E.O.probabilities(raw, eval_sizes)).to_parquet(prediction, index=False)
        spec_path = path / "encoder.json"
        E.write(spec_path, schema)
        elapsed = monotonic() - started
        E.write(receipt_path, {
            "registration_sha": reg_sha, "arm": arm, "seed": seed, "rounds": E.F.ROUNDS,
            "model": E.as_ref(model_path), "prediction": E.as_ref(prediction),
            "encoder": E.as_ref(spec_path), "elapsed_seconds": elapsed, "native_replay_equal": True,
        })
        E.emit("winner_fit_done", arm=arm, seed=seed, seconds=elapsed)


def ensemble(arm, evaluation):
    values = []
    for seed in SEEDS:
        receipt = E.read(OUT / "fits" / arm / f"seed-{seed}" / "result.json")
        assert receipt["registration_sha"] == E.sha(REG) and (receipt["arm"], receipt["seed"]) == (arm, seed)
        E.verified(receipt["model"])
        E.verified(receipt["encoder"])
        predictions = pd.read_parquet(E.verified(receipt["prediction"]))
        assert predictions[E.FIELDS].equals(evaluation[E.FIELDS])
        values.append(predictions.value.to_numpy(float))
    return np.mean(values, axis=0)


def compare(frame, reference, alternatives):
    scored = {name: frame[E.FIELDS].assign(p_raw=frame[name]) for name in (reference, *alternatives)}
    return {name: E.compare_pair(scored[name], scored[reference]) for name in alternatives}


def evaluate():
    reg, source = registration()
    evaluation = pd.read_parquet(E.verified(source["data"]["evaluation"]))
    baseline = pd.read_parquet(E.verified(source["baseline"]))
    actual = pd.read_parquet(E.verified(E.read(E.verified(reg["current_204"]))["prediction"]))
    assert baseline[E.FIELDS].equals(evaluation[E.FIELDS]) and actual[E.FIELDS].equals(evaluation[E.FIELDS])
    short = E.short_parents(baseline, source["baseline_registration_sha"])
    long = E.predictions("long_win", baseline, range(1, 16))
    move = E.predictions("long_market", baseline, E.MARKET_SEEDS).mean(axis=0)
    candidates = {arm: ensemble(arm, evaluation) for arm in ARMS}
    calibration_audit = calibration.weight_from_2023(E.sha(REG))
    parts = {}
    skipped = {}
    for year, seed_count in E.SEEDS.items():
        use = evaluation.year.eq(year).to_numpy()
        frame = actual.loc[use, E.FIELDS].copy()
        sizes = E.O.sizes_from_ids(frame.race_id.to_numpy())
        contribution = baseline.loc[use, "p_raw"].to_numpy(float) - E.CONDITIONAL_WEIGHT * short[:seed_count, use].mean(axis=0)
        correction = E.CORRECTION_WEIGHT * F.movement(move[use], evaluation.loc[use, "q"].to_numpy(float), sizes)

        def mixture(parent):
            return contribution + E.CONDITIONAL_WEIGHT * E.O.probabilities(np.log(parent) + correction, sizes)

        frame["current"] = actual.loc[use, "long_market"]
        frame["matched_current"] = mixture(long[:len(SEEDS), use].mean(axis=0))
        np.testing.assert_allclose(frame.current, mixture(long[:seed_count, use].mean(axis=0)), rtol=0, atol=1e-12)
        for arm, parent in candidates.items():
            frame[arm] = mixture(parent[use])
        for reference, adjusted in (("current", "calibration_only"), ("matched_current", "matched_calibration")):
            frame[adjusted], count = calibration.apply(frame, frame[reference].to_numpy(float), calibration_audit["exponent"])
            skipped[f"{year}_{reference}"] = count
        assert frame.iloc[:, len(E.FIELDS):].apply(lambda s: s.gt(0) & s.le(1)).all().all()
        parts[str(year)] = frame
    parts["pooled"] = pd.concat(parts.values(), ignore_index=True)
    output = OUT / "paired-predictions.parquet"
    assert not output.exists()
    parts["pooled"].to_parquet(output, index=False)
    results = {}
    matched = {}
    for period, frame in parts.items():
        results[period] = compare(frame, "current", (*ARMS, "calibration_only"))
        if period in ("2026", "pooled"):
            matched[period] = compare(frame, "matched_current", (*ARMS, "matched_calibration"))
    E.write(OUT / "report.json", {
        "status": "COMPARED", "registration": E.as_ref(REG), "prediction": E.as_ref(output),
        "calibration": {**calibration_audit, "fallback_race_counts": skipped},
        "rows": len(evaluation), "races": evaluation.race_id.nunique(),
        "first_date": str(evaluation.race_date.min())[:10], "last_date": str(evaluation.race_date.max())[:10],
        "new_fits": {"teachers": 28, "winner_candidates": len(SEEDS) * len(ARMS), "calibration_replay": 2},
        "results": results, "seed_matched_diagnostic": matched,
    })
    E.emit("evaluation_done", report=str(OUT / "report.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "fit", "evaluate"))
    action = parser.parse_args().action
    if action == "register":
        register()
    elif action == "fit":
        registration()
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(fit, arm) for arm in ARMS]
            jobs += [pool.submit(calibration.fit, kind, E.sha(REG)) for kind in ("winner", "market")]
            for job in jobs:
                job.result()
    else:
        evaluate()
