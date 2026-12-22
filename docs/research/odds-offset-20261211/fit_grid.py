"""Reproduce the archived deep PL fits with an explicit reference coefficient."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fit_d import OUT as PRIOR
from fit_d import PREV, YEARS, abc, m, read, write

GRID = dict(D=0.0, E=0.15, F=0.30, G=0.45, H=0.55, A=0.65, I=0.80, J=1.0)
OUT = PRIOR.with_name("odds-offset-20261211-v1")
K, P = abc.KEY, abc.PROB


def offset(rows, coefficient):
    ref = rows.ref_win.astype(float)
    center = ref.groupby(rows.race_id).transform("mean")
    return coefficient * (ref - center).fillna(0).to_numpy()


def fit_year(year):
    profile = m.PROFILES["deep"]
    matrices, train, tune, test, labels, spec = m._prepared(profile["window"], year)
    reg = m._STATE["reg"]
    numeric = reg["variants"]["pace_and_workout"]
    columns = numeric + m.CATEGORIES
    positions = [(reg["universe"] + m.CATEGORIES).index(f) for f in columns]
    train_x, tune_x, test_x = [matrix[:, positions] for matrix in matrices]
    old = PREV / str(year) / "A"
    dates = dict(
        training_rows=len(train),
        training_first_day=train.race_date.min(),
        training_last_day=train.race_date.max(),
        calibration_rows=len(tune),
        calibration_year=year - 1,
        calibration_last=tune.race_date.max(),
    )
    baseline = read(old / "run.json")
    assert all(baseline[k] == v for k, v in dates.items())
    assert (
        dates["training_last_day"]
        < tune.race_date.min()
        <= dates["calibration_last"]
        < str(year)
    )
    assert test.race_date.str.startswith(str(year)).all()
    assert test[K].equals(pd.read_parquet(old / "predictions.parquet", columns=K))
    assert np.array_equal(offset(train, 0.65), m._offset(train))
    for arm in "ADEFGHIJ":
        c = GRID[arm]
        folder = OUT / str(year) / arm
        objective_name = "reference_residual" if c else "equal_steps"
        ranks, objective = m._weighted_objective(
            train, objective_name, profile["half_life_years"], year
        )
        dataset = m.lgb.Dataset(
            train_x,
            label=ranks,
            init_score=offset(train, c) if c else None,
            feature_name=columns,
            categorical_feature=m.CATEGORIES,
        )
        params = {
            k: profile[k]
            for k in ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")
        }
        booster = m.lgb.train(
            {**m.rank.PARAMS, "objective": objective, **params},
            dataset,
            num_boost_round=profile["trees"],
        )
        calibrated = booster.predict(tune_x, raw_score=True, num_threads=1) + offset(
            tune, c
        )
        temps = m._temperatures(calibrated, tune, profile["calibration"])
        raw = booster.predict(test_x, raw_score=True, num_threads=1)
        values = m._marginals(raw + offset(test, c), labels[0], temps)
        store = m.ArtifactStore(folder)
        store.write_bytes("model.txt", booster.model_to_string().encode())
        restored = m.lgb.Booster(model_file=str(folder / "model.txt"))
        np.testing.assert_array_equal(
            raw, restored.predict(test_x, raw_score=True, num_threads=1)
        )
        store.write_json(
            "model-inputs.json",
            {**spec, "numeric": numeric, "temperatures": temps, "reference_offset": c},
        )
        model_spec = read(folder / "model-inputs.json")
        assert model_spec == dict(
            read(old / "model-inputs.json"), temperatures=temps, reference_offset=c
        )
        store.write_parquet(
            "predictions.parquet",
            pd.concat([test[K], pd.DataFrame(values, columns=P)], axis=1),
        )
        if arm in "AD":
            base = (PREV if arm == "A" else PRIOR) / str(year) / arm
            assert abc.sha(folder / "model.txt") == abc.sha(base / "model.txt")
            assert model_spec == read(base / "model-inputs.json")
            np.testing.assert_array_equal(
                values, pd.read_parquet(base / "predictions.parquet")[P].values
            )
        write(
            folder / "run.json",
            dict(
                arm=arm,
                year=year,
                coefficient=c,
                objective=objective_name,
                **dates,
                temperatures=temps,
                trees=booster.current_iteration(),
                hashes={f.name: abc.sha(f) for f in folder.iterdir() if f.is_file()},
            ),
        )
        print(year, arm, c, flush=True)
        del dataset, booster, restored
    m._STATE["cache"].clear()


if __name__ == "__main__":
    previous = read(PREV / "design.json")
    reg, base = abc.setup()
    assert base == previous["recipe"] and previous["trainer_sha"] == abc.sha(
        Path(m.__file__)
    )
    assert abc.sha(abc.SRC / "features.parquet") == previous["source_sha"]
    assert reg["variants"]["pace_and_workout"] == previous["features"]["A"]
    for root in (PREV, PRIOR):
        for name, h in read(root / "results.json")["hashes"].items():
            assert abc.sha(root / name) == h, name
    OUT.mkdir(exist_ok=False)
    write(
        OUT / "design.json",
        dict(
            period=previous["period"],
            coefficients=GRID,
            profile=m.PROFILES["deep"],
            source_sha=previous["source_sha"],
            trainer_sha=previous["trainer_sha"],
            fit_sha=abc.sha(Path(__file__)),
            inputs={d.name: abc.sha(d / "results.json") for d in (PREV, PRIOR)},
            features=reg["variants"]["pace_and_workout"],
            categorical=m.CATEGORIES,
            plan="Train 2016..Y-2, calibrate Y-1, predict Y. Refit A and D as exact checks. Frozen T15 flat and all flat cohorts. Win top 3, gap >=3, EV>1.20; (1.50,2], >2, >2 gap>=5. Separate JRA and JRDB. Annual, through 2023 and 2024 onward. Day bootstrap and paired delta vs A. Track tickets entering and leaving, match early volume. Exploratory.",
        ),
    )
    with ProcessPoolExecutor(max_workers=2, initializer=abc.initialize) as pool:
        list(pool.map(fit_year, reversed(YEARS)))
