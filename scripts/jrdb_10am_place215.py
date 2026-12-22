"""Chronological tests of a JRDB 10am place-odds correction to production 204."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from scripts.jrdb_feature_probe181.evaluate import FIELDS, compare
from scripts.jrdb_race_probe190 import objective as O

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
OUT = ROOT / "sk-10am-place215"
REG = OUT / "registration.json"
FROZEN = OUT / "frozen.json"
BASE_REF = ROOT / "sk-race-linear212/report.json"
OOF_REF = ROOT / "sk-10am-blend209/blend-model.json"
SED = ROOT / "jrdb-candidates/sed-2010-20261101.parquet"
MARKET = ROOT / "sk-10am-market204/registration.json"
ARMS = ("all_runners", "non_favorites")
STRENGTHS = (0.0, 0.10, 0.25, 0.5, 0.75, 1.0)
RIDGE = 0.02
BOUND = 0.30
CALIBRATION = 1.045513
KEYS = ["race_id", "horse_id"]
FEATURES = (
    "centered_log_place_to_win_support",
    "place_rank_gain",
    "log_gap_x_centered_win_support",
    "log_gap_x_log_field_size",
)


def ref(path):
    with Path(path).open("rb") as stream:
        return {
            "path": str(path),
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def verify(reference):
    path = Path(reference["path"])
    assert ref(path) == reference, f"REGISTERED_ARTIFACT_CHANGED:{path.name}"
    return path


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def register():
    OUT.mkdir(exist_ok=True)
    oof = read(OOF_REF)["oof"]
    held = read(BASE_REF)["prediction"]
    inputs = read(MARKET)["data"]
    for reference in (oof, held, inputs["training"], inputs["evaluation"]):
        verify(reference)
    write(
        REG,
        {
            "code": ref(Path(__file__).resolve()),
            "oof_parent_data": oof,
            "oof_parent_model": ref(OOF_REF),
            "unmodified_204_evaluation": held,
            "held_reference_report": ref(BASE_REF),
            "matching_204_training": inputs["training"],
            "matching_204_evaluation": inputs["evaluation"],
            "sed_export": ref(SED),
            "odds_at": "JRDB SED 10am historical archive win and place; place used as a relative quote",
            "features": FEATURES,
            "fit": "bounded race conditional ridge correction to existing calibrated 204 composite",
            "ridge": RIDGE,
            "bound": BOUND,
            "arms": ARMS,
            "strengths": STRENGTHS,
            "favorite_definition": "every runner tied for lowest 10am win odds; their raw probabilities stay fixed",
            "missing_data": "entire race fallback if any 10am place quote is missing or invalid",
            "strength_selection": "shared smallest strength minimizing race-weighted mean winner NLL across both arms and 2022/2023",
            "folds": {"2022": [2021], "2023": [2021, 2022]},
            "final_training_years": [2021, 2022, 2023],
            "final_calibration": CALIBRATION,
            "metric": "existing paired race winner NLL and raw horse-level quality, race-day 99% bootstrap",
        },
    )


def registered():
    data = read(REG)
    assert verify(data["code"]) == Path(__file__).resolve()
    return data


def with_place(rows, source):
    raw = pd.read_parquet(
        verify(source),
        columns=KEYS + ["horse_number", "day", "odds10_win", "odds10_place"],
    )
    assert not rows.duplicated(KEYS).any()
    relevant = raw.loc[
        pd.MultiIndex.from_frame(raw[KEYS]).isin(pd.MultiIndex.from_frame(rows[KEYS]))
    ]
    priced = rows.merge(
        relevant, on=KEYS, how="left", suffixes=("", "_sed"), validate="one_to_one"
    )
    assert priced[FIELDS].equals(rows[FIELDS].reset_index(drop=True))
    assert priced.horse_number.eq(priced.horse_number_sed).all()
    assert pd.to_datetime(priced.day).eq(pd.to_datetime(priced.race_date)).all()
    np.testing.assert_array_equal(
        priced.odds.to_numpy(float), priced.odds10_win.to_numpy(float)
    )
    return priced


def design_values(rows):
    race = rows.race_id
    odds = rows.odds.astype(float)
    place = rows.odds10_place.astype(float)
    valid = (np.isfinite(place) & place.ge(1)).groupby(race).transform("all")
    # A quote is used solely as a relative signal within its own pool.
    place = place.where(valid, odds)
    logwin = -np.log(odds)
    loggap = -np.log(place) - logwin
    centered_gap = loggap - loggap.groupby(race).transform("mean")
    centered_win = logwin - logwin.groupby(race).transform("mean")
    rank_gain = (odds.groupby(race).rank() - place.groupby(race).rank()) / (
        rows.field_size - 1
    )
    return np.column_stack(
        (
            centered_gap,
            rank_gain,
            centered_gap * centered_win,
            centered_gap * np.log(rows.field_size),
        )
    ), valid.to_numpy(bool)


class Corrector:
    def __init__(self, rows, base, arm, valid):
        self.base = np.asarray(base, dtype=float)
        sizes = O.sizes_from_ids(rows.race_id.to_numpy())
        self.won, self.sizes, self.starts = O.validate_labels(
            rows.won.to_numpy(float), sizes
        )
        assert ((self.base > 0) & (self.base <= 1)).all()
        self.winners = self.won.astype(bool)
        self.mass = self.spread(self.sum(self.base))
        self.favorite = rows.odds.eq(
            rows.odds.groupby(rows.race_id).transform("min")
        ).to_numpy()
        mask = valid & (~self.favorite if arm == "non_favorites" else True)
        self.mutable = mask & self.spread(self.sum(mask.astype(int)) > 1)
        self.active_base = np.where(self.mutable, self.base, 0.0)
        self.active_mass = self.spread(self.sum(self.active_base))
        self.active_winner = self.spread(
            self.sum(self.mutable & self.winners).astype(bool)
        )

    def sum(self, values):
        return np.add.reduceat(values, self.starts)

    def spread(self, values):
        return np.repeat(values, self.sizes)

    def predict(self, delta):
        weights = self.active_base * np.exp(delta)
        denominator = self.spread(self.sum(weights))
        scale = np.divide(
            self.active_mass,
            denominator,
            out=np.ones_like(denominator),
            where=denominator > 0,
        )
        adjusted = np.where(self.mutable, weights * scale, self.base)
        fallback = self.spread(np.maximum.reduceat(adjusted, self.starts) > 1)
        return np.where(fallback, self.base, adjusted), fallback

    def nll(self, raw):
        return float(-np.log((raw / self.mass)[self.winners]).mean())

    def likelihood(self, beta, design):
        bounded = np.tanh((design @ beta) / BOUND)
        raw, fallback = self.predict(BOUND * bounded)
        active_probability = np.divide(
            raw,
            self.active_mass,
            out=np.zeros_like(raw),
            where=self.mutable,
        )
        # When a fixed favorite wins the loss is constant in the correction parameters.
        derivative = np.where(
            self.mutable & self.active_winner & ~fallback,
            (active_probability - self.won) * (1 - bounded**2),
            0.0,
        )
        return (
            self.nll(raw) + 0.5 * RIDGE * (beta @ beta),
            (derivative @ design) / len(self.sizes) + RIDGE * beta,
        )


def calibrate(rows, exponent):
    base = 0.352 * rows.p112.to_numpy(float) + 0.648 * rows.p204.to_numpy(float)
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    mass = np.repeat(np.add.reduceat(base, starts), sizes)
    raw = mass * O.probabilities(exponent * np.log(base), sizes)
    fallback = np.repeat(np.maximum.reduceat(raw, starts) > 1, sizes)
    return np.where(fallback, base, raw)


def fit(corrector, values, valid):
    means = values[valid].mean(axis=0)
    scales = values[valid].std(axis=0).clip(min=1e-6)
    design = ((values - means) / scales).clip(-6, 6)
    result = minimize(
        corrector.likelihood,
        np.zeros(values.shape[1]),
        args=(design,),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-14},
    )
    assert result.success and np.max(np.abs(result.jac)) < 1e-6
    return {
        "mean": means.tolist(),
        "std": scales.tolist(),
        "coefficients": result.x.tolist(),
    }


def adjustment(values, model):
    design = ((values - model["mean"]) / model["std"]).clip(-6, 6)
    return BOUND * np.tanh((design @ model["coefficients"]) / BOUND)


def train():
    reg = registered()
    parent = read(verify(reg["oof_parent_model"]))
    assert parent["oof"] == reg["oof_parent_data"]
    assert read(verify(parent["registration"]))["oof_years"] == [2021, 2022, 2023]
    data = with_place(
        pd.read_parquet(verify(reg["oof_parent_data"])), reg["sed_export"]
    )
    original = pd.read_parquet(
        verify(reg["matching_204_training"]), columns=FIELDS + ["year"]
    )
    assert data[FIELDS].equals(
        original.loc[original.year.ge(2021), FIELDS].reset_index(drop=True)
    )
    assert set(data.year) == {2021, 2022, 2023} and data.race_id.nunique() == 6747
    folds = {}
    total = np.zeros(len(STRENGTHS))
    for year in (2022, 2023):
        before = data.loc[data.year.lt(year)].copy()
        held = data.loc[data.year.eq(year)].copy()
        inner = Corrector(
            before, calibrate(before, 1), ARMS[0], np.ones(len(before), dtype=bool)
        )
        alpha = minimize_scalar(
            lambda value: inner.nll(calibrate(before, value)),
            bounds=(0.5, 2),
            method="bounded",
        )
        assert alpha.success
        learn_base, held_base = calibrate(before, alpha.x), calibrate(held, alpha.x)
        x_before, ok_before = design_values(before)
        x_held, ok_held = design_values(held)
        fold = {
            "alpha": float(alpha.x),
            "train_races": before.race_id.nunique(),
            "validation_races": held.race_id.nunique(),
            "arms": {},
        }
        for arm in ARMS:
            control = Corrector(held, held_base, arm, ok_held)
            model = fit(
                Corrector(before, learn_base, arm, ok_before), x_before, ok_before
            )
            delta = adjustment(x_held, model)
            scores = [control.nll(control.predict(s * delta)[0]) for s in STRENGTHS]
            total += np.asarray(scores) * len(control.sizes)
            fold["arms"][arm] = {
                "nll": dict(zip(map(str, STRENGTHS), scores)),
                "model": model,
            }
        folds[str(year)] = fold
    ix = next(i for i, value in enumerate(total) if value <= total.min() + 1e-10)
    base = calibrate(data, CALIBRATION)
    values, valid = design_values(data)
    write(
        FROZEN,
        {
            "status": "FROZEN_BEFORE_HELD_EVALUATION",
            "registration": ref(REG),
            "strength": STRENGTHS[ix],
            "folds": folds,
            "train_races": int(data.race_id.nunique()),
            "training_place_rows": int(data.odds10_place.ge(1).sum()),
            "strength_selection_nll": dict(
                zip(
                    map(str, STRENGTHS),
                    (
                        total
                        / (
                            len(ARMS)
                            * sum(f["validation_races"] for f in folds.values())
                        )
                    ).tolist(),
                )
            ),
            "models": {
                name: fit(Corrector(data, base, name, valid), values, valid)
                for name in ARMS
            },
        },
    )


def evaluate():
    reg = registered()
    frozen = read(FROZEN)
    assert verify(frozen["registration"]) == REG
    held = with_place(
        pd.read_parquet(verify(reg["unmodified_204_evaluation"])), reg["sed_export"]
    )
    expected = pd.read_parquet(verify(reg["matching_204_evaluation"]), columns=FIELDS)
    assert (
        held[FIELDS].equals(expected)
        and held.race_id.nunique() == 6249
        and len(held) == 85515
    )
    values, valid = design_values(held)
    base = held.current.to_numpy(float)
    data = held[FIELDS + ["q", "current", "odds10_place"]].copy()
    data["morning_favorite"] = held.odds.eq(
        held.odds.groupby(held.race_id).transform("min")
    )
    fallbacks = {}
    for arm in ARMS:
        corrector = Corrector(held, base, arm, valid)
        delta = frozen["strength"] * adjustment(values, frozen["models"][arm])
        predicted, fallback = corrector.predict(delta)
        if frozen["strength"] == 0:
            predicted = base.copy()
        if arm == "non_favorites":
            np.testing.assert_array_equal(
                predicted[corrector.favorite], base[corrector.favorite]
            )
        np.testing.assert_allclose(
            corrector.sum(predicted), corrector.sum(base), rtol=0, atol=1e-12
        )
        assert (predicted > 0).all() and (predicted <= 1).all()
        data[arm] = predicted
        fallbacks[arm] = int(fallback[corrector.starts].sum())
    output = OUT / "paired-predictions.parquet"
    assert not output.exists()
    data.to_parquet(output, index=False)
    years = pd.to_datetime(data.race_date).dt.year
    results = {}
    pairs = [(arm, "current") for arm in ARMS] + [("non_favorites", "all_runners")]
    for year in ("2024", "2025", "2026", "pooled"):
        subset = data if year == "pooled" else data.loc[years.eq(int(year))]
        forecasts = {
            arm: subset[FIELDS].assign(p_raw=subset[arm]) for arm in (*ARMS, "current")
        }
        results[year] = {}
        for candidate, baseline in pairs:
            report = compare(forecasts[candidate], forecasts[baseline], bootstrap=True)
            results[year][f"{candidate}_vs_{baseline}"] = {
                key: report[key]
                for key in (
                    "candidate",
                    "control",
                    "delta_nll",
                    "ci_low",
                    "ci_high",
                    "raw_quality_pass",
                    "improvement_supported",
                )
            }
    write(
        OUT / "report.json",
        {
            "status": "COMPARED",
            "registration": ref(REG),
            "frozen": ref(FROZEN),
            "prediction": ref(output),
            "races": int(held.race_id.nunique()),
            "rows": len(held),
            "place_races_complete": int(held.loc[valid].race_id.nunique()),
            "tied_morning_favorite_races": int(
                data.groupby("race_id").morning_favorite.sum().gt(1).sum()
            ),
            "strength": frozen["strength"],
            "out_of_range_fallback_races": fallbacks,
            "results": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "train": train, "evaluate": evaluate}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
