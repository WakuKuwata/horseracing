"""Refit hurdle models with pre-anchor course and field-composition weights."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_transfer as prior


c, study, training, deploy = prior.c, prior.study, prior.training, prior.deploy
KEYS, CONTROL = prior.KEYS, prior.CONTROL
OUT = study.OUT.with_name("stable-goal-hurdle-context-weights-20261204-v1")
CANDIDATE = "pre_anchor_context_weights"
RIDGE = 0.12
TEMPER = 0.5
WEIGHT_LIMITS = (0.5, 2.0)
CONTEXT = (
    "distance",
    "open_race",
    "field_size",
    "age",
    "debut_share",
    "established_share",
    "mean_experience",
    "experience_spread",
)
VENUES = tuple(range(1, 11))


def _context(rows):
    starts = rows.jump_starts.fillna(0).clip(0, 20).astype(float)
    group = rows.assign(
        _debut=starts.eq(0),
        _established=starts.ge(3),
        _experience=starts,
    ).groupby("race_id", sort=False)
    races = group.agg(
        race_date=("race_date", "first"),
        venue=("venue", "first"),
        distance=("distance", "first"),
        open_race=("open_race", "first"),
        field_size=("race_date", "size"),
        age=("age", "mean"),
        debut_share=("_debut", "mean"),
        established_share=("_established", "mean"),
        mean_experience=("_experience", "mean"),
        experience_spread=("_experience", "std"),
    )
    sizes = training.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    c.require(
        races.field_size.tolist() == sizes.tolist() and races.venue.isin(VENUES).all(),
        "HURDLE_CONTEXT_WEIGHTS_INVALID_FIELDS",
    )
    return races


def _matrix(races):
    basic = races[list(CONTEXT)].to_numpy(float, na_value=np.nan)
    venues = races.venue.to_numpy(int)[:, None] == np.array(VENUES)[None, :]
    return np.column_stack((basic, venues))


def _weights(learn, calibrate):
    history, recent = _context(learn), _context(calibrate)
    names = [*CONTEXT, *(f"venue_{v}" for v in VENUES)]
    plain = _matrix(history)
    x = np.vstack((plain, _matrix(recent)))
    median = np.nanmedian(x, axis=0)
    c.require(np.isfinite(median).all(), "HURDLE_CONTEXT_WEIGHTS_EMPTY_COLUMN")
    x = np.where(np.isfinite(x), x, median)
    spread = np.maximum(x.std(axis=0), 0.2)
    design = np.column_stack((np.ones(len(x)), ((x - median) / spread).clip(-5, 5)))
    is_recent = np.arange(len(x)) >= len(history)
    priority = np.where(is_recent, 0.5 / len(recent), 0.5 / len(history))
    penalty = np.r_[0.0, np.full(len(names), RIDGE)]

    def objective(coefficient):
        logit = design @ coefficient
        value = np.dot(priority, np.logaddexp(0.0, logit) - is_recent * logit)
        value += 0.5 * np.dot(penalty, coefficient**2)
        gradient = design.T @ (priority * (expit(logit) - is_recent))
        gradient += penalty * coefficient
        return value, gradient

    fitted = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    c.require(
        fitted.success and np.isfinite(fitted.x).all(), "HURDLE_CONTEXT_WEIGHTS_FIT"
    )
    ratio = np.exp(TEMPER * design[: len(history)] @ fitted.x).clip(*WEIGHT_LIMITS)
    year = history.race_date.str[:4]
    starters = history.field_size.to_numpy()
    race_mass = pd.Series(ratio * starters, index=history.index)
    normalizer = history.field_size.groupby(year).transform("sum") / race_mass.groupby(
        year
    ).transform("sum")
    weight = ratio * normalizer.to_numpy()
    c.require(
        np.isfinite(weight).all() and (weight > 0).all(),
        "HURDLE_CONTEXT_WEIGHTS_INVALID",
    )
    np.testing.assert_allclose(
        pd.Series(weight * starters, index=history.index).groupby(year).sum(),
        history.field_size.groupby(year).sum(),
        atol=1e-10,
        rtol=0,
    )
    actual = np.repeat(weight, starters)
    effective = actual.sum() ** 2 / np.square(actual).sum()
    return (
        actual,
        history.reset_index().assign(weight=weight),
        {
            "past_fit_races": len(history),
            "recent_reference_races": len(recent),
            "recent_reference_window": [recent.race_date.min(), recent.race_date.max()],
            "normalized_weights": [float(weight.min()), float(weight.max())],
            "effective_runner_fraction": float(effective / len(learn)),
            "class_balanced_logloss": float(
                fitted.fun - 0.5 * np.dot(penalty, fitted.x**2)
            ),
            "fixed_year_training_mass": True,
            "coefficient": dict(
                zip(("intercept", *names), fitted.x.tolist(), strict=True)
            ),
        },
    )


def _fit(parts, rows, numeric, recipe, store, control):
    event = rows.race_date.map(study.prior._anchor)
    forecasts = np.full((len(rows), 3), np.nan)
    receipts = {}
    for anchor, (learn, tune, fold) in parts.items():
        selected = event.eq(anchor)
        if not selected.any():
            continue
        weight, by_race, diagnostic = _weights(learn, tune)

        def fixed_weights(fitting_rows, sizes, starts, day, setting):
            c.require(
                fitting_rows is learn
                and setting is None
                and day == anchor
                and sizes.sum() == len(weight)
                and len(starts) == len(by_race),
                "HURDLE_CONTEXT_WEIGHTS_WRONG_WINDOW",
            )
            return weight

        with patch.object(study.prior, "_weights", fixed_weights):
            model, spec = study.prior._fit(learn, tune, numeric, recipe, anchor, {})
        target = rows.loc[selected]
        predicted = study._predict(model, target, spec)
        np.testing.assert_array_equal(
            predicted,
            study._predict(model, target.assign(**deploy.PRICE_MUTATION), spec),
        )
        if not receipts:
            # Verify that the fixed rank-training path reproduces the signed control at unit weights.
            check, spec_control = study.prior._fit(
                learn, tune, numeric, recipe, anchor, {}
            )
            np.testing.assert_array_equal(
                study._predict(check, target, spec_control), control[selected]
            )
        weight_path = store.write_parquet(f"weights/{anchor}.parquet", by_race)
        receipts[str(anchor)] = {
            "fold": fold,
            "domain_weights": diagnostic,
            "race_weights_sha": c.file_sha(weight_path),
            "model": study.prior._persist_fit(store, CANDIDATE, anchor, model, spec),
        }
        forecasts[selected] = predicted
        print(CANDIDATE, anchor, target.race_id.nunique(), flush=True)
    c.require(np.isfinite(forecasts).all(), "HURDLE_CONTEXT_WEIGHTS_COVERAGE")
    return forecasts, receipts


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (prior, study, training, study.prior, deploy)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    archive, rows, reference, origin, morning_ids, recipe, source, events = prior._load(
        pins
    )
    control = prior.replay.old._array(reference, CONTROL)
    years = rows.race_date.str[:4]
    saved = rows.race_id.isin(morning_ids)
    panels = {
        "all_366_reused": rows.race_date.notna(),
        **{year: years.eq(year) for year in ("2023", "2024", "2025", "2026")},
        "saved_morning_reused": saved,
    }
    plan = c.seal(
        {
            "hypothesis": "Within each historical year, give more weight to course and experience combinations similar to the most recent pre-anchor year. Preserve each historical year's total fitting mass.",
            "adaptive_domain_predictors": [*CONTEXT, *(f"venue_{v}" for v in VENUES)],
            "domain_labels": "Historical training race versus already observed calibration race; uses no outcomes in the domain fit",
            "race_ratio_exponent": TEMPER,
            "ridge": RIDGE,
            "ratio_limits_before_year_normalization": list(WEIGHT_LIMITS),
            "prediction_inputs": recipe["numeric"],
            "reference": recipe["adopted_witness_sha"],
            "provenance": pins.copy(),
            "reused_panel_race_ids": {
                key: sorted(set(rows.race_id[mask])) for key, mask in panels.items()
            },
            "independent_final_race_ids": [],
            "same_day_odds_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    forecasts, models = _fit(
        study._fit_parts(archive),
        rows,
        recipe["numeric"],
        recipe["original_recipe"],
        store,
        control,
    )
    raw = {
        name: study._score(rows.loc[mask], forecasts[mask], control[mask])
        for name, mask in panels.items()
        if mask.any()
    }
    raw_path = store.write_parquet(
        "raw-predictions.parquet",
        study._frame(rows, {CONTROL: control, CANDIDATE: forecasts}),
    )
    original_rows = rows.loc[saved].reset_index(drop=True)
    _, cards, available = prior._saved_input(original_rows, events, source, pins)
    # Use the same signed v7 replay contract as the previous experiment. Only the input probabilities vary.
    swapped, release_sha = prior._correct(
        {CONTROL: control[saved], prior.CANDIDATE: forecasts[saved]},
        original_rows,
        cards,
        origin,
        pins,
    )
    corrected = {
        name.replace(prior.CANDIDATE, CANDIDATE): prob for name, prob in swapped.items()
    }
    comparison = {
        name: study._score(original_rows, corrected[f"{CANDIDATE}_v7"], corrected[name])
        for name in ("production_v7", f"{CONTROL}_v7")
    }
    corrected_path = store.write_parquet(
        "saved-morning-predictions.parquet",
        study._frame(
            original_rows,
            {CONTROL: control[saved], CANDIDATE: forecasts[saved], **corrected},
        ),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "candidate_actual_half_year_refits": len(models),
                "unit_weight_exact_control_check_refits": 1,
                "fixed_hypotheses_tested": 1,
                "historical_reference": "The signed 366-race half-year forecast, reproduced at unit weights for the first fold",
                "raw": raw,
                "models": models,
                "saved_morning": {
                    "release_sha": release_sha,
                    "known_v7_exactly_reproduced": True,
                    "source_receipts": available,
                    "comparisons": comparison,
                },
                "same_day_odds_mutation_bitwise": True,
                "independent_final_races": 0,
                "disposition": "No new final evidence; improvements must be independently verified before adoption",
                "deployment_changed": False,
                "source_hashes": pins,
                "prediction_files": {
                    p.name: c.file_sha(p) for p in (raw_path, corrected_path)
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
