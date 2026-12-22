"""Test the incremental history-lane signal in a small joint probability residual."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_history_slot_mix as slot
from . import stable_goal_dirt_srb_lane as lane

c, flat, fitting, parent, replay = (
    slot.c,
    slot.flat,
    slot.fitting,
    slot.parent,
    slot.native,
)
KEYS, LABELS, HEADS = slot.KEYS, slot.LABELS, slot.HEADS
ROOT = slot.prior
TRANSPORT = slot.rank.transport
OUT = lane.OUT.with_name("stable-goal-dirt-srb-lane-residual-20261205-v1")
ARMS = ("current", "minimal_residual", "lane_residual")
COVARIATES = ("relative_idm_rank", "form_early_pos_frac_mean3")
FIRST = "2025-01-01"
LAG = 7
CAP, RIDGE = 0.18, 0.025


def _source(pins):
    read, table = flat.production._doc, flat.production._table
    roots = read(ROOT.OUT / "raw-report.json", "report_sha", pins)
    root_registration = read(
        ROOT.OUT / "fit-registration.json", "registration_sha", pins
    )
    lane_inputs = read(lane.OUT / "inputs.json", "inputs_sha", pins)
    lane_registration = read(lane.OUT / "registration.json", "registration_sha", pins)
    lane_results = read(lane.OUT / "raw-report.json", "report_sha", pins)
    features = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    c.require(
        roots["registration_sha"] == root_registration["registration_sha"]
        and roots["same_day_quotes_mutation_bitwise"]
        and root_registration["candidates"][ROOT.CURRENT] == "2016-01-01"
        and lane_inputs["base_inputs_sha"] == features["inputs_sha"]
        and lane_registration["inputs_sha"] == lane_inputs["inputs_sha"]
        and lane_results["registration_sha"] == lane_registration["registration_sha"]
        and lane_inputs["same_day_and_future_history_mutation_bitwise"],
        "DIRT_LANE_RESIDUAL_SOURCE",
    )
    incumbent = parent.earlier._models(pins)
    early = parent.earlier.early
    margin_anchors = {}
    for folder in (early.OUT, early.study.OUT):
        recipe = read(folder / "registration.json", "registration_sha", pins)
        report = read(folder / "report.json", "report_sha", pins)
        c.require(
            recipe["registration_sha"] == report["registration_sha"],
            "DIRT_LANE_RESIDUAL_MARGIN_ROOT",
        )
        batches = recipe["anchors"]
        periods = (
            batches
            if isinstance(batches, list)
            else [window for values in batches.values() for window in values]
        )
        margin_anchors.update({window["anchor"]: window for window in periods})
    for anchor, expected in roots["folds"].items():
        fold = read(ROOT.OUT / f"folds/{anchor}/receipt.json", "fold_sha", pins)
        c.require(
            fold == expected
            and fold["fit_registration"] == roots["registration_sha"]
            and anchor in incumbent
            and margin_anchors[anchor]["results_through"]
            <= fold["calibration"]["results_through"]
            < anchor,
            "DIRT_LANE_RESIDUAL_OOF",
        )
    output = {}
    canonical = [f"current_{head}" for head in HEADS]
    rename = {
        f"{ROOT.CURRENT}_{head}": key
        for head, key in zip(HEADS, canonical, strict=True)
    }
    for role, original_name, lane_name, witness_name, count in (
        (
            "archive",
            "dirt_archive_full.parquet",
            "archive.parquet",
            "archive.parquet",
            4880,
        ),
        (
            "saved",
            "dirt_original_morning.parquet",
            "morning.parquet",
            "saved-morning.parquet",
            60,
        ),
    ):
        raw = table(fitting.OUT / original_name, features["files"][original_name], pins)
        incumbent = table(ROOT.OUT / original_name, roots["files"][original_name], pins)
        mark = table(
            lane.OUT / "inputs" / lane_name, lane_inputs["files"][lane_name], pins
        )
        witness = table(
            lane.OUT / witness_name, lane_results["files"][witness_name], pins
        )
        data = flat._order(
            flat._join(incumbent.rename(columns=rename), raw, COVARIATES)
        )
        data = flat._join(data, mark, lane.FEATURES)
        pd.testing.assert_frame_equal(
            data[[*KEYS, *LABELS, *canonical]],
            flat._order(witness)[[*KEYS, *LABELS, *canonical]],
            check_dtype=False,
            check_exact=True,
        )
        c.require(data.race_id.nunique() == count, "DIRT_LANE_RESIDUAL_FIELDS")
        output[role] = data
    c.require(
        set(output["archive"].race_id).isdisjoint(output["saved"].race_id),
        "DIRT_LANE_RESIDUAL_DISTINCT_INPUTS",
    )
    return output


def _inputs(rows):
    head = [f"current_{name}" for name in HEADS]
    base = rows[head].to_numpy(float)
    panel = parent.scoring.Cohort(
        rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, base.T, strict=True)))
    )
    # Fractions and within-field rank use fixed scales, independent of outcomes.
    idm = rows.relative_idm_rank.to_numpy(float, na_value=np.nan)
    early_position = rows.form_early_pos_frac_mean3.to_numpy(float, na_value=np.nan)
    value = np.column_stack((base[:, 0], base[:, 1] - base[:, 0], idm, early_position))
    value[:, :2] = np.clip(4 * value[:, :2] - 0.4, -1, 1)
    value[:, 2:] = np.clip(2 * value[:, 2:] - 1, -1, 1)
    marks = rows[list(lane.FEATURES)].to_numpy(float, na_value=np.nan)
    c.require(
        np.all((np.abs(marks) <= 1.0) | np.isnan(marks)), "DIRT_LANE_RESIDUAL_MARKS"
    )
    return (
        panel,
        base,
        np.log(slot._exclusive(base)),
        np.nan_to_num(value),
        np.nan_to_num(marks),
    )


def _shift(features, coefficient):
    raw = features @ coefficient
    compact = np.tanh(raw / CAP)
    return np.column_stack((CAP * compact, np.zeros(len(raw)))), 1 - compact**2


def _fit(panel, reference, features):
    width = features.shape[1]

    def objective(parameter):
        delta, slope = _shift(features, parameter.reshape(width, 3))
        ranks = TRANSPORT._ranks(panel, reference + delta)
        loss, gradient = slot._loss(panel, ranks)
        pullback = TRANSPORT._pullback(panel, ranks, gradient)
        derivative = (features.T @ (pullback[:, :3] * slope)).ravel()
        return loss + RIDGE * np.dot(
            parameter, parameter
        ) / 2, derivative + RIDGE * parameter

    initial = np.zeros(width * 3)
    probe = np.linspace(-0.5, 0.5, len(initial))
    eps = 1e-5
    value, grad = objective(initial)
    num = (
        objective(initial + eps * probe)[0] - objective(initial - eps * probe)[0]
    ) / (2 * eps)
    np.testing.assert_allclose(grad @ probe, num, rtol=5e-4, atol=2e-8)
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-0.40, 0.40)] * len(initial),
        options={"maxiter": 65, "gtol": 1e-8, "ftol": 1e-13},
    )
    c.require(
        result.success and np.isfinite(result.x).all(), "DIRT_LANE_RESIDUAL_OPTIMIZER"
    )
    return result.x.reshape(width, 3), {
        "updates": int(result.nit),
        "baseline_loss": value,
        "fitted_loss": float(result.fun),
    }


def _predict(rows, coefficients):
    panel, base, reference, covariates, marks = _inputs(rows)
    fixed, extra = coefficients
    shift1, _ = _shift(covariates, fixed)
    shift2, _ = _shift(marks, extra)
    first = TRANSPORT._ranks(panel, reference + shift1).cumsum(axis=1)[:, :3]
    latter = TRANSPORT._ranks(panel, reference + shift1 + shift2).cumsum(axis=1)[:, :3]
    unsupported = np.repeat(
        ~np.logical_or.reduceat(marks.any(axis=1), panel.starts), panel.sizes
    )
    latter[unsupported] = first[unsupported]
    for probability in (base, first, latter):
        flat.p.Panel.check(panel, probability)
    forecasts = {
        f"{arm}_{name}": values[:, i]
        for arm, values in zip(ARMS, (base, first, latter), strict=True)
        for i, name in enumerate(HEADS)
    }
    return rows[[*KEYS, *LABELS]].assign(**forecasts)


def _fit_folds(archive, windows):
    evidence, results = {}, []
    for window in windows:
        anchor = window["anchor"]
        cutoff = (date.fromisoformat(anchor) - timedelta(days=LAG)).isoformat()
        fitting_rows = archive.loc[archive.race_date.le(cutoff)]
        matched = fitting._rows_for_fold(archive, window)
        c.require(
            fitting_rows.race_date.max() <= cutoff < anchor <= matched.race_date.min()
            and set(fitting_rows.race_id).isdisjoint(matched.race_id),
            "DIRT_LANE_RESIDUAL_SPLIT",
        )
        panel, _, reference, covariates, marks = _inputs(fitting_rows)
        fixed, ordinary = _fit(panel, reference, covariates)
        adjustment, _ = _shift(covariates, fixed)
        extra, enriched = _fit(panel, reference + adjustment, marks)
        coefficients = fixed, extra
        results.append(_predict(matched, coefficients))
        evidence[anchor] = {
            "training_last": fitting_rows.race_date.max(),
            "training_races": fitting_rows.race_id.nunique(),
            "evaluation_races": matched.race_id.nunique(),
            "minimal": ordinary,
            "additional_lane": enriched,
            "minimal_coefficients": fixed.tolist(),
            "added_lane_coefficients": extra.tolist(),
        }
        print(anchor, "two nested OOF coefficients fitted", flush=True)
    return flat._order(pd.concat(results, ignore_index=True)), coefficients, evidence


def _score(rows):
    return {
        reference: fitting.measure(rows, reference=reference, arms=ARMS)
        for reference in ARMS[:2]
    }


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (lane, slot, ROOT, fitting, replay, TRANSPORT)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    data = _source(pins)
    config = parent.train.policy()
    windows = [
        parent.train.period(anchor, config)
        for anchor in parent.ANCHORS
        if str(anchor) >= FIRST
    ]
    expected = data["archive"].loc[data["archive"].race_date.ge(FIRST)]
    plan = c.seal(
        {
            "hypothesis": "A small jointly proper-scored residual can isolate whether historical SRB lane observations add value even though the pace trees never split on them.",
            "learning": "Expanding signed OOF canonical margin50 forecasts through each halfyear anchor minus seven days. Fit base covariates, then freeze their logit correction before fitting a regularized incremental lane residual.",
            "arms": ARMS,
            "common_covariates": ["current_win", "current_exact_second", *COVARIATES],
            "lane_features": list(lane.FEATURES),
            "ridge": RIDGE,
            "per_block_logit_cap": CAP,
            "absolute_coefficient_bound": 0.40,
            "loss_scales_win_top2_place": slot.rank.LOSS_SCALES.tolist(),
            "windows": windows,
            "fit_label_lag": LAG,
            "archive_evaluation_races": expected.race_id.nunique(),
            "original_morning_races": 60,
            "genuinely_new_evaluation_races": 0,
            "same_day_jra_odds_in_predictors": False,
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    print("registered", plan["registration_sha"], flush=True)
    actual, coefficients, diagnostics = _fit_folds(data["archive"], windows)
    pd.testing.assert_frame_equal(
        actual[KEYS], expected[KEYS].reset_index(drop=True), check_dtype=False
    )
    morning = _predict(data["saved"], coefficients)
    pd.testing.assert_frame_equal(
        morning,
        _predict(data["saved"].assign(**parent.ODDS_PROBES), coefficients),
        check_exact=True,
    )
    files = {
        name: c.file_sha(store.write_parquet(name, frame))
        for name, frame in (
            ("archive-predictions.parquet", actual),
            ("saved-morning.parquet", morning),
        )
    }
    result = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "actual_coefficient_fits": 2 * len(diagnostics),
            "windows": diagnostics,
            "archive": _score(actual),
            "saved_morning": _score(morning),
            "by_year": {
                year: _score(part)
                for year, part in actual.groupby(actual.race_date.str[:4])
            },
            "same_day_odds_mutation_bitwise": True,
            "files": files,
        },
        "report_sha",
    )
    return store.write_json("raw-report.json", result)


def native(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    plan = read(store.root / "registration.json", "registration_sha", pins)
    raw = read(store.root / "raw-report.json", "report_sha", pins)
    c.require(
        raw["registration_sha"] == plan["registration_sha"], "DIRT_LANE_RESIDUAL_NATIVE"
    )
    file = "saved-morning.parquet"
    dirt = table(store.root / file, raw["files"][file], pins)
    base = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    file = "turf_original_morning.parquet"
    turf = table(fitting.OUT / file, base["files"][file], pins)
    _, witness, _ = replay.replay._witnesses(pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], witness["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    rows = flat._order(
        pd.concat(
            [dirt.assign(track_code=2), turf[dirt.columns].assign(track_code=1)],
            ignore_index=True,
        )
    )
    prediction, native = replay.run(rows, ARMS, ARMS[:2], pins)
    companion = prediction.loc[prediction.track_code.eq(1)]
    for stage in ("raw", "corrected"):
        expected = companion[
            [f"{stage}_{replay.replay.PUBLIC}_{head}" for head in HEADS]
        ].to_numpy()
        for arm in ARMS:
            np.testing.assert_array_equal(
                companion[[f"{stage}_{arm}_{head}" for head in HEADS]].to_numpy(),
                expected,
            )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": native,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", prediction)
                ),
                "turf_unchanged_bitwise": True,
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"fit": fit, "native": native}[args.action](args.output), flush=True)
