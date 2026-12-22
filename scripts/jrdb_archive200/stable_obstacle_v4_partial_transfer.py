"""Check how to retain the frozen hurdle hierarchy while improving runner win calibration."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_hierarchical_context as prior
from . import stable_v12_v4_joint_scores as objectives

ref, risk, common, source = prior.ref, prior.risk, prior.common, prior.reference
KEYS, HEADS, METRICS = prior.KEYS, prior.HEADS, prior.METRICS
FROZEN = "hierarchy_moderate"
PRIOR = ref.ROOT / "stable-obstacle-v4-hierarchical-context-20261202-v1"
ANCHORS = ("v4", FROZEN)
PENALTY = 0.12
WIN_PENALTY = 0.25
RECIPE = {
    "experience_only": {"family": "rank", "context": "experience", "loss": "rank"},
    "support_shrink": {"family": "rank", "context": "support", "loss": "rank"},
    "four_loss_experience": {
        "family": "rank",
        "context": "experience",
        "loss": "four",
    },
    "four_loss_support": {"family": "rank", "context": "support", "loss": "four"},
    "winner_balanced": {"family": "winner", "brier_weight": 1.0},
    "winner_brier_emphasis": {"family": "winner", "brier_weight": 3.0},
}
RUNNER_METRIC = "runner_win_brier"


def _context_meta(design, weights, races):
    _, groups, cells = design
    group_support, _ = prior._fit_categories(groups, weights, races)
    cell_support, _ = prior._fit_categories(cells, weights, races)
    return {
        "experience_scale": dict.fromkeys(group_support, 1.0),
        "context_scale": {
            key: float(np.sqrt(count / (count + 24.0)))
            for key, count in cell_support.items()
        },
    }


def _rank_matrix(design, meta, context):
    from scipy.sparse import csr_matrix, hstack

    features, groups, cells = design
    matrix = [
        csr_matrix(features),
        prior._block(features, groups, meta["experience_scale"], 0.8),
    ]
    if context == "support":
        matrix.append(prior._block(features, cells, meta["context_scale"], 0.65))
    return hstack(matrix, format="csr")


def _guarded_panel(panel, guard):
    return ref._panel(panel.rows.loc[guard].reset_index(drop=True), panel.p[guard])


def _fit_rank(panel, design, guard, recipe, meta):
    matrix = _rank_matrix(design, meta, recipe["context"])
    if recipe["loss"] == "rank":
        return ref.adjustment._fit(
            panel,
            matrix,
            guard / panel.sizes[panel.races],
            PENALTY,
        )
    return objectives._fit(
        _guarded_panel(panel, guard), matrix[guard], "runner_calibrated", PENALTY
    )


def _winner_geometry(panel, hierarchy, shape):
    field_size = panel.sizes[panel.races]
    fit_delta = (hierarchy[:, 0] - panel.p[:, 0]) * field_size
    return np.column_stack(
        (
            shape[:, 1],
            np.square(shape[:, 1]) - np.mean(np.square(shape[:, 1])),
            shape[:, 2],
            shape[:, 4],
            shape[:, 5],
            shape[:, 6],
            fit_delta,
        )
    )


def _race_sum(panel, values):
    return np.add.reduceat(values, panel.starts)


def _winner_prob(panel, hierarchy, shift):
    """Reallocate the first two positions while retaining exact race totals."""
    cap = hierarchy[:, 1]
    frac = np.divide(hierarchy[:, 0], cap, out=np.zeros_like(cap), where=cap > 0)
    score = logit(np.clip(frac, 1e-14, 1 - 1e-14)) + shift
    lo = np.minimum.reduceat(score, panel.starts) - 50.0
    hi = np.maximum.reduceat(score, panel.starts) + 50.0
    for _ in range(42):
        offset = (lo + hi) * 0.5
        probability = cap * expit(score - offset[panel.races])
        below = _race_sum(panel, probability) < 1.0
        lo = np.where(below, lo, offset)
        hi = np.where(below, offset, hi)
    fraction = expit(score - ((lo + hi) * 0.5)[panel.races])
    return cap * fraction, cap * fraction * (1.0 - fraction)


def _winner_loss(panel, hierarchy, geometry, theta, weights):
    truth = panel.rows.win.to_numpy(float)
    win, sensitivity = _winner_prob(panel, hierarchy, geometry @ theta)
    nll_weight, brier_weight = weights
    error = win - truth
    loss = -(truth * np.log(np.maximum(win, 1e-15))).sum() * nll_weight
    loss += brier_weight * (error @ error)
    derivative = brier_weight * 2.0 * error - nll_weight * truth / np.maximum(
        win, 1e-15
    )
    race_average = _race_sum(panel, derivative * sensitivity) / np.maximum(
        _race_sum(panel, sensitivity), 1e-15
    )
    gradient = geometry.T @ ((derivative - race_average[panel.races]) * sensitivity)
    return float(
        loss + WIN_PENALTY * (theta @ theta) / 2
    ), gradient + WIN_PENALTY * theta


def _fit_winner(panel, hierarchy, geometry, brier_weight):
    truth = panel.rows.win.to_numpy(bool)
    scale = (
        -np.log(hierarchy[truth, 0].clip(1e-15)).sum(),
        ((hierarchy[:, 0] - truth) ** 2).sum(),
    )
    weights = 1.0 / scale[0], brier_weight / scale[1]
    start = np.zeros(geometry.shape[1])
    direction = np.linspace(-1.0, 1.0, geometry.shape[1]) / 5.0
    epsilon = 1e-5
    args = panel, hierarchy, geometry
    check = (
        _winner_loss(*args, start + epsilon * direction, weights)[0]
        - _winner_loss(*args, start - epsilon * direction, weights)[0]
    ) / (2 * epsilon)
    observed = _winner_loss(*args, start, weights)[1] @ direction
    np.testing.assert_allclose(check, observed, atol=2e-6, rtol=0)
    result = minimize(
        lambda theta: _winner_loss(*args, theta, weights),
        start,
        jac=True,
        method="L-BFGS-B",
    )
    common.require(
        result.success and np.isfinite(result.x).all(), "WINNER_TRANSFER_FIT"
    )
    return result.x


def _fit(learning, names, frozen):
    panel, guard, form = prior._combine(learning)
    design = prior._design(panel, form)
    meta = _context_meta(design, guard / panel.sizes[panel.races], panel.races)
    fitted = {}
    for name in names:
        recipe = RECIPE[name]
        if recipe["family"] == "rank":
            fitted[name] = _fit_rank(panel, design, guard, recipe, meta)
    winners = [name for name in names if RECIPE[name]["family"] == "winner"]
    if winners:
        early, early_meta = prior._fit(learning[:-2], (FROZEN,))
        check_panel, check_guard, check_form = prior._combine(learning[-2:])
        common.require(
            early_meta["last_fit_date"] < str(check_panel.days.min()),
            "WINNER_TRANSFER_TEMPORAL_SPLIT",
        )
        forecasts, check_design = prior._predictions(
            check_panel, check_guard, check_form, early, early_meta
        )
        local = _guarded_panel(check_panel, check_guard)
        hierarchy = forecasts[FROZEN]
        geometry = _winner_geometry(check_panel, hierarchy, check_design[0])
        for name in winners:
            fitted[name] = _fit_winner(
                local,
                hierarchy[check_guard],
                geometry[check_guard],
                RECIPE[name]["brier_weight"],
            )
    return fitted, meta, frozen


def _predictions(period, state):
    panel, guard, form = period
    fitted, meta, (frozen, frozen_meta) = state
    values, design = prior._predictions(panel, guard, form, frozen, frozen_meta)
    hierarchy = values[FROZEN]
    for name, beta in fitted.items():
        recipe = RECIPE[name]
        if recipe["family"] == "rank":
            projected = panel._balanced(
                np.asarray(_rank_matrix(design, meta, recipe["context"]) @ beta)
            )
            prediction = panel.p + prior.PROBABILITY_SHARE * (projected - panel.p)
        else:
            geometry = _winner_geometry(panel, hierarchy, design[0])
            adjusted_win, _ = _winner_prob(panel, hierarchy, geometry @ beta)
            prediction = hierarchy.copy()
            prediction[:, 0] = hierarchy[:, 0] + 0.35 * (adjusted_win - hierarchy[:, 0])
            np.testing.assert_array_equal(prediction[:, 1:], hierarchy[:, 1:])
        prediction = np.where(guard[:, None], prediction, panel.p)
        panel.check(prediction)
        np.testing.assert_array_equal(prediction[~guard], panel.p[~guard])
        values[name] = prediction
    return values


def _score(period, state):
    panel, _, _ = period
    values = _predictions(period, state)
    return values, {
        name: {
            key: prior._score(panel, forecast, anchor, name)
            for key, anchor in (("v4", panel.p), (FROZEN, values[FROZEN]))
        }
        for name, forecast in values.items()
    }


def _active(pins):
    report = source._read(PRIOR / "report.json", "report_sha", pins)
    selection = source._read(PRIOR / "selection.json", "selection_sha", pins)
    common.require(
        report["selection_sha"] == selection["selection_sha"]
        and report["selected"] == selection["selected"] == FROZEN
        and report["same_day_odds_used"] is False,
        "WINNER_TRANSFER_HIERARCHY",
    )
    anchor, _, periods, receipts = risk._periods(pins)
    serving = source.champion.serving
    activation = source._read(
        serving.obstacle_form_activation_path(risk.ROOT), "active_sha", pins
    )
    release = serving.obstacle_release_for(
        risk.ROOT,
        date.fromisoformat(activation["effective_date"]),
        now=datetime.now(UTC),
    )
    common.require(
        release["release_sha"] == anchor["release_sha"] == report["v4_release_sha"],
        "WINNER_TRANSFER_ACTIVE_V4",
    )
    frozen = (
        {FROZEN: np.asarray(selection["fitted_rank_coefficients"][FROZEN])},
        selection["fit_support"],
    )
    signed = source._parquet(
        PRIOR / "morning-predictions.parquet", report["morning_data_sha"], pins
    )
    panel, guard, form = periods["morning"]
    pd.testing.assert_frame_equal(panel.rows[KEYS], signed[KEYS], check_exact=True)
    values, _ = prior._predictions(panel, guard, form, *frozen)
    np.testing.assert_array_equal(panel.p, signed[[f"v4_{h}" for h in HEADS]])
    np.testing.assert_allclose(
        values[FROZEN], signed[[f"{FROZEN}_{h}" for h in HEADS]], atol=1e-12, rtol=0
    )
    return anchor, report, periods, receipts, frozen


def _older(names, pins):
    _, _, signed, base, _, evidence, coefficients, history, rows = (
        prior.reminders._signed_prior(pins)
    )
    learning = prior.reminders.older._older_training(
        rows, history, coefficients[3], base, evidence, pins
    )
    old = _fit(learning, names, prior._fit(learning, (FROZEN,)))
    panels, chronology = prior.vintages._base_vintages(
        rows, history, coefficients, base, evidence, signed, pins
    )
    book = risk._ledger(history, pd.Index(rows.horse_id.unique()))
    accumulated = {
        str(year): (panel, guard, risk._form(book, panel.rows))
        for year, (panel, guard) in panels.items()
    }
    for key, years in (
        ("older_pooled", prior.vintages.EARLY),
        ("middle_pooled", prior.vintages.MIDDLE),
    ):
        accumulated[key] = prior._combine([accumulated[str(year)] for year in years])
    return {
        period: _score(value, old)[1] for period, value in accumulated.items()
    }, chronology


def _ranking(panel, results, name):
    baseline = results[name]["v4"]
    truth = panel.rows.win.to_numpy(float)
    v4_brier = float(np.mean(np.square(panel.p[:, 0] - truth)))
    rel = [
        baseline["delta"][metric] / baseline["metrics"]["v4"][metric]
        for metric in METRICS
    ]
    rel.append(baseline["runner_win_brier_delta"] / v4_brier)
    return max(rel), sum(rel), name


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): common.file_sha(Path(f))
        for f in (__file__, prior.__file__, risk.__file__, objectives.__file__)
    }
    anchor, reference_report, periods, receipts, frozen = _active(pins)
    registration = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "frozen_hierarchy_report_sha": reference_report["report_sha"],
            "same_day_odds_used": False,
            "fit_years": list(risk.FIT),
            "selection_year": 2023,
            "selection": "Fix one candidate per hypothesis family based on the worst relative four-loss change versus v4; keep the sealed hierarchy as a reference.",
            "check_years": list(risk.CHECK),
            "recipes": RECIPE,
            "ridge": PENALTY,
            "win_ridge": WIN_PENALTY,
            "saved_input_receipts": receipts,
            "source_sha": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    training = [periods[str(y)] for y in risk.FIT]
    fitted, meta, frozen = _fit(training, RECIPE, frozen)
    _, dev = _score(periods["2023"], (fitted, meta, frozen))
    chosen = [
        min(
            (name for name, recipe in RECIPE.items() if recipe["family"] == family),
            key=lambda name: _ranking(periods["2023"][0], dev, name),
        )
        for family in ("rank", "winner")
    ]
    state = ({name: fitted[name] for name in chosen}, meta, frozen)
    selection = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "chosen": chosen,
            "development": dev,
            "coefficients": {name: fitted[name].tolist() for name in chosen},
            "support": meta,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    latest = {}
    for key in (*map(str, risk.CHECK), "recent_pooled", "morning"):
        values, latest[key] = _score(periods[key], state)
        if key == "morning":
            panel, guard, form = periods[key]
            shock = ref._panel(
                panel.rows.assign(win_odds=999.0, place_low=1.04, place_high=777.0),
                panel.p,
            )
            after = _predictions((shock, guard, form), state)
            for name in values:
                np.testing.assert_array_equal(values[name], after[name])
            morning = panel.rows[
                [*KEYS, "win", "top2", "top3", "place", "place_training_eligible"]
            ].assign(
                **{
                    f"{name}_{h}": value[:, n]
                    for name, value in (("v4", panel.p), *values.items())
                    for n, h in enumerate(HEADS)
                }
            )
    path = store.write_parquet("morning-predictions.parquet", morning)
    earlier, chronology = _older(chosen, pins)
    earlier_file = store.write_json(
        "older-diagnostic.json",
        common.seal(
            {
                "v4_release_sha": anchor["release_sha"],
                "selection_sha": selection["selection_sha"],
                "same_day_odds_used": False,
                "train_years": list(prior.vintages.TRAIN),
                "chronology": chronology,
                "results": earlier,
            },
            "report_sha",
        ),
    )
    stages = (*map(str, risk.CHECK), "morning")
    strike = {
        name: [
            period
            for period in stages
            if max(latest[period][name]["v4"]["delta"].values()) < 0
            and latest[period][name]["v4"]["runner_win_brier_delta"] < 0
        ]
        for name in (FROZEN, *chosen)
    }
    report = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "v4_release_sha": anchor["release_sha"],
            "frozen_reference_report_sha": reference_report["report_sha"],
            "frozen_hierarchy_morning_exact_to_1e12": True,
            "fallback_and_quote_mutation_invariance": True,
            "same_day_odds_used": False,
            "screened": len(RECIPE),
            "selected": chosen,
            "recent_periods_all_four_better": strike,
            "results": latest,
            "morning_predictions_sha": common.file_sha(path),
            "older_diagnostic_sha": common.file_sha(earlier_file),
            "source_sha": pins,
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)
    print("Selected", chosen, "all-four improvement periods", strike, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
