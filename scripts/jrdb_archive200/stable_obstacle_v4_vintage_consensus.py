"""Compare support-shrink hurdle forecasts under training-year perturbations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_partial_transfer as transfer

hierarchy, risk, source, common = (
    transfer.prior,
    transfer.risk,
    transfer.source,
    transfer.common,
)
KEYS, HEADS = transfer.KEYS, transfer.HEADS
SUPPORT = "support_shrink"
REFERENCE = hierarchy.ref.ROOT / "stable-obstacle-v4-partial-transfer-20261202-v1"
RECIPES = {
    "year_average": 0.0,
    "year_agreement_soft": 0.25,
    "year_agreement_strong": 0.75,
}


def _frozen_support(pins, hierarchy_state):
    report = source._read(REFERENCE / "report.json", "report_sha", pins)
    selection = source._read(REFERENCE / "selection.json", "selection_sha", pins)
    common.require(
        selection["selection_sha"] == report["selection_sha"]
        and SUPPORT in selection["chosen"]
        and report["same_day_odds_used"] is False,
        "YEAR_CONSENSUS_FROZEN_SUPPORT",
    )
    fitted = {SUPPORT: np.asarray(selection["coefficients"][SUPPORT])}
    return (fitted, selection["support"], hierarchy_state), report


def _folds(training, years, hierarchy_state):
    common.require(
        len(training) == len(years) and len(set(years)) == len(years) >= 3,
        "YEAR_CONSENSUS_TRAIN_FOLDS",
    )
    fitted = {}
    for excluded in years:
        take = [
            period
            for year, period in zip(years, training, strict=True)
            if year != excluded
        ]
        fitted[excluded] = transfer._fit(take, (SUPPORT,), hierarchy_state)
    return fitted


def _ratios(panel, mean_delta, variation):
    signal = np.add.reduceat(np.abs(mean_delta).sum(axis=1), panel.starts)
    spread = np.add.reduceat(variation.sum(axis=1), panel.starts)
    return np.divide(spread, signal, out=np.zeros_like(spread), where=signal > 0)


def _forecasts(period, frozen, folds, recipes):
    panel, guard, _ = period
    support = transfer._predictions(period, frozen)[SUPPORT]
    predictions = np.stack(
        [transfer._predictions(period, state)[SUPPORT] for state in folds.values()]
    )
    change = predictions - panel.p
    mean_delta = change.mean(axis=0)
    ratio = _ratios(panel, mean_delta, change.std(axis=0))
    values = {SUPPORT: support}
    for key, attenuation in recipes.items():
        gamma = 1.0 / (1.0 + attenuation * ratio)
        values[key] = panel.p + gamma[panel.races, None] * mean_delta
    for value in values.values():
        panel.check(value)
        np.testing.assert_array_equal(value[~guard], panel.p[~guard])
    return values, ratio


def _summary(period, frozen, folds, recipes):
    panel, guard, _ = period
    values, ratio = _forecasts(period, frozen, folds, recipes)
    scores = {
        name: {
            "v4": hierarchy._score(panel, data, panel.p, name),
            "support_shrink": hierarchy._score(panel, data, values[SUPPORT], name),
            "changed_fields_vs_support": int(
                (
                    np.maximum.reduceat(
                        np.abs(data - values[SUPPORT]).max(axis=1), panel.starts
                    )
                    > 1e-12
                ).sum()
            ),
        }
        for name, data in values.items()
    }
    active = ratio[guard[panel.starts]]
    return values, {
        "scores": scores,
        "field_disagreement_relative_to_mean_shift": np.quantile(
            active, [0.1, 0.5, 0.9]
        ).tolist(),
    }


def _parity(actual, expected):
    reported = actual["scores"][SUPPORT]["v4"]
    counterpart = expected[SUPPORT]["v4"]
    np.testing.assert_allclose(
        [reported["delta"][key] for key in transfer.METRICS]
        + [reported["runner_win_brier_delta"]],
        [counterpart["delta"][key] for key in transfer.METRICS]
        + [counterpart["runner_win_brier_delta"]],
        rtol=0,
        atol=1e-12,
    )


def _earlier(recipes, pins):
    _, _, published, base, _, evidence, coefficients, history, rows = (
        hierarchy.reminders._signed_prior(pins)
    )
    learning = hierarchy.reminders.older._older_training(
        rows, history, coefficients[3], base, evidence, pins
    )
    hierarchy_state = hierarchy._fit(learning, (transfer.FROZEN,))
    frozen = transfer._fit(learning, (SUPPORT,), hierarchy_state)
    folds = _folds(learning, hierarchy.vintages.TRAIN, hierarchy_state)
    panels, chronology = hierarchy.vintages._base_vintages(
        rows,
        history,
        coefficients,
        base,
        evidence,
        published,
        pins,
    )
    ledger = risk._ledger(history, pd.Index(rows.horse_id.unique()))
    periods = {
        str(year): (panel, guard, risk._form(ledger, panel.rows))
        for year, (panel, guard) in panels.items()
    }
    for key, years in (
        ("older_pooled", hierarchy.vintages.EARLY),
        ("middle_pooled", hierarchy.vintages.MIDDLE),
    ):
        periods[key] = hierarchy._combine([periods[str(year)] for year in years])
    earlier = source._read(REFERENCE / "older-diagnostic.json", "report_sha", pins)
    common.require(
        chronology == earlier["chronology"], "YEAR_CONSENSUS_EARLIER_CHRONOLOGY"
    )
    results = {}
    for name, period in periods.items():
        _, results[name] = _summary(period, frozen, folds, recipes)
        _parity(results[name], earlier["results"][name])
    return results, chronology


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): common.file_sha(Path(f))
        for f in (__file__, transfer.__file__, hierarchy.__file__)
    }
    anchor, _, periods, receipts, hierarchy_state = transfer._active(pins)
    frozen, report = _frozen_support(pins, hierarchy_state)
    common.require(
        anchor["release_sha"] == report["v4_release_sha"], "YEAR_CONSENSUS_V4_RELEASE"
    )
    registration = common.seal(
        {
            "same_day_odds_used": False,
            "v4_release_sha": anchor["release_sha"],
            "support_report_sha": report["report_sha"],
            "fit_years": list(risk.FIT),
            "development_year": 2023,
            "recipes": RECIPES,
            "holdouts": [
                *map(str, risk.CHECK),
                "morning",
                "older_pooled",
                "middle_pooled",
            ],
            "rule": "Keep equal-year average and one attenuation variant selected on 2023 four-loss max-relative score.",
            "saved_input_receipts": receipts,
            "source_sha": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    folds = _folds([periods[str(y)] for y in risk.FIT], risk.FIT, hierarchy_state)
    _, dev = _summary(periods["2023"], frozen, folds, RECIPES)
    selected_name = min(
        ("year_agreement_soft", "year_agreement_strong"),
        key=lambda name: transfer._ranking(periods["2023"][0], dev["scores"], name),
    )
    selected = {name: RECIPES[name] for name in ("year_average", selected_name)}
    selection = common.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selected": selected,
            "development": dev,
            "fold_parameters": {
                str(year): {
                    "coefficients": state[0][SUPPORT].tolist(),
                    "support": state[1],
                }
                for year, state in folds.items()
            },
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    recent = {}
    for key in (*map(str, risk.CHECK), "recent_pooled", "morning"):
        period = periods[key]
        values, recent[key] = _summary(period, frozen, folds, selected)
        _parity(recent[key], report["results"][key])
        if key == "morning":
            panel, guard, form = period
            signed = source._parquet(
                REFERENCE / "morning-predictions.parquet",
                report["morning_predictions_sha"],
                pins,
            )
            pd.testing.assert_frame_equal(
                panel.rows[KEYS], signed[KEYS], check_exact=True
            )
            for tag, data in (("v4", panel.p), (SUPPORT, values[SUPPORT])):
                np.testing.assert_allclose(
                    data, signed[[f"{tag}_{h}" for h in HEADS]], rtol=0, atol=1e-12
                )
            shock = hierarchy.ref._panel(
                panel.rows.assign(win_odds=900.0, place_low=1.01, place_high=999.0),
                panel.p,
            )
            perturbed, _ = _forecasts((shock, guard, form), frozen, folds, selected)
            for name, data in values.items():
                np.testing.assert_array_equal(data, perturbed[name])
            labels = [*KEYS, "win", "top2", "top3", "place", "place_training_eligible"]
            vectors = panel.rows[labels].assign(
                **{
                    f"{name}_{head}": v[:, i]
                    for name, v in (("v4", panel.p), *values.items())
                    for i, head in enumerate(HEADS)
                }
            )
    vector_file = store.write_parquet("morning-predictions.parquet", vectors)
    print("Recent and signed morning parity checked", flush=True)
    earlier, chronology = _earlier(selected, pins)
    earlier_file = store.write_json(
        "older-diagnostic.json",
        common.seal(
            {
                "selection_sha": selection["selection_sha"],
                "v4_release_sha": anchor["release_sha"],
                "same_day_odds_used": False,
                "train_years": list(hierarchy.vintages.TRAIN),
                "chronology": chronology,
                "results": earlier,
            },
            "report_sha",
        ),
    )
    out = store.write_json(
        "report.json",
        common.seal(
            {
                "v4_release_sha": anchor["release_sha"],
                "same_day_odds_used": False,
                "registration_sha": registration["registration_sha"],
                "selection_sha": selection["selection_sha"],
                "selected": selected,
                "screened": len(RECIPES),
                "results": recent,
                "support_reference_parity_atol": 1e-12,
                "morning_quote_mutation_invariant": True,
                "morning_predictions_sha": common.file_sha(vector_file),
                "older_diagnostic_sha": common.file_sha(earlier_file),
                "source_sha": pins,
            },
            "report_sha",
        ),
    )
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
