"""Compare sealed hurdle challengers on recent chronological validation years."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_vintage_consensus as vintage
from . import stable_v12_v4_joint_scores as scoring
from .stable_obstacle_v4_partial_transfer import FROZEN, PRIOR

transfer, hierarchy, risk, source = (
    vintage.transfer,
    vintage.hierarchy,
    vintage.risk,
    vintage.source,
)
common, ref, HEADS, METRICS = (
    transfer.common,
    transfer.ref,
    transfer.HEADS,
    transfer.METRICS,
)
KEYS, SUPPORT = transfer.KEYS, vintage.SUPPORT
RECENT = tuple(str(y) for y in risk.CHECK)
DEV = "2023"
POOL, TEACHER_POOL, MORNING = "recent_pooled", "teacher_2024_2025", "morning"
TEACHER_YEARS = ("2024", "2025")
FIXED_YEARS = tuple(str(y) for y in risk.FIT)
DISPLAY = {
    "hierarchy": "stable-obstacle-v4-hierarchical-context-20261202-v1",
    "support": "stable-obstacle-v4-partial-transfer-20261202-v1",
    "year_average": "stable-obstacle-v4-vintage-consensus-20261202-v1",
    "veto": "stable-obstacle-v4-pair-confirmations-20261202-v1",
    "cadence": "stable-obstacle-rider-cadence-20261202-v1",
    "completion": "stable-obstacle-shared-completion-20261202-v1",
}
PRIMARY_MODELS = (FROZEN, SUPPORT, "year_average")
GUARD = "OBSTACLE_RECENT_FORWARD_ADOPTION"


def _load(pins, release):
    reports, selections = {}, {}
    for name, folder in DISPLAY.items():
        root = ref.ROOT / folder
        reports[name] = source._read(root / "report.json", "report_sha", pins)
        selections[name] = source._read(root / "selection.json", "selection_sha", pins)
        registry = source._read(root / "registration.json", "registration_sha", pins)
        report, selection = reports[name], selections[name]
        common.require(
            report["selection_sha"] == selection["selection_sha"]
            and report["registration_sha"]
            == selection["registration_sha"]
            == registry["registration_sha"]
            and report["v4_release_sha"] == release
            and report["same_day_odds_used"] is False,
            GUARD + "_SOURCE",
        )
    return reports, selections


def _original_vectors(period, fixed, folds):
    panel, guard, form = period
    values = transfer._predictions(period, fixed)
    more, _ = vintage._forecasts(
        (panel, guard, form), fixed, folds, {"year_average": 0.0}
    )
    values["year_average"] = more["year_average"]
    return values


def _known_scores(reports, selections, period):
    reports = {name: value["results"][period] for name, value in reports.items()}
    results = {
        name: reports["hierarchy"]["v4_comparisons"][name]
        for name in ("global_only", FROZEN)
    }
    results.update(
        {name: reports["support"][name]["v4"] for name in (SUPPORT, "winner_balanced")}
    )
    results.update(
        {
            name: reports["year_average"]["scores"][name]["v4"]
            for name in ("year_average", "year_agreement_soft")
        }
    )
    results.update(
        {name: reports["veto"][name]["v4"] for name in ("dual_veto", "uniform_70")}
    )
    results.update(
        {
            "cadence_" + value["family"]: reports["cadence"]["scores"][key]["v4"]
            for key, value in selections["cadence"]["frozen"].items()
        }
    )
    results.update(
        {
            "completion_" + value["family"]: reports["completion"][key][
                "increment_vs_v4"
            ]
            for key, value in selections["completion"]["fixed"].items()
        }
    )
    return {
        name: row | {"paired_day95": row["paired_day95"].get("v4", row["paired_day95"])}
        for name, row in results.items()
    }


def _score(panel, probabilities):
    return scoring._score(
        panel, probabilities, np.ones(len(panel.sizes), bool), detail=True
    )


def _check_score(actual, archived):
    common.require(actual["races"] == archived["races"], GUARD + "_RACES")
    keys = (*METRICS, "runner_win_brier_delta")
    np.testing.assert_allclose(
        [actual["delta"].get(m, actual.get(m)) for m in keys],
        [archived["delta"].get(m, archived.get(m)) for m in keys],
        rtol=0,
        atol=1e-12,
    )


def _vectors(panel, values, mode, year):
    labels = [*KEYS, "win", "top2", "top3", "place", "place_training_eligible"]
    out = panel.rows[labels].assign(mode=mode, period=year)
    return out.assign(
        **{
            f"{name}_{head}": matrix[:, i]
            for name, matrix in (("v4", panel.p), *values.items())
            for i, head in enumerate(HEADS)
        }
    )


def _race_losses(panel, values, mode, year):
    base = panel.base
    keys = panel.rows.iloc[panel.starts][KEYS[:2]].reset_index(drop=True)
    result = []
    ev = ref.probe.accuracy._events
    win = panel.rows.win.to_numpy(bool)
    base_brier = np.square(panel.p[:, 0] - win)
    for name, q in values.items():
        after = ev(panel.rows, q, panel.labels)
        row = keys.assign(mode=mode, period=year, variant=name, runners=panel.sizes)
        for m in METRICS:
            row[f"{m}_numerator_delta"] = after[m][0] - base[m][0]
            row[f"{m}_denominator"] = after[m][1]
        row["runner_win_brier_numerator_delta"] = np.add.reduceat(
            np.square(q[:, 0] - win) - base_brier, panel.starts
        )
        result.append(row)
    return pd.concat(result, ignore_index=True)


def _rolling(periods, use_year, mode):
    earlier = sorted(y for y in (*FIXED_YEARS, DEV, *RECENT) if y < use_year)
    if mode == "latest_five":
        earlier = earlier[-5:]
    learning = [periods[year] for year in earlier]
    comparison = periods[use_year]
    last = max(str(period[0].days.max()) for period in learning)
    first = str(comparison[0].days.min())
    common.require(last < first, GUARD + "_TRAIN_BEFORE_TEST")
    state = hierarchy._fit(learning, (FROZEN,))
    fixed = transfer._fit(learning, (SUPPORT,), state)
    folds = vintage._folds(learning, earlier, state)
    values = _original_vectors(comparison, fixed, folds)
    return values, {
        "train_years": earlier,
        "train_last": last,
        "eval_first": first,
        "eval_last": str(comparison[0].days.max()),
        "test_races": len(comparison[0].sizes),
    }


def _decide(report):
    def improves(row):
        return all(row["delta"][metric] < 0 for metric in METRICS)

    decisions = {}
    for name, pools in report.items():
        decisions[name] = {
            "teacher_pooled_three_improve": improves(pools[TEACHER_POOL]),
            "pooled_three_improve": improves(pools[POOL]),
            "improving_years": [year for year in RECENT if improves(pools[year])],
            "pooled_intervals_all_below_zero": all(
                bounds[1] < 0 for bounds in pools[POOL]["paired_day95"].values()
            ),
            "teacher_pooled_intervals_all_below_zero": (
                all(
                    bounds[1] < 0
                    for bounds in pools[TEACHER_POOL]["paired_day95"].values()
                )
                if "paired_day95" in pools[TEACHER_POOL]
                else None
            ),
        }
    return decisions


def _combine_signed_scores(periods, scores, name):
    weights = {
        year: {
            metric: int(periods[year][0].base[metric][1].sum()) for metric in METRICS
        }
        for year in TEACHER_YEARS
    }
    sizes = {year: len(periods[year][0].p) for year in TEACHER_YEARS}
    combined = {
        "races": sum(len(periods[year][0].sizes) for year in TEACHER_YEARS),
        "delta": {
            metric: sum(
                weights[year][metric] * scores[year][name]["delta"][metric]
                for year in TEACHER_YEARS
            )
            / sum(weights[year][metric] for year in TEACHER_YEARS)
            for metric in METRICS
        },
        "method": "Pool the signed annual loss differences with common evaluation denominators.",
    }
    if all("runner_win_brier_delta" in scores[year][name] for year in TEACHER_YEARS):
        combined["runner_win_brier_delta"] = sum(
            sizes[year] * scores[year][name]["runner_win_brier_delta"]
            for year in TEACHER_YEARS
        ) / sum(sizes.values())
    return combined


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): common.file_sha(Path(path))
        for path in (
            __file__,
            vintage.__file__,
            transfer.__file__,
            hierarchy.__file__,
            risk.__file__,
            scoring.__file__,
        )
    }
    anchor, _, periods, morning_receipts, parent = transfer._active(pins)
    reports, selection = _load(pins, anchor["release_sha"])
    original, support_report = vintage._frozen_support(pins, parent)
    common.require(
        reports["support"]["report_sha"] == support_report["report_sha"]
        and reports["hierarchy"]["selected"] == FROZEN
        and vintage.REFERENCE.parent / DISPLAY["hierarchy"] == PRIOR
        and selection["year_average"]["selected"]["year_average"] == 0.0,
        GUARD + "_FIXED",
    )
    original_folds = {
        year: ({SUPPORT: np.asarray(x["coefficients"])}, x["support"], parent)
        for year, x in selection["year_average"]["fold_parameters"].items()
    }
    common.require(tuple(sorted(original_folds)) == FIXED_YEARS, GUARD + "_YEARS")
    registration = common.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "same_day_odds_used": False,
            "fixed_model_fitting_years": list(FIXED_YEARS),
            "fixed_candidate_selection_year": DEV,
            "independent_recent_test_years": list(RECENT),
            "teacher_period_test_years": list(TEACHER_YEARS),
            "paired_days_and_primary": "All three pooled 2024–2025 changes below zero against the same chronological v4 fields. The 2026 calibration-period result is additional evidence. Yearly signs and paired day intervals describe strength.",
            "year_forward_refit_models": list(PRIMARY_MODELS),
            "year_forward_refit_modes": ["expanding_since_2018", "latest_five"],
            "saved_morning_secondary": "Score and audit independently of primary years.",
            "saved_morning_inputs": morning_receipts,
            "source_sha": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    vectors, race_losses = [], []
    scores, chronology, fixed_annual = {}, {}, {}
    for period in (*RECENT, POOL, MORNING):
        panel = periods[period][0]
        values = _original_vectors(periods[period], original, original_folds)
        scores[period] = _known_scores(reports, selection, period)
        for name, value in values.items():
            actual = _score(panel, value)
            _check_score(actual, scores[period][name])
            scores[period][name] = actual
        if period != POOL:
            vectors.append(_vectors(panel, values, "fixed_2018_2022", period))
            race_losses.append(_race_losses(panel, values, "fixed_2018_2022", period))
        if period in TEACHER_YEARS:
            fixed_annual[period] = values
        if period == MORNING:
            mutated = ref._panel(
                panel.rows.assign(win_odds=987.0, place_low=2.71, place_high=133.0),
                panel.p,
            )
            shock = _original_vectors(
                (mutated, *periods[MORNING][1:]), original, original_folds
            )
            for key, value in values.items():
                np.testing.assert_array_equal(shock[key], value)
    teacher_panel = hierarchy._combine([periods[year] for year in TEACHER_YEARS])[0]
    scores[TEACHER_POOL] = {
        name: _combine_signed_scores(periods, scores, name) for name in scores[POOL]
    }
    for name in fixed_annual[TEACHER_YEARS[0]]:
        combined = np.concatenate([fixed_annual[year][name] for year in TEACHER_YEARS])
        exact = _score(teacher_panel, combined)
        _check_score(exact, scores[TEACHER_POOL][name])
        scores[TEACHER_POOL][name] = exact
    retrospective = {
        name: _score(periods[DEV][0], val)
        for name, val in _original_vectors(
            periods[DEV], original, original_folds
        ).items()
    }

    rolled = {}
    for mode in ("expanding_since_2018", "latest_five"):
        annual, forecasts, chronology[mode] = {}, [], {}
        for year in RECENT:
            panel = periods[year][0]
            values, chronology[mode][year] = _rolling(periods, year, mode)
            annual[year] = {name: _score(panel, q) for name, q in values.items()}
            forecasts.append(values)
            vectors.append(_vectors(panel, values, mode, year))
            race_losses.append(_race_losses(panel, values, mode, year))
        pooled_panel = periods[POOL][0]
        pooled = {
            name: np.concatenate([v[name] for v in forecasts])
            for name in PRIMARY_MODELS
        }
        annual[POOL] = {name: _score(pooled_panel, q) for name, q in pooled.items()}
        annual[TEACHER_POOL] = {
            name: _score(teacher_panel, pooled[name][: len(teacher_panel.p)])
            for name in PRIMARY_MODELS
        }
        rolled[mode] = annual

    def transpose(value):
        return {
            name: {period: row[name] for period, row in value.items()}
            for name in value[POOL]
        }

    aggregates = {
        "original_fixed": _decide(
            transpose({k: scores[k] for k in (*RECENT, POOL, TEACHER_POOL)})
        ),
        **{mode: _decide(transpose(annual)) for mode, annual in rolled.items()},
    }
    path = store.write_parquet(
        "predictions.parquet", pd.concat(vectors, ignore_index=True)
    )
    losses = store.write_parquet(
        "race-losses.parquet", pd.concat(race_losses, ignore_index=True)
    )
    store.write_json(
        "report.json",
        common.seal(
            {
                "v4_release_sha": anchor["release_sha"],
                "same_day_odds_used": False,
                "morning_synthetic_quote_mutation_invariant": True,
                "production_changed": False,
                "registration_sha": registration["registration_sha"],
                "prior_fixed": scores,
                "rolling": rolled,
                "decision": aggregates,
                "rolling_chronology": chronology,
                "2023_candidate_selection_only": retrospective,
                "predictions_sha": common.file_sha(path),
                "race_losses_sha": common.file_sha(losses),
                "source_sha": pins,
                "limitations": [
                    "2023 is the development and recipe selection year of the frozen hurdle candidates and cannot qualify as holdout.",
                    "Original fixed 2018–22 coefficients use earlier fits and 2023 selection; rolling challenger coefficients are refitted with the same formulas and same chronological v4 anchors.",
                    "2024–2025 covers years used in the production base model's training history but scored here with each target year's chronological baseline. 2026 was part of the live base model calibration cutoff, so is reported separately and as an extended sensitivity.",
                    "Archives and six saved morning fields are reused from prior research. They are chronological comparisons rather than prospectively sealed predictions.",
                    "Pooled probability losses compare whole unchanged rosters with official paid-place eligibility on each field.",
                ],
            },
            "report_sha",
        ),
    )
    print(output / "report.json", aggregates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
