"""Run 100 new turf hypotheses over the complete documented three-year census."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_three_year_inputs as inputs

prior, flat, c = inputs.prior, inputs.flat, inputs.c
head = prior.HEADS
KEYS, LABELS = prior.KEYS, prior.LABELS
OUT = inputs.ROOT / "stable-turf-three-year-cycles-20261204-v1"
METRICS = ("winner_nll", "top2_brier", "place_brier")
YEARS = ("2023", "2024", "2025", "2026")
GROUPS = {
    "last_three_timing": (
        "form_time_gap_km_last",
        "form_time_gap_km_mean3",
        "last5_clock_trend",
    ),
    "race_position_recovery": (
        "form_early_pos_frac_last",
        "form_finish_gain_frac_last",
        "form_finish_frac_mean3",
    ),
    "training_support_and_days": (
        "workout_available_share",
        "cyb_finish_index",
        "cha_workout_days_ago",
    ),
    "late_section_consistency": (
        "form_last3f_frac_last",
        "form_last3f_frac_mean3",
        "last5_late_mean",
    ),
    "early_section_readiness": (
        "form_first3f_frac_last",
        "form_first3f_frac_mean3",
        "form_last_same_surface",
    ),
    "burden_and_clock": (
        "carried_weight",
        "form_time_gap_km_mean3",
        "course_surface_count",
    ),
    "experience_curve": ("age", "last5_finish_trend", "form_surface_top3_mean3"),
    "drawing_and_clock_strength": ("frame", "relative_late_rank", "relative_idm_gap"),
    "surface_transfer_and_novices": (
        "form_last_same_surface",
        "form_last_distance_gap",
        "last5_runs",
    ),
    "conditioning_on_opponent_pressure": (
        "early_pressure",
        "last5_finish_sd",
        "rest_log",
    ),
}
METHODS = (
    "confidence_exchange",
    "insufficient_history_exchange",
    "fatigue_exchange",
    "pace_dispersion_exchange",
    "recency_exchange",
    "place_loss_exchange",
    "year_stability_exchange",
    "intermediate_slots_ridge",
    "cross_course_ridge",
    "asymmetric_support_tree",
)
ROUNDS = tuple((group, method) for method in METHODS for group in GROUPS)
CARD = sorted(
    {col for columns in GROUPS.values() for col in columns}
    | {
        "field_size",
        "distance",
        "early_observed_share",
        "relative_idm_spread",
        "form_surface_starts",
        "previous_days_ago",
    }
)


def _layout_labels(rows):
    result = rows[[*KEYS, *LABELS]].copy()
    flags = result.groupby("race_id", sort=False)[["win", "top2", "top3"]].transform(
        "sum"
    )
    regular = flags.win.eq(1) & flags.top2.eq(2) & flags.top3.eq(3)
    if (~regular).any():
        # The fitting API needs a linear-order layout, even on prediction-only rows.
        # These placeholders are solely for allocating arrays; the fit mask and the
        # independent official scoring path exclude them from all labels and metrics.
        position = result.groupby("race_id", sort=False).cumcount() + 1
        o = ~regular
        result.loc[o, "win"] = position.eq(1)[o]
        result.loc[o, "top2"] = position.le(2)[o]
        result.loc[o, "top3"] = position.le(3)[o]
        result.loc[o, "place"] = position.le(3)[o]
        result.loc[o, "place_training_eligible"] = True
    return result, regular.to_numpy(dtype=bool)


class Scores:
    def __init__(self, rows):
        sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        self.starts = np.r_[0, sizes.cumsum()[:-1]]
        self.races = np.repeat(np.arange(len(sizes)), sizes)
        self.years = rows.race_date.str[:4].to_numpy()[self.starts]
        self.days = rows.race_date.to_numpy()[self.starts]
        self.win = rows.win.to_numpy(dtype=bool)
        self.top2 = rows.top2.to_numpy(dtype=bool)
        self.place = rows.place.to_numpy(dtype=bool, na_value=False)
        self.eligible = rows.place_training_eligible.to_numpy(dtype=bool)
        paid = np.add.reduceat(self.place & self.eligible, self.starts)
        self.depth = (paid.clip(2, 3) - 1)[self.races]
        self.ones = np.ones(len(sizes))
        self.sizes = sizes

    def events(self, forecasts):
        winners = np.add.reduceat(forecasts[:, 0] * self.win, self.starts).clip(
            1e-12, 1
        )
        two = np.add.reduceat((forecasts[:, 1] - self.top2) ** 2, self.starts)
        official = forecasts[np.arange(len(forecasts)), self.depth]
        place = np.add.reduceat(
            (official - self.place) ** 2 * self.eligible, self.starts
        )
        place_n = np.add.reduceat(self.eligible.astype(float), self.starts)
        return {
            "winner_nll": (-np.log(winners), self.ones),
            "top2_brier": (two, self.sizes),
            "place_brier": (place, place_n),
        }

    def compare(self, baseline, candidate, mask=None, intervals=False):
        if mask is None:
            mask = np.ones(len(self.days), dtype=bool)
        d = {}
        pairs = ({}, {})
        for name in METRICS:
            first, second = [
                tuple(entry[mask] for entry in role[name])
                for role in (baseline, candidate)
            ]
            pairs[0][name], pairs[1][name] = first, second
            before = float(first[0].sum() / first[1].sum())
            after = float(second[0].sum() / second[1].sum())
            d[name] = {
                "before": before,
                "after": after,
                "delta": after - before,
                "relative": (after - before) / max(before, 1e-12),
            }
        out = {
            "races": int(mask.sum()),
            "all_three": all(v["delta"] < 0 for v in d.values()),
            "metrics": d,
        }
        if intervals:
            unique, inverse = np.unique(self.days[mask], return_inverse=True)
            draws = np.random.default_rng(20261130).integers(
                len(unique), size=(4000, len(unique))
            )
            bounds = {}
            for key in METRICS:
                values = np.bincount(
                    inverse, weights=pairs[1][key][0] - pairs[0][key][0]
                )
                counts = np.bincount(inverse, weights=pairs[0][key][1])
                sample = values[draws].sum(axis=1) / counts[draws].sum(axis=1)
                bounds[key] = np.quantile(sample, (0.025, 0.975)).tolist()
            out["paired_day95"] = bounds
        return out


def _basis(data, panel, group, method):
    values = np.column_stack([prior.old._num(data, key) for key in GROUPS[group]])
    known = np.isfinite(values)
    safe = np.where(known, values, 0)
    observed = np.add.reduceat(known, panel.starts, axis=0)[panel.races]
    average = np.add.reduceat(safe, panel.starts, axis=0)[panel.races] / np.maximum(
        observed, 1
    )
    difference = np.where(known, values - average, 0)
    dispersion = np.sqrt(
        np.add.reduceat(difference**2, panel.starts, axis=0)[panel.races]
        / np.maximum(observed, 1)
    )
    clean = np.tanh(difference / np.maximum(dispersion, 1e-9))
    reference = panel.p
    spread = np.tanh(
        np.log(np.maximum(reference[:, 0] * panel.sizes[panel.races], 1e-9))
    )
    age = prior.old._num(data, "form_surface_starts")
    scarce = 2.0 / (2 + np.nan_to_num(age, nan=0).clip(0, 50))
    rest = prior.old._num(data, "previous_days_ago")
    fatigue = np.tanh((np.log1p(np.nan_to_num(rest, nan=30).clip(0, 500)) - 3.5) / 1.5)
    trip = np.tanh((prior.old._num(data, "distance") - 1600) / 620)
    visible = np.nan_to_num(prior.old._num(data, "early_observed_share"), nan=0)
    pressure = np.tanh(
        np.nan_to_num(prior.old._num(data, "relative_idm_spread"), nan=0) / 5
    )
    if method == "confidence_exchange":
        return clean * spread[:, None]
    if method == "insufficient_history_exchange":
        return np.column_stack(
            (clean * scarce[:, None], (~known).astype(float) * spread[:, None])
        )
    if method == "fatigue_exchange":
        return clean * fatigue[:, None]
    if method == "pace_dispersion_exchange":
        return np.column_stack(
            (clean * pressure[:, None], clean * (visible - 0.5)[:, None])
        )
    if method == "recency_exchange":
        return np.column_stack((clean, clean**3))
    if method == "place_loss_exchange":
        return np.column_stack(
            (
                clean * (1 - spread[:, None] ** 2),
                clean * np.tanh((reference[:, 2] - 0.25) * 3)[:, None],
            )
        )
    if method == "year_stability_exchange":
        return np.column_stack((clean, np.maximum(clean, 0) * trip[:, None]))
    if method == "intermediate_slots_ridge":
        return np.column_stack(
            (
                clean,
                clean * np.tanh(4 * (reference[:, 2] - reference[:, 0] - 0.2))[:, None],
            )
        )
    if method == "cross_course_ridge":
        return np.column_stack((clean, clean * trip[:, None], clean * spread[:, None]))
    return np.column_stack(
        (clean, known, reference, spread, scarce, fatigue, trip, visible, pressure)
    )


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    read = flat.production._doc
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, inputs.__file__, prior.__file__)
    }
    source = read(inputs.OUT / "report.json", "report_sha", pins)
    test = flat.production._table(
        inputs.OUT / "all-targets.parquet", source["files"]["all-targets.parquet"], pins
    )
    warm = flat.production._table(
        inputs.OUT / "training-warmup.parquet",
        source["files"]["training-warmup.parquet"],
        pins,
    )
    data = flat._order(pd.concat((warm, test), ignore_index=True))
    c.require(
        not data.duplicated(KEYS).any() and set(CARD) <= set(data.columns),
        "TURF_THREE_YEAR_MISSING_SIGNALS",
    )
    baseline = data[head].to_numpy(float)
    layout, fit_eligible = _layout_labels(data)
    p = prior._panel(layout, baseline)
    bounds = prior._periods(p, YEARS)
    bounds = {
        stamp: (learn & fit_eligible, targets)
        for stamp, (learn, targets) in bounds.items()
    }
    score = Scores(test)
    target = data.race_date.ge(source["period"]["start"]).to_numpy()
    c.require(len(test) == int(target.sum()), "TURF_THREE_YEAR_TARGET_ALIGNMENT")
    pd.testing.assert_frame_equal(
        data.loc[target, KEYS].reset_index(drop=True),
        test[KEYS].reset_index(drop=True),
        check_dtype=False,
    )
    c.require(
        len(ROUNDS) == len(set(ROUNDS)) == 100, "TURF_THREE_YEAR_REPEAT_HYPOTHESIS"
    )
    starting_report = c.seal(
        {
            "input_hashes": pins,
            "period": source["period"],
            "inputs_report_sha": source["report_sha"],
            "eligible_calendar_races": source["expected"],
            "reconciled_forecasts": source["matched"],
            "rounds": ROUNDS,
            "raw_signals": GROUPS,
            "same_day_jra_odds_used": False,
            "gate": "2024 nomination, 2025 and Dec 2023 working confirmation; 2026 scored but withheld from all selection decisions",
            "draw_label": "winner NLL uses deposited probabilities summed over actual co-winners; Brier uses actual top 2 and official paid place; ties excluded solely from linear rank fitting",
        },
        "study_sha",
    )
    store.write_json("registration.json", starting_report)
    first = score.events(p.p[target])
    current = first
    steps, accepted = [], []
    parent = source["v3_model_sha"]
    altered = data.assign(**prior.train.hurdle.baseline.deployed.PRICE_MUTATION)
    for index, (group, method) in enumerate(ROUNDS, 1):
        round_store = ArtifactStore(store.root / f"round-{index:03d}")
        q = c.seal(
            {
                "round": index,
                "hypothesis": group,
                "method": method,
                "prior_report_sha": parent,
                "reference_forecast_sha": prior._sha(p.p),
                "registered_study_sha": starting_report["study_sha"],
            },
            "round_sha",
        )
        round_store.write_json("registration.json", q)
        if (round_store.root / "report.json").exists():
            report = read(round_store.root / "report.json", "report_sha", {})
            c.require(
                report["round_sha"] == q["round_sha"], "TURF_THREE_YEAR_CYCLE_RESUME"
            )
            if report["working_adoption"]:
                output = round_store.read_parquet(
                    "adopted.parquet", expected_sha=report["forecast_sha"]
                )
                p = prior._panel(layout, output[head].to_numpy(float))
                current = score.events(p.p[target])
                accepted.append(index)
        else:
            x = _basis(data, p, group, method)
            np.testing.assert_array_equal(x, _basis(altered, p, group, method))
            selection = (
                ((0.0, 0.5), (0.0, 1.0))
                if method.endswith("tree")
                else ((0.005, 0.5), (0.005, 1.0), (0.030, 0.5), (0.030, 1.0))
            )
            predictions, weights = prior._fit_step(p, x, method, selection, bounds)
            for stamp, proof in weights.items():
                limit = (
                    date.fromisoformat(stamp) - timedelta(days=prior.old.LAG)
                ).isoformat()
                c.require(proof["through"] <= limit, "TURF_THREE_YEAR_LATE_FIT")
            points = {
                option: score.events(predicted[target])
                for option, predicted in predictions.items()
            }
            screening = {
                option: score.compare(current, events, score.years == "2024")
                for option, events in points.items()
            }
            choices = [choice for choice in screening if screening[choice]["all_three"]]
            nominate = min(
                choices,
                key=lambda option: (
                    sum(m["relative"] for m in screening[option]["metrics"].values()),
                    option,
                ),
                default=None,
            )
            selection_sign = c.seal(
                {
                    "round_sha": q["round_sha"],
                    "nominee": nominate,
                    "2024_development": {str(k): v for k, v in screening.items()},
                },
                "selection_sha",
            )
            round_store.write_json("selection.json", selection_sign)
            working, tape_sha, model_sha = None, None, None
            confirmation = {
                str(option): {
                    year: score.compare(current, events, score.years == year)
                    for year in YEARS
                }
                for option, events in points.items()
            }
            if nominate and all(
                confirmation[str(nominate)][y]["all_three"] for y in ("2023", "2025")
            ):
                working = list(nominate)
                p = prior._panel(layout, predictions[nominate])
                current = points[nominate]
                tape = round_store.write_parquet(
                    "adopted.parquet",
                    layout[KEYS].assign(**dict(zip(head, p.p.T, strict=True))),
                )
                tape_sha = c.file_sha(tape)
                model_sha = c.file_sha(
                    round_store.write_json(
                        "models.json", {"parameters": weights, "selection": nominate}
                    )
                )
                accepted.append(index)
            report = c.seal(
                {
                    "round_sha": q["round_sha"],
                    "selection_sha": selection_sign["selection_sha"],
                    "compared_years": confirmation,
                    "working_adoption": working,
                    "forecast_sha": tape_sha,
                    "model_sha": model_sha,
                    "trials": len(selection),
                },
                "report_sha",
            )
            round_store.write_json("report.json", report)
        parent = report["report_sha"]
        steps.append(
            {
                "round": index,
                "report_sha": parent,
                "working_adoption": report["working_adoption"],
                "trials": report["trials"],
            }
        )
        if index % 10 == 0 or report["working_adoption"]:
            print(index, group, method, "current promotions", len(accepted), flush=True)
    fixed = c.seal(
        {
            "study_sha": starting_report["study_sha"],
            "rounds": steps,
            "promoted_rounds": accepted,
            "final_comparison_sha": prior._sha(p.p),
        },
        "lock_sha",
    )
    store.write_json("locked-chain.json", fixed)
    results = {
        year: score.compare(first, current, score.years == year, intervals=True)
        for year in YEARS
    }
    results["all"] = score.compare(first, current, intervals=True)
    original = test.source.eq("saved_morning_original").to_numpy()[score.starts]
    morning = (
        score.compare(first, current, original, intervals=True)
        if original.any()
        else None
    )
    complete = source["matched"] == source["expected"]
    tape = store.write_parquet(
        "frozen-candidate.parquet",
        test.assign(**{f"candidate_{h}": p.p[target, i] for i, h in enumerate(head)}),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "lock_sha": fixed["lock_sha"],
                "forecast_sha": c.file_sha(tape),
                "period": source["period"],
                "expected_races": source["expected"],
                "covered_races": source["matched"],
                "missing": source["missing"],
                "complete_turf_coverage": complete,
                "rounds_completed": len(steps),
                "trials": sum(item["trials"] for item in steps),
                "working_adoptions": len(accepted),
                "comparison_to_current_v3": results,
                "saved_morning": morning,
                "training_recipe_candidate": bool(accepted)
                and complete
                and all(x["all_three"] for x in results.values())
                and bool(morning and morning["all_three"]),
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
