"""Compare frozen and refreshed training windows for the fixed obstacle finalist."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v7_hurdle_native_inputs_walkforward as finalist

base = finalist.original
baseline, common, native, training = (
    base.baseline,
    base.common,
    base.native,
    base.training,
)
KEYS, LABELS, HEADS = base.KEYS, base.LABELS, base.HEADS
FINALIST = "halfyear_kyi_clock_collateral_route"
WINDOWS = {
    "expanding_2007": None,
    "recent8": 8,
    "recent5": 5,
    "recent3": 3,
    "recent1": 1,
}
SCHEDULES = {"fixed": 0, "biennial": 24, "annual": 12, "halfyear": 6}
FIRST_YEAR = base.YEARS[0]
ANCHORS = tuple(date(year, month, 1) for year in base.YEARS for month in (1, 7))
OUT = baseline.ref.ROOT / "stable-hurdle-training-windows-20261203-v2"


def _anchor(day, cadence):
    if cadence == 0:
        return ANCHORS[0]
    age = 12 * (day.year - FIRST_YEAR) + day.month - 1
    offset = (age // cadence) * cadence
    return date(FIRST_YEAR + offset // 12, offset % 12 + 1, 1)


def _fold(archive, anchor, years):
    tune_start = anchor.replace(year=anchor.year - 1)
    last_known = (anchor - timedelta(days=base.TRAIN_LABEL_LAG)).isoformat()
    first = (
        date(2007, 1, 1)
        if years is None
        else tune_start.replace(year=tune_start.year - years)
    )
    day = archive.race_date
    learned = archive.loc[day.ge(first.isoformat()) & day.lt(tune_start.isoformat())]
    calibrated = archive.loc[day.between(tune_start.isoformat(), last_known)]
    common.require(
        not learned.empty
        and not calibrated.empty
        and learned.race_date.max()
        < calibrated.race_date.min()
        <= calibrated.race_date.max()
        <= last_known,
        "HURDLE_WINDOW_DATE_SPLIT",
    )
    return {
        "anchor": anchor.isoformat(),
        "fit_first": learned.race_date.min(),
        "fit_last": learned.race_date.max(),
        "calibration_first": calibrated.race_date.min(),
        "calibration_last": calibrated.race_date.max(),
        "fit_races": learned.race_id.nunique(),
        "calibration_races": calibrated.race_id.nunique(),
        "fitted_trees": 100,
    }


def _score(rows, forecasts, pairs):
    layout = training.labels._fast_layout(rows)
    starts = np.r_[0, layout[0].cumsum()[:-1]]
    _, days = np.unique(rows.race_date.to_numpy()[starts], return_inverse=True)
    events = {
        name: training.evaluation._events(rows, values, layout)
        for name, values in forecasts.items()
    }

    def paired(candidate, reference):
        comparison = {}
        for metric in training.METRICS:
            loss, denominator = events[candidate][metric]
            control, check = events[reference][metric]
            np.testing.assert_array_equal(denominator, check)
            by_day = np.bincount(days, weights=loss - control)
            day_weights = np.bincount(days, weights=denominator)
            comparison[metric] = {
                "delta": float(by_day.sum() / day_weights.sum()),
                "day95": training._resample(by_day, day_weights),
            }
        return comparison

    incumbent = "production_v7"
    scores = {}
    for name, values in events.items():
        comparison = paired(name, incumbent) if name != incumbent else {}
        scores[name] = {
            metric: {
                "loss": float(loss.sum() / weight.sum()),
                "difference_vs_v7": comparison.get(metric, {}).get("delta", 0.0),
                "difference_vs_v7_day95": comparison.get(metric, {}).get("day95"),
            }
            for metric, (loss, weight) in values.items()
            if metric in training.METRICS
        }
    return {
        "races": len(starts),
        "runners": len(rows),
        "days": int(days.max()) + 1,
        "official_place_runners": len(layout[4]),
        "scores": scores,
        "all_three_lower_than_v7": [
            name
            for name in forecasts
            if all(value["difference_vs_v7"] < 0 for value in scores[name].values())
        ],
        "paired_policy_deltas": {
            f"{candidate}__vs__{reference}": paired(candidate, reference)
            for candidate, reference in pairs
        },
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    modules = (finalist, base, training)
    pins = {
        str(Path(path)): common.file_sha(Path(path))
        for path in (__file__, *(m.__file__ for m in modules))
    }
    archive, morning, control, recipe, release, receipts = base._load_data(pins)
    read = baseline.risk.reference._read
    old_report = read(finalist.OUT / "report.json", "report_sha", pins)
    old_reg = read(finalist.OUT / "registration.json", "registration_sha", pins)
    old_values = baseline.risk.reference._parquet(
        finalist.OUT / "predictions.parquet", old_report["predictions_sha"], pins
    )
    common.require(
        old_report["registration_sha"] == old_reg["registration_sha"]
        and old_reg["v7_release_sha"] == release["v7_release_sha"]
        and old_reg["same_day_odds_in_predictors"] is False
        and list(old_reg["arms"][FINALIST]) == list(finalist.ARMS[FINALIST]),
        "HURDLE_WINDOW_FINALIST_BINDING",
    )
    archive, morning = finalist._production_inputs(archive, morning, pins, receipts)
    numeric = [*native.FEATURES, *finalist.ARMS[FINALIST]]
    folds = {
        (window, anchor): _fold(archive, anchor, years)
        for window, years in WINDOWS.items()
        for anchor in ANCHORS
    }
    policies = {
        f"{schedule}_{window}": (cadence, window)
        for schedule, cadence in SCHEDULES.items()
        for window in WINDOWS
    }
    registration = common.seal(
        {
            "inputs": pins,
            "control": release["v7_release_sha"],
            "fixed_features": numeric,
            "recipe": recipe,
            "training_windows_years": WINDOWS,
            "update_cadence_months": SCHEDULES,
            "fixed_model_anchor": ANCHORS[0].isoformat(),
            "scheduled_folds": {
                f"{w}/{d.isoformat()}": f for (w, d), f in folds.items()
            },
            "calibration": "one trailing year held out from learning, outcomes through anchor−8 only",
            "outcomes": "winner NLL, runner top2 Brier, official paid-place Brier at observed payout depth",
            "same_day_jra_odds_in_predictors": False,
            "archived_input_limit": old_reg["archive_timing_limit"],
            "morning_input_contract": old_reg["morning_timing"],
            "previous_study_also_scored_same_evaluation_dates": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    models, fits = {}, []
    for (window, anchor), fold in folds.items():
        fitted = finalist._fit(archive, fold, recipe, numeric, window, store)
        models[window, anchor] = fitted
        fits.append(fitted[2])

    slices = {
        str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
        for year in base.YEARS
    }
    slices["morning"] = morning
    parts = []
    for period, rows in slices.items():
        incumbent = base._aligned(rows, period, control)
        prior = old_values.loc[old_values.cohort.eq(period)]
        baseline._align(rows, prior, [*KEYS, *LABELS])
        np.testing.assert_array_equal(
            incumbent, prior[[f"production_v7_{h}" for h in HEADS]]
        )
        predictions = {"production_v7": incumbent}
        days = [date.fromisoformat(stamp) for stamp in rows.race_date]
        for name, (cadence, window) in policies.items():
            anchor_keys = pd.Series(
                [_anchor(day, cadence) for day in days], index=rows.index
            )
            values = np.empty((len(rows), len(HEADS)))
            for anchor in anchor_keys.unique():
                take = anchor_keys.eq(anchor)
                model, spec, details = models[window, anchor]
                capture = rows.loc[take]
                values[take.to_numpy()] = base._predict(model, spec, details, capture)
                if period == "morning":
                    market = capture.assign(**baseline.deployed.PRICE_MUTATION)
                    np.testing.assert_array_equal(
                        values[take.to_numpy()],
                        training._probabilities(model, market, spec),
                    )
            predictions[name] = values
        np.testing.assert_array_equal(
            predictions["halfyear_expanding_2007"],
            prior[[f"{FINALIST}_{h}" for h in HEADS]],
        )
        part = rows[[*KEYS, *LABELS]].assign(cohort=period)
        parts.append(
            part.assign(
                **{
                    f"{name}_{head}": values[:, i]
                    for name, values in predictions.items()
                    for i, head in enumerate(HEADS)
                }
            )
        )

    predictions = pd.concat(parts, ignore_index=True)
    eval_rows = {
        period: predictions.loc[predictions.cohort.eq(period)] for period in slices
    }
    eval_rows["teacher_2024_2025"] = predictions.loc[
        predictions.cohort.isin(("2024", "2025"))
    ]
    eval_rows["archive"] = predictions.loc[predictions.cohort.ne("morning")]
    pairs = [
        *(
            (f"{cadence}_{window}", f"{cadence}_expanding_2007")
            for cadence in SCHEDULES
            for window in WINDOWS
            if window != "expanding_2007"
        ),
        *(
            (f"{cadence}_{window}", f"fixed_{window}")
            for cadence in SCHEDULES
            if cadence != "fixed"
            for window in WINDOWS
        ),
        *((f"halfyear_{window}", f"annual_{window}") for window in WINDOWS),
    ]
    results = {}
    for period, rows in eval_rows.items():
        forecasts = {
            name: rows[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
            for name in ("production_v7", *policies)
        }
        results[period] = _score(rows, forecasts, pairs)
    path = store.write_parquet("predictions.parquet", predictions)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fit_count": len(fits),
                "policy_count": len(policies),
                "fits": fits,
                "periods": results,
                "prior_finalist_reproduced_bitwise_all_periods": True,
                "saved_morning_same_day_odds_mutation_invariant": True,
                "predictions_sha": common.file_sha(path),
                "morning_receipts": receipts,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
