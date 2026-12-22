"""Refit complete JRDB hurdle models on a chronological schedule and compare to v7."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v7_obstacle_research_baseline as baseline

common, native, training = baseline.common, baseline.src, baseline.v1
KEYS, LABELS, HEADS = baseline.KEYS, baseline.LABELS, baseline.HEADS
OUT = baseline.ref.ROOT / "stable-v7-hurdle-full-walkforward-20261203-v1"
YEARS = (2024, 2025, 2026)
TRAIN_LABEL_LAG = 8
WINDOW_YEARS = 8
CONTEXT = (
    "recent_hurdle_experience",
    "recent_hurdle_quality",
    "recent_route_support",
    "recent_route_quality",
    "recent_route_completion",
    "recent_route_top3",
    "relative_recent_route_quality",
)
ARMS = {
    "annual_base_full": (False, None),
    "halfyear_base_full": (False, None),
    "halfyear_route_full": (True, None),
    "halfyear_route_8y": (True, WINDOW_YEARS),
}
HISTORY = [
    *KEYS,
    "track_code",
    "venue_code",
    "distance",
    "field_size",
    "result_status",
    "finish_order",
]


class RouteHistory:
    """Summarize prior hurdle starts by recency, course, and distance."""

    def __init__(self, frame):
        jumps = frame.loc[frame.track_code.eq(3), HISTORY].sort_values(KEYS[:2])
        common.require(
            not jumps.duplicated(["horse_id", "race_date"]).any(),
            "HURDLE_WALKFORWARD_AMBIGUOUS_PAST_START",
        )
        self.horses = jumps.groupby("horse_id", sort=False).indices
        self.dates = jumps.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
        self.venues = pd.to_numeric(jumps.venue_code, errors="raise").to_numpy(float)
        self.distances = jumps.distance.to_numpy(float)
        rank = jumps.finish_order.to_numpy(dtype=float, na_value=np.nan)
        self.finished = jumps.result_status.eq("finished").to_numpy(bool) & np.isfinite(
            rank
        )
        self.top3 = self.finished & (rank <= 3)
        size = jumps.field_size.to_numpy(float)
        self.quality = np.where(
            self.finished, 1 - (rank - 1) / (size - 1).clip(1), 0
        ).clip(0, 1)

    def project(self, rows):
        days = rows.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)
        projected = np.full((len(rows), len(CONTEXT) - 1), np.nan)
        projected[:, [0, 2]] = 0
        for i, (horse, day, venue, distance) in enumerate(
            zip(rows.horse_id, days, rows.venue, rows.distance, strict=True)
        ):
            starts = self.horses.get(horse)
            if starts is None:
                continue
            ages = day - self.dates[starts]
            valid = (ages >= native.LAG_DAYS) & (ages <= 720)
            if not valid.any():
                continue
            last, ages = starts[valid], ages[valid]
            recency = np.exp2(-ages / 180.0)
            proximity = np.exp(-abs(self.distances[last] - distance) / 450.0)
            route = recency * proximity * np.where(self.venues[last] == venue, 1.0, 0.5)
            projected[i] = (
                recency.sum(),
                np.dot(recency, self.quality[last]) / recency.sum(),
                route.sum(),
                np.dot(route, self.quality[last]) / route.sum(),
                np.dot(route, self.finished[last]) / route.sum(),
                np.dot(route, self.top3[last]) / route.sum(),
            )
        result = pd.DataFrame(projected, columns=CONTEXT[:-1], index=rows.index)
        level = result.recent_route_quality
        relative = level - level.groupby(rows.race_id, sort=False).transform("median")
        result[CONTEXT[-1]] = relative
        return pd.concat([rows, result], axis=1)


def _load_data(pins):
    root, folder = baseline.deployed.ROOT, baseline.ref.DATA
    proof, control = baseline.load(pins)
    active = baseline.risk.reference._read(
        baseline.serving.obstacle_collateral_activation_path(root), "active_sha", pins
    )
    manifest = baseline.risk.reference._read(
        folder / "manifest.json", "manifest_sha", pins
    )
    release_path = baseline.serving.obstacle_release_path(root)
    recipe_source = baseline.risk.reference._read(release_path, "release_sha", pins)
    common.require(
        recipe_source["data_sha"] == manifest["manifest_sha"]
        and recipe_source["same_day_win_or_place_odds"] is False
        and manifest["same_day_odds_in_features"] is False
        and manifest["features"] == list(native.FEATURES)
        and manifest["feature_history_lag_days"] == native.LAG_DAYS
        and active["release_sha"] == proof["v7_release_sha"]
        and baseline.serving.obstacle_release_for(
            root, date.fromisoformat(active["effective_date"]), now=datetime.now(UTC)
        )
        == active,
        "HURDLE_WALKFORWARD_SIGNED_INPUTS",
    )
    for name in (
        "features.parquet",
        "labels.parquet",
        "morning-features.parquet",
        "morning-labels.parquet",
        "history.parquet",
    ):
        path = training._manifest_file(folder, manifest, name)
        pins[str(path)] = common.file_sha(path)
    history = pd.read_parquet(folder / "history.parquet", columns=native.HISTORY)
    archived, _ = training._dataset_rows(folder, manifest)
    training_morning, morning = training._dataset_rows(folder, manifest, morning=True)
    observed = control.loc[control.cohort.eq("morning")].reset_index(drop=True)
    # V7 archived one extra official result after the base dataset was sealed.
    # Match all five common observed races, then use the signed v7 labels for all six.
    baseline._align(
        training_morning,
        observed.loc[observed.race_id.isin(training_morning.race_id)],
        [*KEYS, *LABELS],
    )
    baseline._align(observed, morning)
    morning = morning.merge(observed[[*KEYS, *LABELS]], on=KEYS, validate="one_to_one")
    morning_rows, receipts = [], {}
    for stamp, day_rows in morning.groupby("race_date", sort=True):
        cutoff = datetime.fromisoformat(manifest["morning_form"][stamp]["cutoff"])
        known, recent = native.production_history(
            root,
            date.fromisoformat(stamp),
            cutoff,
            history,
            archive_ready_at=datetime.fromisoformat(manifest["archive_ready_at"]),
        )
        common.require(
            recent == proof["morning_formal_sed"][stamp]
            and recent == manifest["morning_form"][stamp]["formal_sed"],
            "HURDLE_WALKFORWARD_MORNING_RECEIPTS",
        )
        morning_rows.append(RouteHistory(known).project(day_rows))
        receipts[stamp] = {"forecast_cutoff": cutoff.isoformat(), "formal_sed": recent}
    return (
        RouteHistory(history).project(archived),
        pd.concat(morning_rows, ignore_index=True),
        control,
        recipe_source["recipe"],
        proof,
        receipts,
    )


def _fit(rows, anchor, recipe, use_context, window, store):
    cutoff = (anchor - timedelta(days=TRAIN_LABEL_LAG)).isoformat()
    tune_start = anchor.replace(year=anchor.year - 1).isoformat()
    fit_start = (
        anchor.replace(year=anchor.year - 1 - window).isoformat()
        if window
        else "2007-01-01"
    )
    fit = rows.loc[rows.race_date.ge(fit_start) & rows.race_date.lt(tune_start)]
    tune = rows.loc[rows.race_date.between(tune_start, cutoff)]
    columns = [*native.FEATURES, *CONTEXT] if use_context else list(native.FEATURES)
    common.require(
        set(columns).isdisjoint([*KEYS, *LABELS])
        and all("odds" not in column for column in columns)
        and fit.race_date.max()
        < tune.race_date.min()
        <= tune.race_date.max()
        <= cutoff,
        "HURDLE_WALKFORWARD_FIT_BOUNDARY",
    )
    model, spec = training._model(fit, tune, recipe, columns)
    signature = (
        f"{anchor.isoformat()}-{'route' if use_context else 'base'}-{window or 'full'}"
    )
    model_path = store.write_bytes(
        f"models/{signature}.txt", model.model_to_string().encode()
    )
    spec_path = store.write_json(f"models/{signature}.json", spec)
    loaded = lgb.Booster(model_file=str(model_path))
    common.require(
        loaded.feature_name() == columns
        and loaded.current_iteration() == recipe["trees"],
        "HURDLE_WALKFORWARD_NATIVE_REFIT",
    )
    fitted = {
        "anchor": anchor.isoformat(),
        "fit_first": fit.race_date.min(),
        "fit_last": fit.race_date.max(),
        "calibration_first": tune.race_date.min(),
        "calibration_last": tune.race_date.max(),
        "fit_races": fit.race_id.nunique(),
        "calibration_races": tune.race_id.nunique(),
        "fitted_trees": loaded.current_iteration(),
        "context_split_counts": {
            k: int(v)
            for k, v in zip(columns, loaded.feature_importance(), strict=True)
            if k in CONTEXT
        },
        "model": {
            "path": str(model_path.relative_to(store.root)),
            "sha256": common.file_sha(model_path),
        },
        "model_inputs": {
            "path": str(spec_path.relative_to(store.root)),
            "sha256": common.file_sha(spec_path),
        },
    }
    print(signature, fitted["fit_races"], fitted["calibration_races"], flush=True)
    return loaded, spec, fitted


def _aligned(rows, cohort, control):
    baseline._align(rows, control.loc[control.cohort.eq(cohort)], [*KEYS, *LABELS])
    return control.loc[control.cohort.eq(cohort), list(HEADS)].to_numpy(float)


def _predict(model, spec, fitted, rows):
    common.require(
        date.fromisoformat(fitted["calibration_last"]) + timedelta(days=TRAIN_LABEL_LAG)
        <= date.fromisoformat(rows.race_date.min()),
        "HURDLE_WALKFORWARD_PREDICT_BOUNDARY",
    )
    probabilities = training._probabilities(model, rows, spec)
    polluted = rows.assign(jra_win_odds=1.01, jra_place_odds=999.0)
    np.testing.assert_array_equal(
        probabilities, training._probabilities(model, polluted, spec)
    )
    return probabilities


def _score(rows, forecasts):
    layout = training.labels._fast_layout(rows)
    starts = np.r_[0, layout[0].cumsum()[:-1]]
    _, day_ids = np.unique(rows.race_date.to_numpy()[starts], return_inverse=True)
    events = {
        name: training.evaluation._events(rows, values, layout)
        for name, values in forecasts.items()
    }
    scores = {name: {} for name in forecasts}
    for metric in training.METRICS:
        base_loss, weight = events["production_v7"][metric]
        day_weight = np.bincount(day_ids, weights=weight)
        common.require(weight.sum() > 0, "HURDLE_WALKFORWARD_UNSCORABLE_METRIC")
        for name, values in events.items():
            loss, other_weight = values[metric]
            common.require(
                np.array_equal(weight, other_weight), "HURDLE_WALKFORWARD_ROSTER"
            )
            score = float(loss.sum() / weight.sum())
            delta = float((loss - base_loss).sum() / weight.sum())
            scores[name][metric] = {
                "loss": score,
                "difference_vs_v7": delta,
                "difference_vs_v7_day95": None
                if name == "production_v7"
                else training._resample(
                    np.bincount(day_ids, weights=loss - base_loss), day_weight
                ),
            }
    return {
        "races": len(starts),
        "runners": len(rows),
        "days": int(day_ids.max()) + 1,
        "official_place_runners": len(layout[4]),
        "scores": scores,
        "all_three_lower_than_v7": [
            name
            for name in ARMS
            if all(v["difference_vs_v7"] < 0 for v in scores[name].values())
        ],
    }


def _forecast(values):
    return {
        name: values[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
        for name in ("production_v7", *ARMS)
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): common.file_sha(Path(path))
        for path in (__file__, training.__file__, native.__file__, baseline.__file__)
    }
    archive, morning, control, recipe, release, receipts = _load_data(pins)
    registration = common.seal(
        {
            "inputs": pins,
            "v7_release_sha": release["v7_release_sha"],
            "lightgbm_recipe": recipe,
            "same_day_jra_win_or_place_odds_in_forecast": False,
            "source": "Signed JRDB archive features and SED outcomes. Archived racecards and prior results reconstructed retrospectively; the exact acquisition cutoff is verified for saved morning only.",
            "native_feature_history_lag_days": native.LAG_DAYS,
            "fit_and_calibration_label_lag_days": TRAIN_LABEL_LAG,
            "calibration": "Prior twelve months, with last eight days withheld. All fit labels predate calibration labels.",
            "combined_teacher_years": YEARS[:2],
            "later_year_diagnostic": YEARS[-1],
            "morning_protocol": "Reuse the calendar-period fitted model on all November saved morning races with the signed production v7 outcomes and receipts.",
            "recipes": ARMS,
            "route_features": list(CONTEXT),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits, periods, predictions = {}, {}, []
    for cohort, rows in [
        *(
            (str(year), archive.loc[archive.race_date.str.startswith(str(year))])
            for year in YEARS
        ),
        ("morning", morning),
    ]:
        incumbent = _aligned(rows, cohort, control)
        merged = rows[[*KEYS, *LABELS]].assign(cohort=cohort).reset_index(drop=True)
        for head, value in zip(HEADS, incumbent.T, strict=True):
            merged[f"production_v7_{head}"] = value
        days = pd.to_datetime(rows.race_date)
        for name, (use_context, window) in ARMS.items():
            candidates = np.empty((len(rows), 3))
            halfyear = days.dt.month.gt(6) & (name != "annual_base_full")
            for is_h2 in sorted(halfyear.unique()):
                take = halfyear.eq(is_h2).to_numpy(bool)
                anchor = date(int(days.dt.year.iloc[0]), 7 if is_h2 else 1, 1)
                key = (anchor, use_context, window)
                if key not in fits:
                    fits[key] = _fit(
                        archive, anchor, recipe, use_context, window, store
                    )
                candidates[take] = _predict(*fits[key], rows.loc[take])
            for head, value in zip(HEADS, candidates.T, strict=True):
                merged[f"{name}_{head}"] = value
        predictions.append(merged)
        periods[cohort] = _score(merged, _forecast(merged))
    rows = pd.concat(predictions, ignore_index=True)
    teacher = rows.loc[rows.cohort.isin([str(y) for y in YEARS[:2]])]
    periods["teacher_2024_2025"] = _score(teacher, _forecast(teacher))
    path = store.write_parquet("predictions.parquet", rows)
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "periods": periods,
                "fit_count": len(fits),
                "fits": [value[2] for value in fits.values()],
                "predictions_sha": common.file_sha(path),
                "morning_receipts": receipts,
                "controls": release["basis"],
                "all_three_lower_in_teacher_2026_and_morning": sorted(
                    set.intersection(
                        *(
                            set(periods[cohort]["all_three_lower_than_v7"])
                            for cohort in ("teacher_2024_2025", "2026", "morning")
                        )
                    )
                ),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
