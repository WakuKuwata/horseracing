"""Refit the flat JRDB ranker and compare fixed features and training schedules."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import refine_stable_search as refinement
from . import stable_v13_forward_residuals as comparison
from . import stable_v15_clock_cutoff_profiles as clock
from . import stable_v16_research_baseline as production

c, p = production.c, production.p
KEYS, HEADS = production.KEYS, production.HEADS
SOURCE = production.ROOT / "stable-refinement300-20261130-v1"
FOUNDATION = refinement.ROOT / (
    "artifacts/source-exclusive180/stable-forecast/releases/jrdb-stable-pl-600-pace-workout-v2"
)
MORNING = production.ROOT / "20261121-20261130-history-v1/manifest.json"
YEARS = (2023, 2024, 2025, 2026)
MIN_DAY = "2016-01-01"
CLOCK = ["past_relative_clock_rank_300d", "past_field_clock_spread_300d"]
SCHEDULES = {
    "annual_all": (12, None),
    "annual_recent4": (12, 4),
    "semiannual_recent4": (6, 4),
}
FEATURES = {"base": [], "clock": CLOCK}


def _order(frame):
    return frame.sort_values([*KEYS[:2], "horse_number"], kind="stable").reset_index(
        drop=True
    )


def _checked_file(path, expected, pins):
    c.require(c.file_sha(path) == expected, f"FLAT_REFIT_SOURCE_CHANGED: {path.name}")
    pins[str(path)] = expected
    return path


def _inputs(pins):
    registration = production._doc(
        SOURCE / "registration.json", "registration_sha", pins
    )
    file = SOURCE / "features.parquet"
    historical = _checked_file(file, registration["sources"][str(file)], pins)
    release = production._doc(FOUNDATION / "manifest.json", "release_sha", pins)
    report = production._doc(SOURCE / "report.json", "report_sha", pins)
    spec = c.read(
        _checked_file(
            FOUNDATION / "model-inputs.json",
            release["files"]["model-inputs.json"],
            pins,
        )
    )
    numeric, categorical = spec["numeric"], spec["categorical"]
    recipe = report["historical_replays"]["2026"]["candidates"][release["recipe"]][
        "config"
    ]
    c.require(
        report["report_sha"] == release["search_report_sha"]
        and report["registration_sha"] == registration["registration_sha"]
        and recipe
        == {
            "features": "pace_and_workout",
            "objective": "reference_residual",
            "profile": "deep",
        }
        and numeric == registration["variants"][recipe["features"]]
        and categorical == refinement.CATEGORIES
        and spec["reference_offset"] == 0.65
        and not set(numeric + categorical + CLOCK).intersection(
            refinement.odds.GROUPS["W"] + refinement.odds.GROUPS["P"]
        ),
        "FLAT_REFIT_FEATURE_CONTRACT",
    )
    morning_dir = SOURCE / "morning-replay"
    morning_source = production._doc(
        morning_dir / "morning-inputs.json", "morning_sha", pins
    )
    morning_replay = production._doc(
        morning_dir / "morning-replay.json", "morning_replay_sha", pins
    )
    c.require(
        morning_source["odd_prices_at_target_used"] is False
        and morning_source["registered_recipe_sha"] == registration["registration_sha"]
        and morning_replay["morning_replay_sha"] == release["verified_morning_sha"]
        and morning_replay["source_sha"]
        == pins[str(morning_dir / "morning-inputs.json")],
        "FLAT_REFIT_MORNING_BINDING",
    )
    name = "morning-features.parquet"
    saved = _checked_file(
        morning_dir / name, morning_source["files"][name]["sha256"], pins
    )
    _checked_file(MORNING, morning_source["morning_manifest"], pins)
    manifest = refinement.rank._manifest(MORNING, "jrdb-morning-dataset-v1")
    archive, form_path = production.engine._archive(
        c.ROOT, release["history_release_sha"]
    )
    for path in (form_path, form_path.with_name("manifest.json")):
        pins[str(path)] = c.file_sha(path)
    forms = pd.read_parquet(form_path, columns=production.engine.HISTORY_COLUMNS)
    columns = list(dict.fromkeys([*KEYS, *clock.CARD, *numeric, *categorical]))
    rows = _order(pd.read_parquet(historical, columns=[*columns, "finish_order"]))
    morning = _order(pd.read_parquet(saved, columns=columns))
    return (
        rows,
        morning,
        forms,
        archive,
        manifest,
        numeric,
        categorical,
        registration["historic_source_limit"],
    )


def _clock_history(rows, form):
    ledger = clock._facts(form)
    result = []
    for _, frame in rows.groupby(rows.race_date.str[:7], sort=False):
        sizes = refinement.odds.sizes_from_ids(frame.race_id.to_numpy())
        panel = SimpleNamespace(
            sizes=sizes,
            starts=np.r_[0, sizes.cumsum()[:-1]],
            races=np.repeat(np.arange(len(sizes)), sizes),
        )
        result.append(
            clock._features(panel, frame, ledger)[300][
                "clock_quality_conditional_on_rank"
            ]
        )
    return np.concatenate(result)


def _clock_morning(rows, frames, forms, archive, manifest):
    blocks, receipts = [], {}
    for side, (_, saved) in frames.items():
        panel = p.Panel(saved)
        arrays, refs = clock._morning(panel, side, forms, archive, manifest)
        blocks.append(
            panel.rows[KEYS].assign(
                **dict(
                    zip(
                        CLOCK,
                        arrays[300]["clock_quality_conditional_on_rank"].T,
                        strict=True,
                    )
                )
            )
        )
        receipts[side] = refs
    # Only score the complete, signed race rosters. Excluded races stay unscored.
    projected = _join(
        pd.concat([v[1][KEYS] for v in frames.values()]),
        rows,
        rows.columns.difference(KEYS),
    )
    projected = _join(projected, pd.concat(blocks), CLOCK)
    return _order(projected), receipts


def _join(reference, source, columns):
    result = reference.merge(
        source[[*KEYS, *columns]],
        how="left",
        on=KEYS,
        validate="one_to_one",
        indicator=True,
    )
    c.require(result["_merge"].eq("both").all(), "FLAT_REFIT_MISSING_EVALUATION_RUNNER")
    return result.drop(columns="_merge")


def _folds(months, window):
    for year in YEARS:
        for month in range(1, 13, months):
            start = date(year, month, 1)
            stop = date(year + (month + months > 12), (month + months - 1) % 12 + 1, 1)
            calibration = start.replace(year=year - 1)
            first = (
                MIN_DAY
                if window is None
                else calibration.replace(year=calibration.year - window).isoformat()
            )
            yield first, calibration.isoformat(), start.isoformat(), stop.isoformat()


def _partition(rows, bounds):
    first, calibration, start, stop = bounds
    days = rows.race_date
    frames = tuple(
        rows.loc[mask].reset_index(drop=True)
        for mask in (
            days.ge(first) & days.lt(calibration),
            days.ge(calibration) & days.lt(start),
            days.ge(start) & days.lt(stop),
        )
    )
    observed = [(frame.race_date.min(), frame.race_date.max()) for frame in frames]
    c.require(
        all(len(frame) > 0 for frame in frames)
        and first
        <= observed[0][0]
        <= observed[0][1]
        < calibration
        <= observed[1][0]
        <= observed[1][1]
        < start
        <= observed[2][0]
        <= observed[2][1]
        < stop,
        "FLAT_REFIT_FOLD_DATE_ORDER",
    )
    return frames


def _predict(booster, rows, spec):
    sizes = refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    score = booster.predict(design_matrix(rows, spec), raw_score=True, num_threads=1)
    values = refinement._marginals(
        score + refinement._offset(rows), sizes, spec["temperatures"]
    )
    return rows[KEYS].assign(**dict(zip(HEADS, values.T, strict=True)))


def _fit(rows, morning, bounds, numeric, categorical, folder):
    train, tune, test = _partition(rows, bounds)
    cats, observed = category_maps(train, categorical)
    spec = {
        "numeric": numeric,
        "categorical": categorical,
        "cat_maps": cats,
        "observed_categories": observed,
        "reference_offset": 0.65,
    }
    ranks, objective = refinement._weighted_objective(
        train, "reference_residual", None, int(bounds[2][:4])
    )
    profile = refinement.PROFILES["deep"]
    dataset = lgb.Dataset(
        np.asfortranarray(design_matrix(train, spec)),
        label=ranks,
        init_score=refinement._offset(train),
        feature_name=numeric + categorical,
        categorical_feature=categorical,
    )
    booster = lgb.train(
        {
            **refinement.rank.PARAMS,
            "objective": objective,
            **{
                key: profile[key]
                for key in (
                    "num_leaves",
                    "learning_rate",
                    "min_data_in_leaf",
                    "lambda_l2",
                )
            },
        },
        dataset,
        num_boost_round=profile["trees"],
    )
    c.require(booster.current_iteration() == profile["trees"], "FLAT_REFIT_TREE_COUNT")
    tune_scores = booster.predict(
        design_matrix(tune, spec), raw_score=True, num_threads=1
    )
    spec["temperatures"] = refinement._temperatures(
        tune_scores + refinement._offset(tune), tune, "stage"
    )
    model = booster.model_to_string()
    reloaded = lgb.Booster(model_str=model, params={"num_threads": 1})
    historical = _predict(reloaded, test, spec)
    metrics = {
        "tree_count": booster.current_iteration(),
        "train_rows": len(train),
        "calibration_rows": len(tune),
        "test_rows": len(test),
        "train_through": train.race_date.max(),
        "calibration_through": tune.race_date.max(),
        "temperatures": spec["temperatures"],
    }
    before, stop = bounds[2:]
    capture = morning.loc[
        morning.race_date.ge(before) & morning.race_date.lt(stop)
    ].reset_index(drop=True)
    if len(capture):
        saved = _predict(reloaded, capture, spec)
        changed = capture.assign(
            win_odds=500.0,
            place_odds=44.0,
            odds10_win=1.01,
            place_low=1.02,
            place_high=3.00,
        )
        np.testing.assert_array_equal(
            saved[HEADS], _predict(reloaded, changed, spec)[HEADS]
        )
        metrics["same_day_odds_mutation_invariant"] = True
    else:
        saved = None
    folder.write_bytes("model.txt", model.encode())
    folder.write_json("model-inputs.json", spec)
    metrics["model_sha"] = c.file_sha(folder.root / "model.txt")
    metrics["model_inputs_sha"] = c.file_sha(folder.root / "model-inputs.json")
    return historical, saved, metrics


def _compare(reference, candidate):
    result = {}
    for role, ref in reference.items():
        panel = p.Panel(ref)
        paired = _join(panel.rows[KEYS], candidate[role], HEADS)
        values = paired[HEADS].to_numpy(float)
        panel.check(values)
        event = comparison._vector_scores(panel, values)
        result[role] = panel.base, event, panel.days
    historic = [str(year) for year in YEARS]
    return {
        "archive": comparison._summary(result, historic),
        **{
            role: comparison._summary(result, [role]) for role in [*historic, "morning"]
        },
    }


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    active, frames = production.load(pins)
    rows, saved, forms, archive, manifest, numeric, categories, limit = _inputs(pins)
    fold_specs = {name: list(_folds(*config)) for name, config in SCHEDULES.items()}
    pins[str(Path(__file__).resolve())] = c.file_sha(Path(__file__))
    registration = c.seal(
        {
            "control": active["model_version"],
            "input_files": pins,
            "folds": fold_specs,
            "feature_sets": {name: numeric + extra for name, extra in FEATURES.items()},
            "categorical": categories,
            "same_day_jra_win_place_odds_probability_input": False,
            "clock_profile": {
                "minimum_lag_days": clock.LAG,
                "scope_days": clock.LOOKBACK,
                "half_life_days": 300,
            },
            "calibration": "one year immediately before each prediction block, after tree fit",
            "lightgbm": lgb.__version__,
            "profile": refinement.PROFILES["deep"],
            "archived_input_limit": limit,
            "saved_morning_reused_from_previous_v16_studies": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    print(
        f"Registered {sum(map(len, fold_specs.values())) * len(FEATURES)} complete tree fits",
        flush=True,
    )
    rows = rows.assign(**dict(zip(CLOCK, _clock_history(rows, forms).T, strict=True)))
    morning, receipts = _clock_morning(saved, frames, forms, archive, manifest)
    panels = {
        side: {
            **{
                str(year): archive.loc[archive.race_date.str[:4].eq(str(year))]
                for year in YEARS
            },
            "morning": saved,
        }
        for side, (archive, saved) in frames.items()
    }
    results, scored = {}, {}
    for schedule, folds in fold_specs.items():
        for features, extra in FEATURES.items():
            name = f"{schedule}_{features}"
            historic, captures, stats = [], [], {}
            for bounds in folds:
                block = bounds[2]
                folder = ArtifactStore(store.root / "models" / name / block)
                tested, observed, details = _fit(
                    rows, morning, bounds, numeric + extra, categories, folder
                )
                historic.append(tested)
                if observed is not None:
                    captures.append(observed)
                stats[block] = details
                print(
                    name,
                    block,
                    details["train_rows"],
                    details["tree_count"],
                    flush=True,
                )
            past = pd.concat(historic, ignore_index=True)
            observed = pd.concat(captures, ignore_index=True)
            candidates = {
                "morning": observed,
                **{
                    str(year): past.loc[past.race_date.str[:4].eq(str(year))]
                    for year in YEARS
                },
            }
            results[name] = {
                "fits": stats,
                "vs_production": {},
                "vs_same_schedule_base": {},
            }
            scored[name] = {}
            for side, reference in panels.items():
                results[name]["vs_production"][side] = _compare(reference, candidates)
                if features != "base":
                    results[name]["vs_same_schedule_base"][side] = _compare(
                        scored[f"{schedule}_base"][side],
                        candidates,
                    )
                scored[name][side] = {
                    role: _join(ref.drop(columns=HEADS), candidates[role], HEADS)
                    for role, ref in reference.items()
                }
            for role, frame in (("archive", past), ("morning", observed)):
                path = store.write_parquet(f"predictions/{name}-{role}.parquet", frame)
                results[name][f"{role}_prediction_sha"] = c.file_sha(path)
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "control": active,
            "results": results,
            "saved_morning_formal_sed": receipts,
            "same_day_jra_win_place_odds_probability_input": False,
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output)


if __name__ == "__main__":
    main()
