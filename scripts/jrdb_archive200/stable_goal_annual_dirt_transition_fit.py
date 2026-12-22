"""Refit the dirt foundation with condition changes relative to earlier dirt exposure."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_transition as diagnosis
from . import stable_goal_dirt_new_peer_composition as prior

c, flat, parent, fitting = prior.c, prior.flat, prior.parent, prior.fitting
KEYS, HEADS, LABELS = prior.KEYS, prior.HEADS, prior.LABELS
OUT = diagnosis.OUT.with_name("stable-goal-annual-dirt-transition-fit-20261205-v1")
DEVELOPMENT = (2024, 2025)
HOLDOUT = (2022,)
CURRENT, CANDIDATE = "current_margin50", "dirt_condition_transition"
FEATURES = (
    "dirt_return_from_other_surface_recent",
    "dirt_exposure_relative_to_rivals",
    "dirt_latest_trip_gap_with_exposure",
    "dirt_opponent_exposure_for_limited_history",
)


def _project(rows):
    dirt = rows.track_code.eq(2)
    starts = pd.to_numeric(rows.form_surface_starts, errors="coerce").where(dirt)
    since = pd.to_numeric(rows.previous_days_ago, errors="coerce").where(dirt)
    previous_surface = rows.form_last_same_surface.where(dirt)
    previous_trip = pd.to_numeric(rows.form_last_distance_gap, errors="coerce").where(
        dirt
    )
    experience = np.log1p(starts.where(starts.ge(0)))
    field = rows.race_id
    rival_num = experience.fillna(0).groupby(field).transform(
        "sum"
    ) - experience.fillna(0)
    known_count = experience.notna().astype(int)
    rival_count = known_count.groupby(field).transform("sum") - known_count
    regular = starts.ge(3).where(starts.notna()).astype(float)
    proven_num = regular.fillna(0).groupby(field).transform("sum") - regular.fillna(0)
    rival_share = (proven_num / rival_count.where(rival_count.gt(0))).where(dirt)
    values = {
        FEATURES[0]: (
            previous_surface.eq(0) * np.exp2(-since.clip(lower=0) / 70)
        ).where(previous_surface.isin((0, 1))),
        FEATURES[1]: experience - rival_num / rival_count.where(rival_count.gt(0)),
        FEATURES[2]: (previous_trip.clip(0, 800) / 800) * experience.clip(0, 4),
        FEATURES[3]: (rival_share * starts.lt(3)).where(starts.notna()),
    }
    marks = rows[KEYS].assign(**values)
    c.require(
        marks.loc[~dirt, list(values)].isna().all().all(), "DIRT_TRANSITION_TURF_INPUT"
    )
    return marks


def _add(rows):
    marks = _project(rows)
    perturbed = rows.assign(
        **{**parent.ODDS_PROBES, "finish_order": 999, "win": False, "place": False}
    )
    pd.testing.assert_frame_equal(marks, _project(perturbed), check_exact=True)
    return flat._order(flat._join(rows, marks, FEATURES))


def _inputs(store):
    read, table = flat.production._doc, flat.production._table
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, prior.__file__, diagnosis.__file__, prior.pace.__file__)
    }
    diagnostic = read(diagnosis.OUT / "report.json", "report_sha", pins)
    diagnostic_plan = read(
        diagnosis.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        diagnostic["registration_sha"] == diagnostic_plan["registration_sha"]
        and set(diagnostic["by_year"]) == set(map(str, DEVELOPMENT))
        and diagnostic_plan["saved_morning_used"] is False,
        "DIRT_TRANSITION_FIXED_DIAGNOSTIC_SCOPE",
    )
    original = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    file = "training_full.parquet"
    training = table(fitting.OUT / file, original["files"][file], pins)
    training = flat._order(training.loc[training.race_date.lt("2026-01-01")])
    with patch.object(prior, "HOLDOUT_YEARS", HOLDOUT):
        held, census = prior._holdout_rosters(training, pins)
    c.require(census["2022"]["complete_races"] > 0, "DIRT_TRANSITION_FULL_YEAR")
    file = "dirt_archive_full.parquet"
    recent = table(fitting.OUT / file, original["files"][file], pins)
    modern = flat._order(
        recent.loc[recent.race_date.str[:4].isin(map(str, DEVELOPMENT))]
    )
    stock = parent.earlier._models(pins)
    pace = read(prior.pace.OUT / "raw-report.json", "report_sha", pins)
    tape = table(
        prior.pace.OUT / "archive.parquet", pace["files"]["archive.parquet"], pins
    )
    policy = parent.train.policy()
    specification = parent.train._contracts(pins, flat_recipe=policy["flat_recipe"])[
        "flat"
    ]
    c.require(
        not set(FEATURES) & set(specification["numeric"]),
        "DIRT_TRANSITION_FEATURE_DUPLICATE",
    )
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    receipt = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, receipt["files"][teacher.name], pins)
    targets = {"development": modern, "heldout": held}
    windows = [
        parent.train.period(date(year, month, 1), policy)
        for year in (*HOLDOUT, *DEVELOPMENT)
        for month in (1, 7)
    ]
    proposal = c.seal(
        {
            "hypothesis": "Recent dirt returns and large trip changes conditional on the runner's dirt experience and the rivals' history recover underestimation in the 2024–25 mixed-experience fields.",
            "fixed_candidate": CANDIDATE,
            "fixed_features": list(FEATURES),
            "development": ["2024-01-01", "2026-01-01"],
            "candidate_blind_holdout": ["2022-01-01", "2023-01-01"],
            "candidate_blind_history": "2022 was used in prior dirt studies. This specific change and all thresholds used only 2024–25 diagnostic residuals.",
            "source_pins": pins,
            "fixed_census": {
                name: {
                    "days": sorted(set(frame.race_date)),
                    "race_ids": sorted(set(frame.race_id)),
                }
                for name, frame in targets.items()
            },
            "archive_exclusions": census,
            "folds": windows,
            "reused_baseline": "Exact signed training-margin50 in 2024 and 2025, same recipe freshly refit in 2022. This is a raw foundation comparison.",
            "same_day_market_odds_predictors": False,
            "saved_morning_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", proposal)
    return proposal, training, targets, stock, tape, policy, specification, pins


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    plan, training, targets, stock, tape, policy, base, pins = _inputs(store)
    spec = {**base, "numeric": [*base["numeric"], *FEATURES]}
    training = _add(training)
    held = {name: _add(frame) for name, frame in targets.items()}
    forecasts = {name: [] for name in targets}
    receipts = {}
    for window in plan["folds"]:
        stamp = window["anchor"]
        anchor = date.fromisoformat(stamp)
        role = "heldout" if anchor.year in HOLDOUT else "development"
        learn, tune = parent.train._split(
            training, "flat", window, policy, training.race_date.max()
        )
        current = (
            prior._fit_components(learn, tune, base, anchor, pins)
            if role == "heldout"
            else stock[stamp]
        )
        candidate = prior._fit_components(learn, tune, spec, anchor, pins)
        variants = {CURRENT: current, CANDIDATE: candidate}
        rows = fitting._rows_for_fold(held[role], window)
        predicted = prior._predict(rows, variants)
        pd.testing.assert_frame_equal(
            predicted,
            prior._predict(rows.assign(**parent.ODDS_PROBES), variants),
            check_exact=True,
        )
        columns = [f"{CURRENT}_{name}" for name in HEADS]
        if role == "development":
            older = [f"current_{name}" for name in HEADS]
            baseline = flat._join(rows[KEYS], tape, older)
            np.testing.assert_array_equal(
                predicted[columns].to_numpy(), baseline[older].to_numpy()
            )
        fit_files = {
            arm: parent._weights_files(
                store,
                stamp,
                arm,
                {
                    name: ([model], settings)
                    for name, (model, settings) in components.items()
                },
            )
            for arm, components in variants.items()
            if arm == CANDIDATE or role == "heldout"
        }
        forecasts[role].append(predicted)
        receipts[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "target_races": rows.race_id.nunique(),
            "models": fit_files,
        }
        print(stamp, role, rows.race_id.nunique(), "refit and checked", flush=True)
    reports, tapes = {}, {}
    for name, folds in forecasts.items():
        frame = flat._order(pd.concat(folds, ignore_index=True))
        pd.testing.assert_frame_equal(
            frame[[*KEYS, *LABELS]],
            targets[name][[*KEYS, *LABELS]],
            check_dtype=False,
            check_exact=True,
        )
        reports[name] = {
            label: fitting.measure(rows, reference=CURRENT, arms=(CURRENT, CANDIDATE))
            for label, rows in [
                ("pooled", frame),
                *frame.groupby(frame.race_date.str[:4]),
            ]
        }
        tapes[f"{name}.parquet"] = c.file_sha(
            store.write_parquet(f"{name}.parquet", frame)
        )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "foundation_scores": reports,
                "same_day_odds_mutation_bitwise": True,
                "actual_new_fits": sum(
                    2 * len(pop["models"]) for pop in receipts.values()
                ),
                "correction_scored": False,
                "fit_receipts": receipts,
                "prediction_sha": tapes,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.action == "register":
        print(_inputs(ArtifactStore(args.output.resolve()))[0]["registration_sha"])
    else:
        print(fit(args.output), flush=True)
