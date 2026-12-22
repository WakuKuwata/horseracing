"""Compare stronger categorical shrinkage and connection-ID removal in dirt refits."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_transition_fit as source

c, flat, prior, fitting, parent = source.c, source.flat, source.prior, source.fitting, source.parent
KEYS, HEADS, LABELS = source.KEYS, source.HEADS, source.LABELS
OUT = source.OUT.with_name("stable-goal-annual-dirt-connections-fit-20261205-v1")
CONTROL, REGULARIZED, NO_IDS = "current_margin50", "categorical_shrinkage", "without_connection_ids"
ARMS = (CONTROL, REGULARIZED, NO_IDS)
FINDINGS = (2024, 2025)
HOLDOUT = (2021,)
CONNECTIONS = ("jockey_id", "trainer_id")
SHRINKAGE = {"cat_l2": 30.0, "cat_smooth": 30.0}


def _group_frequency(history, targets, columns):
    before = pd.to_datetime(targets.race_date) - pd.Timedelta(days=7)
    field = targets[list(columns)].copy()
    field = field.assign(limit=before).reset_index(drop=True)
    known = history.dropna(subset=list(columns))
    values = pd.Series(0, index=field.index, dtype=int)
    reference = known.groupby(list(columns), observed=True, sort=False).race_date.agg(list)
    for key, indexes in field.groupby(list(columns), observed=True, sort=False).groups.items():
        prior_days = reference.get(key)
        if prior_days is not None:
            days = np.sort(np.asarray(prior_days, dtype="datetime64[D]"))
            values.loc[indexes] = np.searchsorted(
                days, field.loc[indexes, "limit"].to_numpy(dtype="datetime64[D]"), side="right"
            )
    return values


def _registration(store):
    read, table = flat.production._doc, flat.production._table
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    design = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    training_file, development_file = "training_full.parquet", "dirt_archive_full.parquet"
    training = table(fitting.OUT / training_file, design["files"][training_file], pins)
    training = flat._order(training.loc[training.race_date.lt("2026-01-01")])
    recent = table(fitting.OUT / development_file, design["files"][development_file], pins)
    recent = flat._order(recent.loc[recent.race_date.str[:4].isin(map(str, FINDINGS))])
    with patch.object(prior, "HOLDOUT_YEARS", HOLDOUT):
        held, census = prior._holdout_rosters(training, pins)
    tape_manifest = read(prior.pace.OUT / "raw-report.json", "report_sha", pins)
    tape = table(
        prior.pace.OUT / "archive.parquet", tape_manifest["files"]["archive.parquet"], pins
    )
    stored_models = parent.earlier._models(pins)
    config = parent.train.policy()
    spec = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    c.require(
        set(CONNECTIONS) <= set(spec["categorical"])
        and all(
            set(model.feature_name()) == set(spec["numeric"] + spec["categorical"])
            for stamp, models in stored_models.items()
            if date.fromisoformat(stamp).year in FINDINGS
            for model, _ in models.values()
        ),
        "DIRT_CONNECTION_SIGNED_FEATURES",
    )
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    receipt = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, receipt["files"][teacher.name], pins)
    teams = recent.assign(
        prior_team_starts=_group_frequency(
            training.loc[training.track_code.eq(2)], recent, CONNECTIONS
        ),
    )
    roles = (("win", "win_probability"), ("top2", "top2_probability"), ("place", "top3_probability"))
    reports = {}
    team_bin = pd.cut(teams.prior_team_starts, [-1, 0, 4, 19, np.inf])
    for (year, band), positions in teams.groupby(
        [teams.race_date.str[:4], team_bin], observed=True
    ).groups.items():
        roster = teams.loc[positions].reset_index(drop=True)
        forecasts = flat._join(roster[KEYS], tape, [f"current_{head}" for head in HEADS])
        grouped = {}
        for label, probability in roles:
            take = roster.place_training_eligible if label == "place" else np.ones(len(roster), bool)
            depth2 = roster.field_size.le(7).to_numpy()
            values = forecasts[f"current_{probability}"].to_numpy()
            if label == "place":
                values = np.where(depth2, forecasts[f"current_{HEADS[1]}"], values)
            grouped[label] = float(np.mean(values[take] - roster[label].to_numpy()[take]))
        reports[f"{year}:{band}"] = {
            "runners": len(roster), "races": roster.race_id.nunique(), "prediction_minus_observed": grouped,
        }
    plan = c.seal(
        {
            "hypotheses": {
                REGULARIZED: "The existing tree's high-cardinality categories may overfit rider/trainer combinations. Stronger shrinkage can retain beneficial signal while stabilizing sparse categories.",
                NO_IDS: "If stable horse/form predictors absorb the reliable connection effects, removing raw rider and trainer identifiers may generalize better to rare combinations.",
            },
            "fixed_changes": {
                REGULARIZED: SHRINKAGE,
                NO_IDS: {"dropped_categorical_features": list(CONNECTIONS)},
            },
            "development_years": list(FINDINGS),
            "holdout_interval": ["2021-01-01", "2022-01-01"],
            "holdout_usage": "Older training archives and independent studies used 2021. This recipe uses modern connection coverage, not 2021 evaluation, for its fixed proposal.",
            "development_diagnostic": reports,
            "source_pins": pins,
            "dirt_coverage": census,
            "target_dates": {
                name: sorted(set(frame.race_date))
                for name, frame in (("development", recent), ("holdout", held))
            },
            "target_races": {
                name: sorted(set(frame.race_id))
                for name, frame in (("development", recent), ("holdout", held))
            },
            "saved_morning_used": False,
            "same_day_jra_market_in_training_features": False,
            "qualification": "All three heldout raw losses must improve before correction work. Adoption remains subject to shared chronology and technical checks.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, training, recent, held, tape, stored_models, config, spec, pins


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, training, modern, held, tape, snapshots, config, spec, pins = _registration(store)
    if register_only:
        return plan["registration_sha"]
    smaller = {
        **spec, "categorical": [name for name in spec["categorical"] if name not in CONNECTIONS],
    }
    values, receipts = [], {}
    for year in (*HOLDOUT, *FINDINGS):
        for month in (1, 7):
            anchor = date(year, month, 1)
            stamp = anchor.isoformat()
            window = parent.train.period(anchor, config)
            learn, tune = parent.train._split(
                training, "flat", window, config, training.race_date.max()
            )
            control = (
                prior._fit_components(learn, tune, spec, anchor, pins)
                if year in HOLDOUT else snapshots[stamp]
            )
            ranker = flat.refinement.rank
            with patch.object(ranker, "PARAMS", {**ranker.PARAMS, **SHRINKAGE}):
                shrunk = prior._fit_components(learn, tune, spec, anchor, pins)
            without = prior._fit_components(learn, tune, smaller, anchor, pins)
            models = dict(zip(ARMS, (control, shrunk, without), strict=True))
            rows = fitting._rows_for_fold(held if year in HOLDOUT else modern, window)
            estimates = prior._predict(rows, models)
            pd.testing.assert_frame_equal(
                estimates, prior._predict(rows.assign(**parent.ODDS_PROBES), models), check_exact=True
            )
            if year in FINDINGS:
                original = [f"current_{name}" for name in HEADS]
                current = [f"{CONTROL}_{name}" for name in HEADS]
                np.testing.assert_array_equal(
                    estimates[current].to_numpy(), flat._join(rows[KEYS], tape, original)[original].to_numpy()
                )
            files = {
                arm: parent._weights_files(
                    store, stamp, arm,
                    {name: ([model], settings) for name, (model, settings) in arms.items()},
                )
                for arm, arms in models.items()
                if arm != CONTROL or year in HOLDOUT
            }
            receipts[stamp] = {
                "learned_through": learn.race_date.max(),
                "calibrated_through": tune.race_date.max(),
                "target_races": rows.race_id.nunique(),
                "files": files,
            }
            values.append(estimates)
            print(stamp, rows.race_id.nunique(), "categorical refits verified", flush=True)
    joined = flat._order(pd.concat(values, ignore_index=True))
    pd.testing.assert_frame_equal(
        joined[[*KEYS, *LABELS]],
        flat._order(pd.concat([held, modern], ignore_index=True))[[*KEYS, *LABELS]],
        check_exact=True, check_dtype=False,
    )
    studies = {
        year: fitting.measure(rows, reference=CONTROL, arms=ARMS)
        for year, rows in joined.groupby(joined.race_date.str[:4])
    }
    tape_sha = c.file_sha(store.write_parquet("forecasts.parquet", joined))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "foundation_scores": studies,
                "halfyear_refits": receipts,
                "tape_sha": tape_sha,
                "same_day_odds_mutation_bitwise": True,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    arguments = parser.parse_args()
    print(run(arguments.output, register_only=arguments.stage == "register"), flush=True)


if __name__ == "__main__":
    main()
