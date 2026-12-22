"""Test whether adding source-compatible pre-2016 JRDB data helps the v19 roots."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_peer_noids_short_core_2023 as control
from . import stable_goal_flat_long_window_inputs as archive

c, flat, peer, parent, fitting = control.c, control.flat, control.peer, control.parent, control.fitting
KEYS, HEADS, LABELS = control.KEYS, control.HEADS, control.LABELS
BASE, CANDIDATE = control.CONTROL, "peer_noids_add_2007_half_weight"
OUT = control.OUT.with_name("stable-goal-annual-dirt-peer-old-history-20261205-v1")
OLDER_FROM, ERA_CUT, OLDER_WEIGHT = "2007-01-01", "2016-01-01", 0.5


def _older_half_weight(objective, old_rows):
    ranks, callback = objective
    weights = np.where(old_rows, OLDER_WEIGHT, 1.0)
    floor = flat.refinement.rank.race.PROFILE["hessian_floor"]

    def fit(scores, dataset):
        gradient, curvature = callback(scores, dataset)
        return gradient * weights, np.maximum(curvature * weights, floor)

    return ranks, fit


def _inputs(store):
    # Reuse the existing signed source checks in temporary storage, leaving
    # the already completed short-window study and its registration immutable.
    with TemporaryDirectory(prefix="dirt-old-history-source-") as directory:
        review, modern, held, signed, graph_plan, weights, config, spec, known, raw, corrected, pins = (
            control._inputs(ArtifactStore(Path(directory)))
        )
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    pins[str(Path(archive.__file__).resolve())] = c.file_sha(archive.__file__)
    read, table = flat.production._doc, flat.production._table
    plan = read(archive.OUT / "registration.json", "registration_sha", pins)
    source = read(archive.OUT / "older-inputs.json", "input_sha", pins)
    earlier = table(
        archive.OUT / "older-training.parquet", source["paths"]["older-training.parquet"], pins
    )
    c.require(
        source["registration_sha"] == plan["registration_sha"]
        and source["minimum_result_lag_days"] == 7
        and not source["verified_2016_parity"]["columns_with_changes"]
        and source["same_day_market_predictor"] is False
        and list(earlier) == list(modern)
        and earlier.race_date.min()[:4] == OLDER_FROM[:4]
        and earlier.race_date.max() < ERA_CUT <= modern.race_date.min(),
        "DIRT_OLDER_JRDB_INPUT_COMPATIBILITY",
    )
    counts = earlier.groupby(earlier.race_date.str[:4]).agg(
        runners=("race_id", "size"), races=("race_id", "nunique")
    )
    c.require(set(counts.index) == {str(year) for year in range(2007, 2016)}, "DIRT_OLDER_YEARS_INCOMPLETE")
    prereg = c.seal(
        {
            "hypothesis": "The v19 tree excludes unstable rider and trainer identity categories. Compatible earlier JRDB evidence can improve the older-form and race-condition estimates if individual older races have less weight.",
            "fixed_candidate": CANDIDATE,
            "reference": BASE,
            "older_weight": OLDER_WEIGHT,
            "older_lower_bound": OLDER_FROM,
            "first_full_weight_date": ERA_CUT,
            "scenario_selection_note": "The 2007 projection and flat margin50 recipe were tested in past experiments. This exact weighting on v19 was fixed before any of its scores. The common 2023 vintage is an availability choice. The contemporary comparison baseline is independently signed.",
            "calendar_holdout": ["2023-01-01", "2024-01-01"],
            "heldout_days": sorted(set(held.race_date)),
            "heldout_races": sorted(set(held.race_id)),
            "older_form_year_counts": counts.to_dict(orient="index"),
            "same_recent_training_and_calibration": True,
            "same_day_jra_market_predictors": False,
            "saved_morning_used": False,
            "chronological_folds": review["windows"],
            "prior_reconstruction_evidence": source["input_sha"],
            "control_reference": control.REFERENCE_SHA,
            "pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", prereg)
    return prereg, earlier, modern, held, signed, graph_plan, weights, config, spec, known, raw, corrected, pins


def _candidate(learn, tune, specification, anchor, pins):
    older = learn.race_date.lt(ERA_CUT).to_numpy()
    ranker = flat.refinement
    raw = ranker._weighted_objective(learn, "reference_residual", None, anchor.year)
    teacher = parent.margin._join_teacher(learn, pins)
    pd.testing.assert_frame_equal(learn[KEYS], teacher[KEYS], check_exact=True, check_dtype=False)
    adjusted = parent.margin._objective(teacher, parent.margin.ARMS[parent.adopted.MARGIN])
    return {
        role: parent.train._fit_flat(
            learn, tune, specification, anchor, objective=_older_half_weight(objective, older)
        )
        for role, objective in zip(parent.adopted.COMPONENTS, (raw, adjusted), strict=True)
    }


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan, earlier, modern, held, signed, graph_plan, weights, config, spec,
        known, reference_raw, reference_corrected, pins,
    ) = _inputs(store)
    if register_only:
        return plan["registration_sha"]

    rows = peer._project_verified(flat._order(pd.concat([earlier, modern], ignore_index=True)))
    held = peer._project_verified(held)
    forecast, receipts = [], {}
    comparator = [*KEYS, *LABELS, *[f"{BASE}_{head}" for head in HEADS]]
    full_config = {**config, "history_from": {**config["history_from"], "flat": OLDER_FROM}}
    for window in plan["chronological_folds"]:
        stamp = window["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(rows, "flat", window, full_config, rows.race_date.max())
        reference_fit, sources = known[stamp]
        c.require(
            learn.race_date.max() == reference_fit["training_last"]
            and tune.race_date.max() == reference_fit["calibration_last"],
            "DIRT_OLDER_SHARED_RECENT_WINDOWS",
        )
        incumbent = {
            name: (control.lgb.Booster(model_file=str(path)), details)
            for name, (path, details) in sources.items()
        }
        candidate = _candidate(learn, tune, spec, anchor, pins)
        cohort = fitting._rows_for_fold(held, window)
        models = {BASE: incumbent, CANDIDATE: candidate}
        result = peer._predict(cohort, models)
        pd.testing.assert_frame_equal(
            result[comparator], fitting._rows_for_fold(reference_raw, window)[comparator],
            check_exact=True, check_dtype=False,
        )
        pd.testing.assert_frame_equal(
            result, peer._predict(cohort.assign(**parent.ODDS_PROBES), models), check_exact=True
        )
        receipts[stamp] = {
            "training_span": [learn.race_date.min(), learn.race_date.max()],
            "calibration_span": [tune.race_date.min(), tune.race_date.max()],
            "older_learn_runners": int(learn.race_date.lt(ERA_CUT).sum()),
            "total_learn_runners": len(learn),
            "scored_races": cohort.race_id.nunique(),
            "candidate_model_files": parent._weights_files(
                store, stamp, CANDIDATE,
                {name: ([model], details) for name, (model, details) in candidate.items()},
            ),
        }
        forecast.append(result)
        print(stamp, "two original-history trees refit", flush=True)
    raw = flat._order(pd.concat(forecast, ignore_index=True))
    with patch.object(control.reference, "ARMS", (BASE, CANDIDATE)):
        corrected, parity = control.reference._correct(raw, signed, graph_plan, weights, pins)
    pd.testing.assert_frame_equal(
        corrected[comparator], reference_corrected[comparator], check_exact=True, check_dtype=False,
    )
    file_sha = {
        name: c.file_sha(store.write_parquet(name, tape))
        for name, tape in (("raw.parquet", raw), ("corrected.parquet", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "true_tree_refits": 4,
                "halfyears": receipts,
                "raw": fitting.measure(raw, reference=BASE, arms=(BASE, CANDIDATE)),
                "corrected": fitting.measure(corrected, reference=BASE, arms=(BASE, CANDIDATE)),
                "stock_correction_parity": parity,
                "files": file_sha,
                "same_day_jra_market_odds_invariance": True,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.stage == "register"), flush=True)
