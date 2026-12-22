"""Add a fixed fractional weight for older data in the actual dirt mixture."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_flat_candidate_replay as replay
from . import stable_goal_flat_long_window_train as history

c, flat, parent, fitting = history.c, history.flat, history.parent, history.training
KEYS, HEADS, LABELS = history.KEYS, history.HEADS, history.LABELS
OUT = history.OUT.with_name("stable-goal-dirt-weighted-long-history-20261205-v1")
ARMS = ("current", "long_uniform", "long_weighted")
MODERN = "2016-01-01"
EARLY = "2007-01-01"
OLDER_WEIGHT = 0.35


def _weighted(objective, weights):
    labels, base = objective

    def fit(scores, dataset):
        grad, hess = base(scores, dataset)
        return grad * weights, hess * weights

    return labels, fit


def _table(root, files, name, pins):
    return flat.production._table(root / name, files[name], pins)


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, history.__file__, parent.margin.__file__)
    }
    verify = flat.production._doc
    receipt = verify(history.origin.OUT / "registration.json", "registration_sha", pins)
    rows, targets, old, modern = history._model_inputs(
        ArtifactStore(history.origin.OUT), receipt, pins
    )
    prior = verify(history.OUT / "raw-report.json", "report_sha", pins)
    calibration = verify(
        history.OUT / "fit-registration.json", "registration_sha", pins
    )
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    widened = {**config, "history_from": {**config["history_from"], "flat": EARLY}}
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    release = verify(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, release["files"][teacher.name], pins)
    c.require(
        config["history_from"]["flat"] == MODERN
        and prior["registration_sha"] == calibration["registration_sha"]
        and calibration["training_projection"] == old["input_sha"]
        and calibration["evaluation_projection"] == modern["inputs_sha"],
        "GOAL_WEIGHTED_HISTORY_SOURCE",
    )
    reference = c.seal(
        {
            "hypothesis": "Older JRDB data can teach transferable dirt form while reducing its influence limits the effect of archived coverage and era changes on the current field probabilities.",
            "older_field_weight": OLDER_WEIGHT,
            "modern_field_weight": 1,
            "older_range": [EARLY, "2015-12-31"],
            "constant_architecture": "Exactly the original small-leaves and decisive-margin branches, fixed 50:50 and same validation year. Apply per-race weight to both derivatives after each component's objective.",
            "registered_comparators": "Same 2016-only and unweighted 2007 trees whose results were signed in the previous study.",
            "archive_only_retrospective": True,
            "same_day_jra_odds_in_predictors": False,
            "folds": calibration["folds"],
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reference)
    cohorts = {}
    names = ("dirt_archive_full", "dirt_original_morning")
    labels = {
        f"{known}_{head}": f"{destination}_{head}"
        for known, destination in (
            (history.CURRENT, ARMS[0]),
            (history.ARMS[1], ARMS[1]),
        )
        for head in HEADS
    }
    for name in names:
        target = _table(history.OUT, prior["files"], f"{name}.parquet", pins)
        cohorts[name] = flat._order(
            flat._join(targets[name], target.rename(columns=labels), labels.values())
        )
    records, archive = {}, []
    for fold in calibration["folds"]:
        stamp = fold["anchor"]
        day = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            rows, "flat", fold, widened, rows.race_date.max()
        )
        weights = np.where(learn.race_date.lt(MODERN), OLDER_WEIGHT, 1.0)
        c.require(
            (weights < 1).any()
            and np.equal(weights == 1, learn.race_date.ge(MODERN).to_numpy()).all()
            and tune.race_date.ge(MODERN).all(),
            "GOAL_WEIGHTED_HISTORY_RACE_WEIGHT",
        )
        margin = parent.margin._join_teacher(learn, pins)
        losses = {
            parent.adopted.CONTROL: flat.refinement._weighted_objective(
                learn, "reference_residual", None, day.year
            ),
            parent.adopted.MARGIN: parent.margin._objective(
                margin, parent.margin.ARMS[parent.adopted.MARGIN]
            ),
        }
        models = {
            name: parent.train._fit_flat(
                learn, tune, contract, day, objective=_weighted(loss, weights)
            )
            for name, loss in losses.items()
        }

        def current_model(cards):
            forecasts = parent.adopted._predict_blend(cards, models, 2)
            pd.testing.assert_frame_equal(
                forecasts[KEYS], cards[KEYS], check_dtype=False
            )
            return cards[
                [
                    *KEYS,
                    *LABELS,
                    *[f"{arm}_{head}" for arm in ARMS[:2] for head in HEADS],
                ]
            ].assign(
                **{f"{ARMS[2]}_{head}": forecasts[head].to_numpy() for head in HEADS}
            )

        archive.append(current_model(fitting._rows_for_fold(cohorts[names[0]], fold)))
        if fold == calibration["folds"][-1]:
            original = current_model(cohorts[names[1]])
            pd.testing.assert_frame_equal(
                original,
                current_model(cohorts[names[1]].assign(**parent.ODDS_PROBES)),
                check_exact=True,
            )
        records[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "older_weighted_races": int(learn.loc[weights < 1, "race_id"].nunique()),
            "models": parent._weights_files(
                store,
                stamp,
                ARMS[2],
                {k: ([model], spec) for k, (model, spec) in models.items()},
            ),
        }
        print(stamp, "weighted 2007–2015 dirt mixture fitted", flush=True)
    historic = flat._order(pd.concat(archive, ignore_index=True))
    pd.testing.assert_frame_equal(
        historic[KEYS], cohorts[names[0]][KEYS], check_dtype=False
    )
    outs = {"archive.parquet": historic, "original-morning.parquet": original}
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": reference["registration_sha"],
                "fits": records,
                "actual_fits": 2 * len(records),
                "scores": {
                    name: {
                        item: fitting.measure(frame, reference=item, arms=ARMS)
                        for item in ARMS[:2]
                    }
                    for name, frame in outs.items()
                },
                "files": {
                    name: c.file_sha(store.write_parquet(name, frame))
                    for name, frame in outs.items()
                },
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    dirt = _table(store.root, raw["files"], "original-morning.parquet", pins)
    _, base, _ = replay.replay._witnesses(pins)
    held = flat.production._doc(fitting.OUT / "inputs.json", "inputs_sha", pins)
    turf = _table(fitting.OUT, held["files"], "turf_original_morning.parquet", pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], base["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    common = flat._order(
        pd.concat(
            [turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)],
            ignore_index=True,
        )
    )
    predictions, metrics = replay.run(common, ARMS, ARMS[:2], pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": metrics,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"fit": fit, "native": native}[args.command](args.output), flush=True)
