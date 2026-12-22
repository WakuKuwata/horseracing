"""Cross the fixed dirt SRB block with a four-year age weight in both fitted branches."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_srb_pace as pace
from . import stable_goal_dirt_weighted_long_history as weighted
from . import stable_goal_flat_candidate_replay as replay


c, flat, parent, fitting = pace.c, pace.flat, pace.parent, pace.fitting
KEYS, HEADS, LABELS = pace.KEYS, pace.HEADS, pace.LABELS
OUT = pace.OUT.with_name("stable-goal-dirt-srb-recency-20261205-v1")
CURRENT, PACE = pace.ARMS
RECENT, RECENT_PACE = "recent4", "recent4_srb"
ARMS = (CURRENT, PACE, RECENT, RECENT_PACE)
EDGES = (
    (RECENT, CURRENT),
    (RECENT_PACE, PACE),
    (PACE, CURRENT),
    (RECENT_PACE, RECENT),
)
HALF_LIFE_DAYS = 1461
ROLE_FILES = {
    "train": ("training_full", "train.parquet"),
    "archive": ("dirt_archive_full", "archive.parquet"),
    "morning": ("dirt_original_morning", "morning.parquet"),
}
TAPES = {"archive": "archive.parquet", "morning": "saved-morning.parquet"}


def _sources(pins):
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    inputs = read(pace.OUT / "inputs.json", "inputs_sha", pins)
    earlier = read(pace.OUT / "registration.json", "registration_sha", pins)
    raw = read(pace.OUT / "raw-report.json", "report_sha", pins)
    corrected = read(pace.OUT / "report.json", "report_sha", pins)
    active, activation = flat.production._active(pins)
    c.require(
        inputs["source_inputs_sha"] == source["inputs_sha"]
        and inputs["inputs_sha"] == earlier["inputs_sha"]
        and earlier["registration_sha"] == raw["registration_sha"]
        and raw["report_sha"] == corrected["raw_report_sha"]
        and earlier["native_release_sha"] == active["release_sha"]
        and earlier["native_activation_receipt_sha"] == activation["receipt_sha"]
        and corrected["native"]["release_sha"] == active["release_sha"]
        and raw["same_day_odds_mutation_bitwise"]
        and corrected["native"]["same_day_odds_mutation_bitwise"],
        "GOAL_SRB_RECENCY_SOURCE_BINDINGS",
    )
    flat._checked_file(
        pace.OUT / "native-predictions.parquet",
        corrected["native_predictions_sha"],
        pins,
    )
    roles = pace.previous._roles(source, pins)
    views = {
        k: flat._order(
            flat._join(
                roles[role],
                table(pace.OUT / "inputs" / file, inputs["files"][file], pins),
                pace.FEATURES,
            )
        )
        for k, (role, file) in ROLE_FILES.items()
    }
    uniform = {
        name: table(pace.OUT / file, raw["files"][file], pins)
        for name, file in TAPES.items()
    }
    for name, races in (("archive", 4880), ("morning", 60)):
        c.require(
            views[name].race_id.nunique() == races,
            "GOAL_SRB_RECENCY_COHORT_SIZE",
        )
        pd.testing.assert_frame_equal(
            views[name][[*KEYS, *LABELS]],
            uniform[name][[*KEYS, *LABELS]],
            check_dtype=False,
        )
    return views, uniform, earlier, raw, corrected, active


def _weights(rows):
    days = rows.race_date.to_numpy(dtype="datetime64[D]")
    origin = days.max()
    ages = (origin - days).astype("timedelta64[D]").astype(np.int64)
    values = np.exp2(-ages / HALF_LIFE_DAYS)
    c.require(
        (ages >= 0).all()
        and ((values == 1) == (ages == 0)).all()
        and np.all((values > 0) & (values <= 1))
        and not np.any(
            (days[1:] != days[:-1])
            & (rows.race_id.to_numpy()[1:] == rows.race_id.to_numpy()[:-1])
        ),
        "GOAL_SRB_RECENCY_WEIGHTS",
    )
    return values, {
        "reference_learning_day": str(origin),
        "weight_min": float(values.min()),
        "weight_max": float(values.max()),
        "weight_mean_unscaled": float(values.mean()),
        "training_rows": len(rows),
        "training_fields": int(rows.race_id.nunique()),
        "row_weights_sha256": hashlib.sha256(
            values.astype("<f8").tobytes()
        ).hexdigest(),
    }


def _frozen_setup():
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (pace, weighted, replay, parent.train, parent.margin)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    design = _sources(pins)
    _, _, earlier, raw, corrected, active = design
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    rules = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    c.require(
        earlier["folds"] == rules
        and earlier["fixed_features"] == list(pace.FEATURES)
        and config["history_from"]["flat"] == "2016-01-01",
        "GOAL_SRB_RECENCY_SAME_RECIPE",
    )
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    release = flat.production._doc(
        teacher.with_name("manifest.json"), "release_sha", pins
    )
    flat._checked_file(teacher, release["files"][teacher.name], pins)
    definition = c.seal(
        {
            "hypothesis": "Earlier dirt observations may dilute modern SRB pace relationships. Keep the pace block and apply a fixed 4-year half-life to the untouched objective in both trees or fit the same temporal weighting without the block.",
            "previous_4y_test": "The historical v5 specialist used renormalized annual-level weights, different stage factors and 50 trees. The earlier long-window current-model experiment weighted only 2007–2015 at 0.35 and had no SRB.",
            "uniform_control": "Unchanged signed v16-era current margin50 2016+ tape; no new fit.",
            "uniform_srb": "Previously signed 14 fitted trees with this exact SRB block and the same current objectives; no new fit.",
            "recency_arms": {
                RECENT: "Original input contract with fixed date decay in both branch objectives.",
                RECENT_PACE: "Same fixed decay with the signed SRB block.",
            },
            "primary_paired_comparisons": [list(edge) for edge in EDGES],
            "half_life_days": HALF_LIFE_DAYS,
            "weight_definition": "exp2(-age_days/1461) relative to each chronological fold's last learning date. Weight=1 on that date, unnormalized. Apply same race weight to gradient and Hessian in both branches. Calibration sample and tree settings unchanged.",
            "calibration_weight_changed": False,
            "tree_recipe": contract["recipe"],
            "held_srb_features": list(pace.FEATURES),
            "whole_field_pairing": {"archive": 4880, "original_morning": 60},
            "archive_dates": "2023-12-09 to 2026-11-15, previously scored. Report each year and pooled before correction.",
            "original_morning_role": "Six original 09 dates retained for identical source and exact corrected replay; reused in development.",
            "independent_final_race_ids": [],
            "native_release_sha": active["release_sha"],
            "uniform_fit_registration_sha": earlier["registration_sha"],
            "uniform_raw_report_sha": raw["report_sha"],
            "uniform_corrected_report_sha": corrected["report_sha"],
            "same_day_odds_predictors": False,
            "folds": rules,
            "sources": pins,
        },
        "registration_sha",
    )
    return definition, design, config, contract, pins


def register(output):
    definition, *_ = _frozen_setup()
    return ArtifactStore(output.resolve()).write_json("registration.json", definition)


def _component_models(rows, tune, contract, rule, weights, pins, *, with_pace):
    anchor = date.fromisoformat(rule["anchor"])
    if with_pace:
        contract = {**contract, "numeric": [*contract["numeric"], *pace.FEATURES]}
    teacher = parent.margin._join_teacher(rows, pins)
    objectives = {
        parent.adopted.CONTROL: flat.refinement._weighted_objective(
            rows, "reference_residual", None, anchor.year
        ),
        parent.adopted.MARGIN: parent.margin._objective(
            teacher, parent.margin.ARMS[parent.adopted.MARGIN]
        ),
    }
    return {
        name: parent.train._fit_flat(
            rows,
            tune,
            contract,
            anchor,
            objective=weighted._weighted(objective, weights),
        )
        for name, objective in objectives.items()
    }


def _predict(rows, uniform, fitted):
    columns = [f"{arm}_{head}" for arm in (CURRENT, PACE) for head in HEADS]
    base = flat._join(rows[[*KEYS, *LABELS]], uniform, columns)
    for arm, models in fitted.items():
        result = parent.adopted._predict_blend(rows, models, 2)
        pd.testing.assert_frame_equal(rows[KEYS], result[KEYS], check_dtype=False)
        base = base.assign(
            **{f"{arm}_{head}": result[head].to_numpy() for head in HEADS}
        )
    return base


def _compare(rows):
    comparisons = {
        reference: fitting.measure(rows, reference=reference, arms=ARMS)
        for reference in (CURRENT, PACE, RECENT)
    }
    scored = {
        f"{candidate}__vs__{reference}": comparisons[reference]["arms"][candidate]
        for candidate, reference in EDGES
    }
    return {
        "races": len(set(rows.race_id)),
        "racing_days": len(set(rows.race_date)),
        "runners": len(rows),
        "comparisons": scored,
        "factorial_interaction": {
            name: value - scored[f"{PACE}__vs__{CURRENT}"]["delta"][name]
            for name, value in scored[f"{RECENT_PACE}__vs__{RECENT}"]["delta"].items()
        },
    }


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    registered = c.sealed(c.read(store.root / "registration.json"), "registration_sha")
    setup, design, config, contract, pins = _frozen_setup()
    c.require(setup == registered, "GOAL_SRB_RECENCY_REGISTERED_INPUT_DRIFT")
    views, uniform, *_ = design
    training, archived, morning = (
        views[name] for name in ("train", "archive", "morning")
    )
    predictions, receipts = [], {}
    for rule in registered["folds"]:
        stamp = rule["anchor"]
        learn, tune = parent.train._split(
            training, "flat", rule, config, training.race_date.max()
        )
        weights, evidence = _weights(learn)
        models = {
            arm: _component_models(
                learn, tune, contract, rule, weights, pins, with_pace=arm == RECENT_PACE
            )
            for arm in (RECENT, RECENT_PACE)
        }
        files = {
            arm: parent._weights_files(
                store,
                stamp,
                arm,
                {name: ([model], spec) for name, (model, spec) in fits.items()},
            )
            for arm, fits in models.items()
        }
        receipts[stamp] = c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "anchor": stamp,
                "learning": evidence,
                "calibration_from": tune.race_date.min(),
                "calibration_through": tune.race_date.max(),
                "model_files": files,
            },
            "fold_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        results = fitting._rows_for_fold(archived, rule)
        predictions.append(_predict(results, uniform["archive"], models))
        if rule == registered["folds"][-1]:
            saved = _predict(morning, uniform["morning"], models)
            pd.testing.assert_frame_equal(
                saved,
                _predict(
                    morning.assign(**parent.ODDS_PROBES), uniform["morning"], models
                ),
                check_exact=True,
            )
        print(stamp, "four true dirt recency trees finished", flush=True)
    result = flat._order(pd.concat(predictions, ignore_index=True))
    pd.testing.assert_frame_equal(result[KEYS], archived[KEYS], check_dtype=False)
    tape = {"archive.parquet": result, "saved-morning.parquet": saved}
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "actual_new_tree_fits": 4 * len(receipts),
                "fold_receipts": receipts,
                "pooled_and_annual": {
                    "archive": _compare(result),
                    **{
                        year: _compare(data)
                        for year, data in result.groupby(result.race_date.str[:4])
                    },
                    "morning": _compare(saved),
                },
                "same_day_odds_mutation_bitwise": True,
                "files": {
                    name: c.file_sha(store.write_parquet(name, data))
                    for name, data in tape.items()
                },
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    read, table = flat.production._doc, flat.production._table
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    registration = read(store.root / "registration.json", "registration_sha", pins)
    raw = read(store.root / "raw-report.json", "report_sha", pins)
    uniform = read(pace.OUT / "report.json", "report_sha", pins)
    c.require(
        registration["registration_sha"] == raw["registration_sha"]
        and registration["uniform_corrected_report_sha"] == uniform["report_sha"],
        "GOAL_SRB_RECENCY_NATIVE_PROOF",
    )
    path = store.root / "saved-morning.parquet"
    dirt = table(path, raw["files"][path.name], pins)
    _, original, _ = replay.replay._witnesses(pins)
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    file = "turf_original_morning.parquet"
    turf = table(fitting.OUT / file, source["files"][file], pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], original["raw"], HEADS)
    for arm in ARMS:
        turf = turf.assign(**{f"{arm}_{head}": turf[head].to_numpy() for head in HEADS})
    both = flat._order(
        pd.concat(
            [turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)],
            ignore_index=True,
        )
    )
    predictions, evidence = replay.run(both, ARMS, (CURRENT, PACE, RECENT), pins)
    witness = table(
        pace.OUT / "native-predictions.parquet",
        uniform["native_predictions_sha"],
        pins,
    )
    stage_scores = {}
    for stage in ("raw", "corrected"):
        columns = [f"{stage}_{arm}_{head}" for arm in (CURRENT, PACE) for head in HEADS]
        pd.testing.assert_frame_equal(
            predictions[[*KEYS, *columns]], witness[[*KEYS, *columns]], check_exact=True
        )
        active = predictions.loc[predictions.track_code.eq(2)]
        chosen = [
            *KEYS,
            *LABELS,
            *(f"{stage}_{arm}_{head}" for arm in ARMS for head in HEADS),
        ]
        table_for_scores = active[chosen].rename(
            columns=lambda name: name.removeprefix(f"{stage}_")
        )
        stage_scores[stage] = _compare(table_for_scores)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "raw_report_sha": raw["report_sha"],
                "old_uniform_controls_exact_through_v16": True,
                "genuine_morning_same_cohort": stage_scores,
                "native": evidence,
                "prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(
        {"register": register, "fit": fit, "native": native}[args.command](args.output),
        flush=True,
    )
