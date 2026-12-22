"""Replay the fixed dirt margin finalists on the earlier 2023 cohort."""

from datetime import date
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_finish_margin_study as study

SOURCE = study.OUT.with_name("stable-flat-base-2023-20261203-v1")
OUT = study.OUT.with_name("stable-dirt-finish-margin-2023-20261203-v1")


@threadpool_limits.wrap(limits=1)
def run():
    c, flat, train, scores = study.c, study.flat, study.train, study.scores
    c.require(not (OUT / "report.json").exists(), "DIRT_MARGIN_2023_ALREADY_REPORTED")
    store = ArtifactStore(OUT)
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    report = flat.production._doc(study.OUT / "report.json", "report_sha", pins)
    plan = flat.production._doc(
        study.OUT / "registration.json", "registration_sha", pins
    )
    old = flat.production._doc(SOURCE / "report.json", "report_sha", pins)
    old_plan = flat.production._doc(
        SOURCE / "registration.json", "registration_sha", pins
    )
    study_path = str(Path(study.__file__).resolve())
    c.require(
        plan["registration_sha"] == report["registration_sha"]
        and c.file_sha(study_path) == plan["source_files"][study_path]
        and old["registration_sha"] == old_plan["registration_sha"]
        and bool(report["qualified"]),
        "DIRT_MARGIN_2023_PARENT",
    )
    pins[study_path] = plan["source_files"][study_path]
    finalists = {k: plan["mixes"][k] for k in report["qualified"]}
    arms = {
        k: plan["arms"][k]
        for k in {a for w in finalists.values() for a in w} - {"control"}
    }
    c.require(
        c.canonical(arms) == c.canonical({k: study.ARMS[k] for k in arms}),
        "DIRT_MARGIN_2023_ARMS",
    )
    rows, morning, num, cats, controls, _, _, _ = study.prior._source(pins)
    rows = study._join_teacher(rows, pins)
    config = train.policy()
    bounds = [train.period(date(2023, m, 1), config) for m in (1, 7)]
    c.require(bounds == old_plan["anchor_rules"], "DIRT_MARGIN_2023_ANCHORS")
    prior_models = {}
    for rule, fit in zip(bounds, old["models"], strict=True):
        files = {
            Path(k).name: flat._checked_file(SOURCE / k, v, pins)
            for k, v in fit["small_leaves"]["files"].items()
        }
        prior_models[rule["anchor"]] = (
            lgb.Booster(model_file=str(files["model.txt"])),
            c.read(files["model-inputs.json"]),
        )
    frozen_control = flat._checked_file(
        SOURCE / "small_leaves.parquet",
        old["predictions_sha"]["small_leaves.parquet"],
        pins,
    )
    frozen = pd.read_parquet(frozen_control)
    registration = c.seal(
        {
            "sources": pins,
            "anchors": bounds,
            "recipes": finalists,
            "same_day_jra_odds": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def lookup(_pins, anchor):
        return prior_models[anchor]

    predictions, fits = [], {}
    with (
        patch.object(study, "ARMS", dict(sorted(arms.items()))),
        patch.object(study.prior.reference, "_lookup", lookup),
    ):
        for rule in bounds:
            values, fit = study._half(
                rows, morning, num, cats, rule, config, store, pins
            )
            predictions.append(values)
            fits[rule["anchor"]] = fit
    merged = scores._combine(predictions)
    predicted = merged["control"][0]
    earlier_control = flat._join(predicted[flat.KEYS], frozen, flat.HEADS)
    pd.testing.assert_frame_equal(predicted[flat.HEADS], earlier_control[flat.HEADS])
    mixed = study.prior._mix(merged, finalists)
    results = scores._summaries(scores._panels(controls, ("2023",)), mixed)
    hashes = {}
    for name, (forecast, _) in mixed.items():
        output = store.write_parquet(f"{name}.parquet", forecast)
        hashes[output.name] = c.file_sha(output)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "parent_report_sha": report["report_sha"],
                "scores": results,
                "fits": fits,
                "predictions_sha": hashes,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
