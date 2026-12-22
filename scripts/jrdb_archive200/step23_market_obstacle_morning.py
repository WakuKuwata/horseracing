"""Replay the fixed obstacle experiment on authenticated saved morning cards."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_33_hypotheses as harness
from . import step23_market_obstacle as experiment

c, study, prior, v8, source = harness.c, harness.study, harness.prior, harness.v8, harness.source
ANCHOR = date(2026, 7, 1)


@threadpool_limits.wrap(limits=1)
def run(output=experiment.OUT):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(f).resolve()): c.file_sha(f) for f in (
        __file__, experiment.__file__, harness.__file__, source.__file__,
    )}
    plan = prior._read(store.root / "registration.json", "registration_sha", pins)
    c.require(plan["candidate_only_features"] == experiment.ADDED, "STEP23_MORNING_CANDIDATE_DRIFT")
    contract = prior._read(study.OUT / "archive-inputs.json", "cache_sha", pins)
    training = experiment._interaction(prior._table(
        study.OUT / "archive-training.parquet", contract["files"]["archive-training.parquet"], pins,
    ))
    numeric = contract["numeric"] + list(experiment.ADDED)
    c.require(contract["cache_sha"] == plan["receipt_sha"], "STEP23_MORNING_ARCHIVE_DRIFT")
    active = prior._read(v8.serving.artifact_root(v8.ROOT) / "obstacle-halfyear-active.json", "active_sha", pins)
    release = prior._read(v8.release_path(v8.ROOT), "release_sha", pins)
    loaded = v8.verify_release(v8.ROOT, release)
    c.require(active["release_sha"] == release["release_sha"]
              and release["period"]["anchor"] == str(ANCHOR)
              and loaded.specification["numeric"] == contract["numeric"],
              "STEP23_MORNING_INSTALLED_RELEASE")

    saved = prior._read(source.native.OUT / "report.json", "report_sha", pins)
    inputs, witness = (
        prior._table(source.native.OUT / name, saved["artifacts"][name], pins)
        for name in ("native-inputs.parquet", "native-predictions.parquet")
    )
    study.prior.baseline._align(inputs, witness)
    c.require(saved["authentic_morning_races"] == witness.race_id.nunique() == 6
              and witness.race_date.min() >= str(ANCHOR), "STEP23_MORNING_ROSTER")
    dataset = prior._read(source.algebra.ref.DATA / "manifest.json", "manifest_sha", pins)
    events = prior._table(
        source.algebra.v1._manifest_file(source.algebra.ref.DATA, dataset, "history.parquet"),
        dataset["files"]["history.parquet"]["sha256"], pins, source.src.HISTORY,
    )
    cards = source._available_mornings(witness, dataset, events, pins)
    fold = study.window._fold(training, ANCHOR, None)
    learn, tune = (
        training.loc[training.race_date.between(fold[f"{role}_first"], fold[f"{role}_last"])]
        for role in ("fit", "calibration")
    )
    c.require(learn.race_id.nunique() == fold["fit_races"]
              and tune.race_id.nunique() == fold["calibration_races"]
              and learn.race_date.max() < tune.race_date.min()
              and tune.race_date.max() <= (ANCHOR - timedelta(days=8)).isoformat(),
              "STEP23_MORNING_TRAINING_TIME")
    values = experiment._interaction(inputs)
    probe = experiment._interaction(inputs.assign(**experiment.PRICE_MUTATION))
    for name in experiment.ADDED:
        np.testing.assert_array_equal(values[name], probe[name])
    model, spec = study.training._model(learn, tune, contract["original_recipe"], numeric)
    files = study.prior._persist_fit(store, "candidate_saved_morning", ANCHOR, model, spec)
    name = next(iter(experiment.ADDED))
    native = harness.NativeMorning(witness, values, cards, loaded)
    tape, scores = native.evaluate(model, spec, name, lambda field: field[name], full_graph=True)
    tape = tape.rename(columns=lambda column: column.replace("baseline_", "control_"))
    data = store.write_parquet("saved-morning-paired-forecasts.parquet", tape)
    return store.write_json("saved-morning-report.json", c.seal({
        "registration_sha": plan["registration_sha"], "source_pins": pins,
        "active_release_sha": release["release_sha"], "source_receipt_sha": saved["report_sha"],
        "paired_forecasts_sha": c.file_sha(data), "scores": scores,
        "saved_cutoffs": {stamp: block[2].isoformat() for stamp, block in cards.items()},
        "fit": {"fold": fold, "files": files}, "same_day_odds_mutation_bitwise": True,
        "saved_morning_races": witness.race_id.nunique(), "saved_morning_runners": len(witness),
        "independent_of_expansion_rule_selection": True,
        "inference_precision_only": True,
    }, "report_sha"))


if __name__ == "__main__":
    print(run(), flush=True)
