"""Replay the selected obstacle candidates on 2015–17."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_idm_followup as study

ref, v1, common, replay = study.ref, study.v1, study.common, study.replay
SOURCE = ref.ROOT / "stable-obstacle-idm-v2-followup-20261202-v2"
TRAIN_YEARS = tuple(range(2010, 2015))
EVALUATE_YEARS = tuple(range(2015, 2018))
FAMILIES = {"kyi_stable", "kyi_stable_and_workout", "clock_and_kyi"}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(p)): common.file_sha(Path(p)) for p in (__file__, study.__file__)}
    registration = ref._read_input(SOURCE / "registration.json", "registration_sha", pins)
    selection = ref._read_input(SOURCE / "selection.json", "selection_sha", pins)
    recent = ref._read_input(SOURCE / "report.json", "report_sha", pins)
    common.require(registration["registration_sha"] == selection["registration_sha"]
                   and selection["selection_sha"] == recent["selection_sha"]
                   and registration["source_pins"][str(Path(study.__file__))] == pins[str(Path(study.__file__))],
                   "OBSTACLE_IDM_EARLIER_LINK_CHANGED")
    recipes = [row for row in selection["chosen"] if row["family"] in FAMILIES]
    common.require(len(recipes) == len(FAMILIES), "OBSTACLE_IDM_EARLIER_CANDIDATES")
    model, _, evidence, dataset = ref._paths(pins)
    _, rule, _ = replay._recipe(pins)
    archive, _ = study.shared.verified_cards(dataset, pins)
    data, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = study.shared.attach(study.shared.attach(data, archive), study._comparison_cards(dataset, pins))
    history, clock_proof = study.clock.archive(dataset)
    dates = rows.race_date.str[:4].astype(int)
    early = rows.loc[dates.between(2009, 2017)].reset_index(drop=True)
    eligible_years = early.race_date.str[:4].astype(int)
    clock_features = study.clock.project(early, history)
    folds = {}
    for year in range(2009, 2018):
        field, p, receipt = ref._historical(rows, model, evidence, year)
        common.require(receipt["calibration_last"] < receipt["eval_first"]
                       and receipt["train_last"] < receipt["calibration_last"]
                       and field[v1.KEYS].equals(early.loc[eligible_years.eq(year), v1.KEYS].reset_index(drop=True)),
                       "OBSTACLE_IDM_EARLIER_TIME_OR_KEYS")
        folds[year] = study.Fold(field, p, clock_features[eligible_years.eq(year)], np.zeros((len(field), 8)))
    freeze = common.seal({
        "source_pins": pins, "chosen_rules": recipes, "candidate_fit_years": list(TRAIN_YEARS),
        "clock_proof": clock_proof,
        "test_years": list(EVALUATE_YEARS), "target_market_prices_used": False,
        "note": "Retrospective older-era refit of the recipes. Each 2010–14 training anchor was calibrated using only preceding seasons. "
                "The 2015–17 anchor is fitted on 2009–13 using the previous v2 chronology check.",
    }, "registration_sha")
    store.write_json("registration.json", freeze)
    training = [study._rebased(folds[year], study._fit_earlier_base(
        study._assemble([folds[previous] for previous in range(2009, year)]), rule,
    )) for year in TRAIN_YEARS]
    fit = study._assemble(training)
    panel = ref._panel(fit.rows, fit.probabilities)
    weight = 1 / panel.sizes[panel.races]
    features = {i: study._design(panel, fit.clock[:, i], fit.pedigree) for i in range(len(study.clock.HALF_LIVES))}
    coefficients = {(r["family"], r["clock_version"], r["penalty"]):
                    ref.adjustment._fit(panel, features[r["clock_version"]][r["family"]], weight, r["penalty"])
                    for r in recipes}
    older_coefficients = study._fit_earlier_base(study._assemble([folds[y] for y in study.clock.OLD_FIT]), rule)
    holdout = {str(y): study._rebased(folds[y], older_coefficients) for y in EVALUATE_YEARS}
    holdout["older_pooled"] = study._assemble(list(holdout.values()))
    results = {period: {k: v1._quality(fold.rows, p, {"earlier_idm_v2_recipe": fold.probabilities})
                        for k, p in study._forecast(fold, coefficients, recipes).items()}
               for period, fold in holdout.items()}
    return store.write_json("report.json", common.seal({
        "registration_sha": freeze["registration_sha"], "reports": results,
        "delta": {period: {
            k: {head: row["metrics"]["candidate"][head] - row["metrics"]["earlier_idm_v2_recipe"][head]
                for head in v1.METRICS} for k, row in evaluations.items()}
            for period, evaluations in results.items()},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
