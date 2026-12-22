"""Compare obstacle feature breadth and model refresh cadence on signed old fields."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_halfyear_native as native
from . import stable_hurdle_hundred_rounds as old


c, study, prior, training = native.c, native.study, native.prior, native.study.training
KEYS, CONTROL = native.KEYS, native.CONTROL
OUT = study.OUT.with_name("stable-goal-hurdle-halfyear-archived-2x2-20261205-v1")
PRIMARY = ("2019", "2020")
SENSITIVITY = ("2021", "2022")
PERIOD = (*PRIMARY, *SENSITIVITY)
ANCHORS = tuple(date(int(year), month, 1) for year in PERIOD for month in (1, 7))
ARMS = (
    "annual_native_v1",
    "halfyear_native_v1",
    "annual_full_canonical",
    "halfyear_full_canonical",
)
PAIRS = (
    ("halfyear_full_canonical", "annual_native_v1"),
    ("halfyear_native_v1", "annual_native_v1"),
    ("annual_full_canonical", "annual_native_v1"),
    ("halfyear_full_canonical", "halfyear_native_v1"),
    ("halfyear_full_canonical", "annual_full_canonical"),
)


def _source(pins):
    signed = prior._read(native.OUT / "report.json", "report_sha", pins)
    raw = signed["comparisons"]["july_direct_root__vs__direct_active_root"]
    corrected = signed["comparisons"]["july_exact_v7__vs__installed_v7"]
    c.require(
        raw["all_three_improved"]
        and corrected["all_three_improved"]
        and signed["authentic_morning_races"] == 6
        and signed["new_holdout_races"] == 0,
        "HURDLE_2X2_NATIVE_PRECONDITION",
    )
    source = prior._read(study.OUT / "archive-inputs.json", "cache_sha", pins)
    inputs = prior._read(
        native.canonical.OUTPUT / native.ANCHOR / "registration.json",
        "registration_sha",
        pins,
    )
    c.require(
        signed["candidate_model_files"]
        and source["original_recipe"] == inputs["contracts"]["obstacle"]["recipe"]
        and source["original_recipe"]["leaves"] == 13
        and source["original_recipe"]["trees"] == 100
        and source["original_recipe"]["stage_weights"] == [1.0, 1.0, 1.0]
        and source["numeric"] == inputs["contracts"]["obstacle"]["numeric"]
        and tuple(map(int, SENSITIVITY)) == training.DEVELOPMENT[:2]
        and not set(map(int, PRIMARY)).intersection(training.DEVELOPMENT),
        "HURDLE_2X2_APPROVED_RECIPE",
    )
    root_release = native.deploy.serving.obstacle_release_path(native.deploy.ROOT)
    root = prior._read(root_release, "release_sha", pins)
    root_spec_file = root_release.with_name("model-inputs.json")
    c.require(
        c.file_sha(root_spec_file) == root["files"][root_spec_file.name],
        "HURDLE_2X2_NATIVE_V1_INPUTS",
    )
    pins[str(root_spec_file)] = root["files"][root_spec_file.name]
    core = list(c.read(root_spec_file)["numeric"])
    full = source["numeric"]
    c.require(
        core == list(native.src.FEATURES)
        and set(core) < set(full)
        and not any("odds" in name or name in prior.LABELS for name in full),
        "HURDLE_2X2_INPUT_FEATURES",
    )
    path = study.OUT / "archive-training.parquet"
    archive = prior._table(path, source["files"][path.name], pins)
    witness = prior._read(old.OUT / "input-cache.json", "cache_sha", pins)
    inherited = prior._read(old.OUT / "registration.json", "registration_sha", pins)
    c.require(
        witness["cache_sha"] == inherited["cache_sha"], "HURDLE_2X2_OOF_REFERENCE"
    )
    names = [f"{CONTROL}_{head}" for head in prior.HEADS]
    oof = prior._table(
        old.OUT / "input-cache.parquet",
        witness["projection_sha"],
        pins,
        [*KEYS, "cohort", *names],
    )
    rows = archive.loc[archive.race_date.str[:4].isin(PERIOD)]
    oof = oof.loc[oof.race_date.str[:4].isin(PERIOD) & oof.cohort.ne("morning")]
    study.prior.baseline._align(rows, oof)
    return (
        archive,
        rows,
        oof,
        source["original_recipe"],
        {
            "native_v1": core,
            "full_canonical": full,
        },
        {
            "private_native_report_sha": signed["report_sha"],
            "archive_input_receipt_sha": source["cache_sha"],
            "earlier_oof_reference_sha": witness["cache_sha"],
            "native_v1_release_sha": root["release_sha"],
        },
    )


def _fit_plan(archive):
    folds = {}
    for anchor in ANCHORS:
        fold = study.window._fold(archive, anchor, None)
        max_label_day = (anchor - timedelta(days=8)).isoformat()
        fit = archive.loc[
            archive.race_date.between(fold["fit_first"], fold["fit_last"])
        ]
        tune = archive.loc[
            archive.race_date.between(
                fold["calibration_first"], fold["calibration_last"]
            )
        ]
        c.require(
            fit.race_id.nunique() == fold["fit_races"]
            and tune.race_id.nunique() == fold["calibration_races"]
            and fit.race_date.max()
            < tune.race_date.min()
            <= tune.race_date.max()
            <= max_label_day
            < str(anchor),
            "HURDLE_2X2_STRICT_TRAINING_SPLIT",
        )
        folds[anchor] = fit, tune, fold
    return folds


def _fit_predict(rows, folds, recipe, inputs, store):
    years = rows.race_date.str[:4]
    halfyear = rows.race_date.map(study.prior._anchor)
    values = {name: np.full((len(rows), 3), np.nan) for name in ARMS}
    evidence = {}
    for feature, numeric in inputs.items():
        evidence[feature] = {}
        for anchor, (fit, tune, fold) in folds.items():
            estimator, specification = training._model(fit, tune, recipe, numeric)
            matching = {f"halfyear_{feature}": halfyear.eq(anchor)}
            if anchor.month == 1:
                matching[f"annual_{feature}"] = years.eq(str(anchor.year))
            for arm, mask in matching.items():
                target = rows.loc[mask]
                c.require(
                    target.race_date.min() >= str(anchor),
                    "HURDLE_2X2_FORWARD_PREDICTION",
                )
                prediction = study._predict(estimator, target, specification)
                np.testing.assert_array_equal(
                    prediction,
                    study._predict(
                        estimator,
                        target.assign(**native.deploy.PRICE_MUTATION),
                        specification,
                    ),
                )
                values[arm][mask] = prediction
            evidence[feature][str(anchor)] = {
                "fold": fold,
                "files": study.prior._persist_fit(
                    store, feature, anchor, estimator, specification
                ),
                "arms_using_same_fitted_bytes": list(matching),
            }
            print(feature, anchor, ", ".join(matching), flush=True)
    c.require(
        all(np.isfinite(p).all() for p in values.values()),
        "HURDLE_2X2_INCOMPLETE_PREDICTIONS",
    )
    return values, evidence


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (native, prior, study, training, study.window, old)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    history, rows, oof, recipe, features, evidence = _source(pins)
    folds = _fit_plan(history)
    years = rows.race_date.str[:4]
    panels = {
        "primary_2019_2020": years.isin(PRIMARY),
        "sensitivity_2021_2022": years.isin(SENSITIVITY),
        **{year: years.eq(year) for year in PERIOD},
    }
    plan = c.seal(
        {
            "hypothesis": "Separate six-month refit effects from additional canonical inputs by comparing their two-by-two combinations in prior eras.",
            "period_roles": {
                "primary": "2019–20, before v1 hyperparameter development and outside current candidate development/results comparison; seen previously by other research.",
                "sensitivity": "2021–22, previously used in v1 development.",
            },
            "archived_input_role": "Signed revised JRDB backfill at fixed D−7 predictor lag; matched retrospectively, no authentic 09:00 or old v7 replay.",
            "outcomes": "Canonical complete hurdle fields with formal SED ranks and independently certified HJC paid-place eligibility.",
            "common_recipe": recipe,
            "years": list(PERIOD),
            "folds": {str(anchor): data[2] for anchor, data in folds.items()},
            "arms": list(ARMS),
            "features_by_arm_family": features,
            "frozen_comparisons": [list(pair) for pair in PAIRS],
            "race_ids_by_panel": {
                key: sorted(set(rows.race_id[mask])) for key, mask in panels.items()
            },
            "prior_evidence": evidence,
            "inputs": pins.copy(),
            "same_day_odds_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    forecasts, models = _fit_predict(rows, folds, recipe, features, store)
    reference = prior.replay.old._array(oof, CONTROL)
    paired = {
        panel: {
            f"{candidate}__vs__{control}": study._score(
                rows.loc[mask], forecasts[candidate][mask], forecasts[control][mask]
            )
            for candidate, control in PAIRS
        }
        for panel, mask in panels.items()
    }
    file = store.write_parquet(
        "archived-raw-predictions.parquet",
        study._frame(rows, {**forecasts, "previous_oof_parity_witness": reference}),
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "raw_only": True,
                "fitted_models": sum(map(len, models.values())),
                "models": models,
                "comparisons": paired,
                "halfyear_full_existing_oof_max_absolute_difference": float(
                    np.abs(forecasts["halfyear_full_canonical"] - reference).max()
                ),
                "same_day_odds_mutation_bitwise": True,
                "native_morning_and_v7_archive_races": 0,
                "prediction_file_sha": c.file_sha(file),
                "deployment_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
