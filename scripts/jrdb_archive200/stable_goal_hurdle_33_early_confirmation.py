"""Confirm the locked hurdle shortlist on separate chronological 2019–20 fields."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_33_hypotheses as campaign
from . import stable_goal_hurdle_early_archive as archive

c, study, prior, layers, middle = (
    archive.c,
    archive.study,
    archive.prior,
    archive.early,
    archive.middle,
)
OUT = study.OUT.with_name("stable-goal-hurdle-33-early-confirmation-20261205-v1")
YEARS = (2019, 2020)
STAGES = archive.STAGES
KEYS, LABELS = archive.KEYS, archive.source.LABELS


def _source(pins):
    completed = prior._read(campaign.OUT / "final-report.json", "report_sha", pins)
    earlier = prior._read(archive.OUT / "report.json", "report_sha", pins)
    old_plan = prior._read(archive.OUT / "registration.json", "registration_sha", pins)
    fixed = archive.source.fixed
    trained = prior._read(fixed.OUT / "registration.json", "registration_sha", pins)
    signed = prior._read(study.OUT / "archive-inputs.json", "cache_sha", pins)
    candidates = {}
    for filepath in sorted((campaign.OUT / "rounds").glob("*.json")):
        record = prior._read(filepath, "round_sha", pins)
        name = record["hypothesis"]
        if name in completed["shortlisted_for_independent_replay"]:
            c.require(
                record["round_sha"] == completed["decisions"][name]
                and record["teacher_and_forward_improved"] is True,
                "HURDLE_CONFIRM_CANDIDATE_BINDING",
            )
            candidates[name] = record["round_sha"]
    c.require(
        completed["rounds_completed"] == 33
        and earlier["registration_sha"] == old_plan["registration_sha"]
        and old_plan["primary"] == list(YEARS)
        and old_plan["control_fit_same_coefficients_for_candidate"] is True
        and old_plan["fixed_candidate"] == "halfyear_full_canonical"
        and trained["features_by_arm_family"]["full_canonical"] == signed["numeric"]
        and trained["common_recipe"] == signed["original_recipe"]
        and earlier["historical_comparison_passed"] is True,
        "HURDLE_CONFIRM_CONTROL_BINDING",
    )
    profile, _, held, _ = archive._read_inputs(ArtifactStore(archive.source.OUT), pins)
    reference = prior._table(
        archive.OUT / "archived-predictions.parquet", earlier["predictions_sha"], pins
    )
    training = prior._table(
        study.OUT / "archive-training.parquet",
        signed["files"]["archive-training.parquet"],
        pins,
    )
    selected = profile.loc[profile.race_date.str[:4].isin(map(str, YEARS))].reset_index(
        drop=True
    )
    archive.source._keys(selected, reference, labels=True)
    features = training.loc[training.race_id.isin(selected.race_id)].reset_index(
        drop=True
    )
    archive.source._keys(selected, features, labels=True)
    for year in YEARS:
        old_reference = reference.loc[reference.race_date.str[:4].eq(str(year))]
        np.testing.assert_array_equal(
            prior.replay.old._array(old_reference, "halfyear_v1"),
            prior.replay.old._array(held[year], "halfyear_full_canonical"),
        )
    history, clocks = archive._archive_history(pins)
    coefficients = {}
    for year in YEARS:
        link = archive.OUT / f"coefficients-{year}.json"
        checksum = earlier["chronology"][str(year)]["coefficient_sha"]
        c.require(c.file_sha(link) == checksum, "HURDLE_CONFIRM_COEFFICIENT_BYTES")
        pins[str(link)] = checksum
        coefficients[year] = c.read(link)
    return (
        completed,
        candidates,
        trained,
        signed,
        profile,
        selected,
        features,
        reference,
        training,
        history,
        clocks,
        coefficients,
    )


def _controls(profile, selected, reference, history, clock_history, coefficients):
    static_history = layers._as_prior(
        profile, history[layers.research.HISTORY_COLUMNS], "SED"
    )
    safe_clocks = layers._as_prior(profile, clock_history, "CLOCK", KEYS[:3])
    ratings = layers.research._opponent_strength(
        static_history, pd.Index(profile.horse_id.unique())
    )
    clock_values = layers.v3.clock.project(selected, safe_clocks)
    middle_form = middle.project(selected, history)
    book = archive.v7.study.CollateralBook(history)
    styles = {}
    for year in YEARS:
        selector = selected.race_date.str[:4].eq(str(year))
        block = selected.loc[selector].reset_index(drop=True)
        cutoff = (
            date.fromisoformat(block.race_date.max())
            - timedelta(days=layers.v1.inputs.LAG_DAYS)
        ).isoformat()
        form = (
            ratings.loc[ratings.race_date.le(cutoff)].reset_index(drop=True),
            safe_clocks.loc[safe_clocks.race_date.le(cutoff)].reset_index(drop=True),
        )
        record = coefficients[year]
        lower = layers.Coefficients(
            *(np.asarray(record[k]) for k in ("v2_experience", "v2_idm", "v3", "v4"))
        )
        higher = (
            (np.asarray(record["v5"]), record["v5_support"]),
            np.asarray(record["v6"]),
            np.asarray(record["v7"]),
        )
        old = reference.loc[selector]
        guesses = {
            stage: prior.replay.old._array(old, f"halfyear_{stage}") for stage in STAGES
        }
        stage = layers.EarlyResult(
            block, guesses, {}, lower, clock_values[selector], form
        )
        forecast, fallbacks, support = archive._alternate(
            stage, guesses["v1"], middle_form, *higher, book
        )
        for key, values in forecast.items():
            np.testing.assert_allclose(values, guesses[key], atol=1e-12, rtol=0)
        styles[year] = (stage, middle_form, higher, book, guesses, fallbacks, support)
    return styles


def _fit(training, features, train_plan, signed, feature, store):
    numeric = [*signed["numeric"], feature]
    out = np.full((len(features), 3), np.nan)
    receipts = {}
    for year in YEARS:
        for month in (1, 7):
            anchor = date(year, month, 1)
            fold = train_plan["folds"][str(anchor)]
            train = training.loc[
                training.race_date.between(fold["fit_first"], fold["fit_last"])
            ]
            tune = training.loc[
                training.race_date.between(
                    fold["calibration_first"], fold["calibration_last"]
                )
            ]
            mask = features.race_date.map(study.prior._anchor).eq(anchor)
            rows = features.loc[mask]
            c.require(
                train.race_id.nunique() == fold["fit_races"]
                and tune.race_id.nunique() == fold["calibration_races"]
                and train.race_date.max() < tune.race_date.min()
                and tune.race_date.max()
                <= (anchor - timedelta(days=8)).isoformat()
                < rows.race_date.min(),
                "HURDLE_CONFIRM_FIT_TIME",
            )
            model, spec = study.training._model(
                train, tune, signed["original_recipe"], numeric
            )
            out[mask] = study._predict(model, rows, spec)
            np.testing.assert_array_equal(
                out[mask],
                study._predict(model, rows.assign(**archive.v7.PRICE_MUTATION), spec),
            )
            receipts[str(anchor)] = {
                "fit_races": fold["fit_races"],
                "calibration_races": fold["calibration_races"],
                "calibration_through": fold["calibration_last"],
                "files": study.prior._persist_fit(store, feature, anchor, model, spec),
            }
    c.require(
        np.isfinite(out).all() and len(receipts) == 4, "HURDLE_CONFIRM_MISSING_FIT"
    )
    return out, receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, prepare_only):
    store = ArtifactStore(output.resolve())
    modules = (
        archive,
        layers,
        middle,
        campaign,
        campaign.catalog,
        study,
        study.training,
    )
    pins = {str(Path(m.__file__).resolve()): c.file_sha(m.__file__) for m in modules}
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    (
        completed,
        candidates,
        trained,
        signed,
        profile,
        selected,
        features,
        reference,
        training,
        history,
        clocks,
        parameters,
    ) = _source(pins)
    registration = c.seal(
        {
            "candidate_campaign_report_sha": completed["report_sha"],
            "candidate_correction_rule": "Retain the registered feature formula and original LightGBM recipe. Relearn only the pre-anchor weights of the original model at January and July anchors for each historical year.",
            "candidates": candidates,
            "scope": "Earlier revised JRDB archive outside the shortlist criteria. The current base's vintage analogues were previously evaluated here for v8 cadence approval.",
            "field_ids": {
                str(year): sorted(
                    set(
                        selected.loc[
                            selected.race_date.str[:4].eq(str(year)), "race_id"
                        ]
                    )
                )
                for year in YEARS
            },
            "chronology": "Use the registered 2x2 semiannual fit and calibration windows. Reuse unchanged historical v2–v7 correction coefficients calibrated using earlier-only labels.",
            "metric_gate": "Require all three decreases in raw and corrected forecasts both years and pooled. Report paired-day 95% intervals.",
            "same_day_odds_predictors": False,
            "sources": pins,
        },
        "registration_sha",
    )
    lock = store.path("registration.json")
    if lock.exists():
        c.require(
            prior._read(lock, "registration_sha", {}) == registration,
            "HURDLE_CONFIRM_LOCK_CHANGED",
        )
    else:
        store.write_json(lock.name, registration)
    if prepare_only:
        return lock
    controls = _controls(profile, selected, reference, history, clocks, parameters)
    print(
        "all seven signed control stages rechecked",
        registration["registration_sha"],
        flush=True,
    )
    results = {}
    for name, _, calculate in campaign.catalog.HYPOTHESES:
        if name not in candidates:
            continue
        train = campaign._column(training, name, calculate)
        target = campaign._column(features, name, calculate)
        raw, models = _fit(train, target, trained, signed, name, store)
        years, saved = {}, []
        for year, (
            stage,
            projected,
            after,
            book,
            baseline,
            parent_fail,
            parent_support,
        ) in controls.items():
            when = selected.race_date.str[:4].eq(str(year))
            candidate, skipped, support = archive._alternate(
                stage, raw[when], projected, *after, book
            )
            probe = replace(stage, rows=stage.rows.assign(**archive.v7.PRICE_MUTATION))
            changed, price_skipped, price_support = archive._alternate(
                probe, raw[when], projected, *after, book
            )
            for s in STAGES:
                np.testing.assert_array_equal(candidate[s], changed[s])
            c.require(
                skipped == parent_fail == price_skipped
                and support == parent_support == price_support,
                "HURDLE_CONFIRM_SUPPORT_SCOPE_CHANGED",
            )
            years[str(year)] = archive._scores(stage.rows, baseline, candidate)
            saved.append(
                study._frame(
                    stage.rows,
                    {
                        **{
                            f"baseline_{key}": values
                            for key, values in baseline.items()
                        },
                        **{
                            f"candidate_{key}": values
                            for key, values in candidate.items()
                        },
                    },
                )
            )
        combined = pd.concat(saved, ignore_index=True)
        pooled = archive._scores(
            combined,
            {
                key: prior.replay.old._array(combined, f"baseline_{key}")
                for key in STAGES
            },
            {
                key: prior.replay.old._array(combined, f"candidate_{key}")
                for key in STAGES
            },
        )
        path = store.write_parquet(f"forecasts/{name}.parquet", combined)
        result = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_source_round_sha": candidates[name],
                "by_year": years,
                "combined": pooled,
                "strictly_improved_every_period": all(
                    period[key]["all_three_improved"]
                    for period in (*years.values(), pooled)
                    for key in ("v1", "v7")
                ),
                "trained_models": models,
                "prediction_sha": c.file_sha(path),
                "same_day_odds_mutation_bitwise_all_7_stages": True,
            },
            "candidate_sha",
        )
        store.write_json(f"candidates/{name}.json", result)
        results[name] = result
        print(name, result["strictly_improved_every_period"], flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidates": results,
                "races": int(selected.race_id.nunique()),
                "runners": len(selected),
                "actual_halfyear_fits": sum(
                    len(result["trained_models"]) for result in results.values()
                ),
                "suitable_for_further_adoption_review": sorted(
                    name
                    for name, result in results.items()
                    if result["strictly_improved_every_period"]
                ),
                "signed_control_all_7_stages_replay_tolerance": 1e-12,
                "deployment_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, prepare_only=args.prepare_only), flush=True)
