"""Paired, prior-only obstacle experience and historical clock experiment."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_early_archive as replay

c, source, study, prior = replay.c, replay.source, replay.study, replay.prior
fixed, graph, cards = source.fixed, source.graph, source.cards
KEYS, LABELS, HEADS = source.KEYS, source.LABELS, source.HEADS
YEARS = (2021, 2022)
ANCHORS = tuple(date(year, month, 1) for year in YEARS for month in (1, 7))
OUT = study.OUT.with_name("step23-market-obstacle-v1")
PRICE_MUTATION = replay.v7.PRICE_MUTATION
NOVICE_LIMIT = 2
CLOCKS = (("sed_clock_quality", "sed_clock_support"),
          ("sed_course_clock", "sed_course_support"))
ADDED = {
    "novice_clock_weighted": "I(jump_starts <= 2) * sed_clock_quality * sed_clock_support",
    "novice_clock_support": "I(jump_starts <= 2) * sed_clock_support",
    "novice_course_clock_weighted": "I(jump_starts <= 2) * sed_course_clock * sed_course_support",
    "novice_course_clock_support": "I(jump_starts <= 2) * sed_course_support",
}


def _interaction(rows):
    novice = rows.jump_starts.le(NOVICE_LIMIT).where(rows.jump_starts.notna())
    columns = {}
    names = iter(ADDED)
    for clock, coverage in CLOCKS:
        support = rows[coverage]
        c.require(support.dropna().between(0, 1).all(), "STEP23_CLOCK_COVERAGE")
        columns[next(names)] = rows[clock] * support * novice
        columns[next(names)] = support * novice
    return rows.assign(**columns)


def _correction_inputs(pins):
    profile, roots, _, _ = replay._read_inputs(ArtifactStore(source.OUT), pins)
    dataset = prior._read(replay.ref.DATA / "manifest.json", "manifest_sha", pins)
    for name in ("features.parquet", "labels.parquet", "history.parquet"):
        ref = dataset["files"][name]
        pins[str(replay.ref.DATA / name)] = ref["sha256"]
    all_rows, _ = graph.v1._dataset_rows(replay.ref.DATA, dataset)
    rows = source._sort(all_rows.loc[all_rows.race_date.str[:4].isin(map(str, YEARS))])
    ref = dataset["original_long_manifest"]
    file = cards.replay._hashed(Path(ref["path"]), ref["sha256"], pins)
    manifest = replay.ref._read_input(file, "manifest_sha", pins)
    c.require(set(cards.KYI) <= set(manifest["comparison_only"]), "STEP23_ARCHIVE_KYI")
    contexts = []
    for year in YEARS:
        decl = manifest["years"][str(year)]["files"]
        feature, comparison = (
            cards.replay._hashed(file.parent / decl[name]["path"], decl[name]["sha256"], pins)
            for name in ("features", "comparison")
        )
        card = pd.read_parquet(
            feature, columns=[*KEYS, "idm"],
            filters=[("track_code", "==", 3), ("entry_status", "==", "started")],
        )
        extra = pd.read_parquet(comparison, columns=[*KEYS, *cards.KYI])
        contexts.append(cards.shared.attach(card, extra))
    rows = cards.shared.attach(rows, pd.concat(contexts, ignore_index=True))

    history_file = graph.v1._manifest_file(replay.ref.DATA, dataset, "history.parquet")
    history = pd.read_parquet(
        history_file, columns=graph.src.HISTORY,
        filters=[("race_date", "<=", f"{YEARS[-1]}-12-31")],
    )
    clock_release = replay.v7.serving.obstacle_clock_release_path(replay.v7.ROOT)
    clock_manifest = prior._read(clock_release, "release_sha", pins)
    clock_name = "clock-history.parquet"
    clocks = prior._table(
        clock_release.with_name(clock_name), clock_manifest["files"][clock_name], pins,
    )
    graph.v3._verify_history(clocks, clock_manifest)
    clocks = clocks.loc[clocks.race_date.le(f"{YEARS[-1]}-12-31")].reset_index(drop=True)
    return pd.concat([profile, rows], ignore_index=True), rows, roots, history, clocks


def _fit_roots(training, rows, signed, reference, store):
    recipe, numeric = signed["original_recipe"], signed["numeric"]
    years = rows.race_date.map(study.prior._anchor)
    forecasts = {}
    receipts = {}
    for name, features in (("control", numeric), ("candidate", numeric + list(ADDED))):
        values = np.full((len(rows), 3), np.nan)
        receipts[name] = {}
        for anchor in ANCHORS:
            fold = study.window._fold(training, anchor, None)
            learn, tune = (
                training.loc[training.race_date.between(fold[f"{p}_first"], fold[f"{p}_last"])]
                for p in ("fit", "calibration")
            )
            mask = years.eq(anchor)
            target = rows.loc[mask]
            c.require(
                learn.race_id.nunique() == fold["fit_races"]
                and tune.race_id.nunique() == fold["calibration_races"]
                and learn.race_date.max() < tune.race_date.min()
                and tune.race_date.max() <= (anchor - timedelta(days=8)).isoformat()
                and str(anchor) <= target.race_date.min(),
                "STEP23_ROOT_TIME_OR_KEYS",
            )
            model, spec = study.training._model(learn, tune, recipe, features)
            values[mask] = study._predict(model, target, spec)
            np.testing.assert_array_equal(
                values[mask], study._predict(model, target.assign(**PRICE_MUTATION), spec),
            )
            receipts[name][str(anchor)] = {
                "fold": fold,
                "files": study.prior._persist_fit(store, name, anchor, model, spec),
            }
            print(f"{name} {anchor}: {target.race_id.nunique()} races", flush=True)
        c.require(np.isfinite(values).all(), "STEP23_ROOT_MISSING_PROBABILITY")
        forecasts[f"{name}_raw"] = values
    earlier = prior.replay.old._array(reference, source.CANDIDATE)
    np.testing.assert_allclose(forecasts["control_raw"], earlier, atol=1e-12, rtol=0)
    return forecasts, receipts, float(np.max(np.abs(forecasts["control_raw"] - earlier)))


def _correct(profile, rows, roots, history, clocks, raw, store):
    layers, lower = replay.early.fit_predict(profile, roots, history, clocks, years=YEARS)
    projected = replay.middle.project(profile, history)
    _, p6, parameters, middle = replay._middle_folds(layers, projected)
    book = replay.v7.study.CollateralBook(history)
    values = {f"{arm}_corrected": np.full((len(rows), 3), np.nan) for arm in ("control", "candidate")}
    receipts = {}
    for year in YEARS:
        panel = layers[year]
        mask = rows.race_date.str.startswith(str(year))
        source._keys(rows.loc[mask], panel.rows, labels=True)
        older = {season: value for season, value in p6.items() if season < year}
        history_rows, old_predictions, proof = replay._fit_archive(
            older, replay._cutoff(year, panel.rows),
        )
        c.require(history_rows is not None, "STEP23_UNFITTED_CORRECTION")
        design_rows, design = replay._collateral_design(history_rows, old_predictions, book)
        recipe = replay.v7.RECIPE
        collateral = replay.v7.study.scoring._fit(
            design_rows, design, recipe["objective"], recipe["penalty"],
        )
        support, shift = parameters[year]
        coefficients = {
            **dict(zip(("v2_experience", "v2_idm", "v3", "v4"), panel.coefficients, strict=True)),
            "v5": support[0], "v6": shift, "v7": collateral,
        }
        file = store.write_json(f"coefficients-{year}.json", {
            **{key: item.tolist() for key, item in coefficients.items()},
            "v5_support": support[1],
        })
        failures = {}
        price_probe = replace(panel, rows=panel.rows.assign(**PRICE_MUTATION))
        for arm in ("control", "candidate"):
            acquired = raw[f"{arm}_raw"][mask]
            forecast, fallback, unsupported = replay._alternate(
                panel, acquired, projected, support, shift, collateral, book,
            )
            changed, changed_fallback, changed_unsupported = replay._alternate(
                price_probe, acquired, projected, support, shift, collateral, book,
            )
            for stage in replay.STAGES:
                np.testing.assert_array_equal(forecast[stage], changed[stage])
            c.require(fallback == changed_fallback and unsupported == changed_unsupported,
                      "STEP23_CORRECTION_ODDS_MUTATION")
            values[f"{arm}_corrected"][mask] = forecast["v7"]
            failures[arm] = (fallback, unsupported)
        c.require(failures["control"] == failures["candidate"], "STEP23_CORRECTION_ROSTER")
        receipts[str(year)] = {
            "coefficient_sha": c.file_sha(file), "v2_to_v4": lower[year],
            "v5_to_v6": middle[year], "v7": proof,
            "fallback_counts": {phase: len(items) for phase, items in failures["control"][0].items()},
            "v7_no_support_fields": len(failures["control"][1][1]),
        }
    c.require(all(np.isfinite(v).all() for v in values.values()), "STEP23_INCOMPLETE_CORRECTION")
    return values, receipts


def _metrics(rows, probabilities):
    panels = {str(y): rows.race_date.str.startswith(str(y)).to_numpy() for y in YEARS}
    panels["combined"] = np.ones(len(rows), dtype=bool)
    return {
        panel: {
            layer: study._score(rows.loc[mask], probabilities[f"candidate_{layer}"][mask],
                                probabilities[f"control_{layer}"][mask])
            for layer in ("raw", "corrected")
        }
        for panel, mask in panels.items()
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(path).resolve()): c.file_sha(path) for path in (
        __file__, replay.__file__, source.__file__, replay.early.__file__,
        replay.middle.__file__, study.__file__, study.training.__file__,
    )}
    signed = prior._read(study.OUT / "archive-inputs.json", "cache_sha", pins)
    name = "archive-training.parquet"
    training = prior._table(study.OUT / name, signed["files"][name], pins)
    training = _interaction(training)
    earlier = prior._read(fixed.OUT / "report.json", "report_sha", pins)
    earlier_plan = prior._read(fixed.OUT / "registration.json", "registration_sha", pins)
    c.require(
        earlier["registration_sha"] == earlier_plan["registration_sha"]
        and earlier_plan["features_by_arm_family"]["full_canonical"] == signed["numeric"]
        and earlier_plan["common_recipe"] == signed["original_recipe"]
        and set(ADDED).isdisjoint(signed["numeric"])
        and not any("odds" in name or name in LABELS for name in signed["numeric"]),
        "STEP23_CONTROL_RECIPE",
    )
    reference = prior._table(fixed.OUT / "archived-raw-predictions.parquet",
                             earlier["prediction_file_sha"], pins)
    reference = source._sort(reference.loc[reference.race_date.str[:4].isin(map(str, YEARS))])
    profile, rows, roots, history, clocks = _correction_inputs(pins)
    rows = source._sort(training.loc[training.race_date.str[:4].isin(map(str, YEARS))])
    source._keys(profile.loc[profile.race_date.str[:4].isin(map(str, YEARS))], rows, labels=True)
    source._keys(rows, reference, labels=True)
    c.require(not rows[list(KEYS)].duplicated().any() and rows.race_id.nunique() == 247
              and len(rows) == 2850, "STEP23_FROZEN_TARGET_ROSTER")
    for year in YEARS:
        block = reference.loc[reference.race_date.str.startswith(str(year))]
        roots[year] = prior.replay.old._array(block, source.BASE)

    plan = c.seal({
        "years": list(YEARS), "races": 247, "runners": 2850,
        "fit_anchors": [str(anchor) for anchor in ANCHORS],
        "receipt_sha": signed["cache_sha"], "source_pins": pins,
        "fixed_features": signed["numeric"], "candidate_only_features": ADDED,
        "recipe": signed["original_recipe"], "prior_SED_lag_days": graph.src.LAG_DAYS,
        "fit_label_lag_days": 8, "correction_label_lag_days": 8,
        "corrections": "Existing v2–v7 formulas with shared calendar-year coefficients based on only earlier out-of-fold annual v1 controls.",
        "metrics": ["winner_nll", "top2_brier", "place_brier"],
        "historical_availability": "Revised JRDB archive with historical lag. Actual morning KYI availability is not authenticated in this cohort.",
        "actual_saved_morning_races": 0, "race_day_odds_features": False,
    }, "registration_sha")
    store.write_json("registration.json", plan)

    raw, models, parity = _fit_roots(training, rows, signed, reference, store)
    values, corrections = _correct(profile, rows, roots, history, clocks, raw, store)
    forecasts = {**raw, **values}
    tape = study._frame(rows, forecasts).assign(jump_starts=rows.jump_starts)
    paid = tape.place.where(tape.place_training_eligible.fillna(False)).astype(float)
    paid_depth = paid.groupby(tape.race_id).transform("sum")
    for arm, p in forecasts.items():
        tape[f"{arm}_place_probability"] = np.where(
            paid_depth.eq(2), p[:, 1], np.where(paid_depth.ge(3), p[:, 2], np.nan),
        )
    file = store.write_parquet("paired-forecasts.parquet", tape)
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "paired_forecasts_sha": c.file_sha(file),
        "scores": _metrics(rows, forecasts), "root_fit": models, "corrections": corrections,
        "raw_control_reference_max_abs_error": parity,
        "same_day_odds_mutation_bitwise_both_arms": True, "saved_morning_races": 0,
    }, "report_sha"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
