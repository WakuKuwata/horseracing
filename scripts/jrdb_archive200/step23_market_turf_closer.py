"""Run paired 2023 turf closing-form fits and an archived v16 replay."""

from __future__ import annotations

import argparse
import platform
from datetime import date
from pathlib import Path
from unittest.mock import patch

import lightgbm
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import step23_market_turf_holdout as shared

base, annual, c, flat, train = shared.base, shared.annual, shared.c, shared.flat, shared.train
KEYS, HEADS, LABELS = shared.KEYS, shared.HEADS, shared.LABELS
OUT = base.OUT.with_name("turf-closer-holdout-2023-v1")
PROTOCOL = OUT.with_name("turf-closer-response-v1") / "protocol.json"
REFERENCE = OUT.with_name("stable-flat-base-2023-20261203-v1")
YEAR, BEGIN, END = "2023", "2023-01-01", "2024-01-01"
ANCHORS = (BEGIN, "2023-07-01")
RAW_TAPE, CORRECTED_TAPE = shared.RAW_TAPE, shared.CORRECTED_TAPE


def _sources(pins):
    files, config, contract = base._load_source(pins)
    source = files["training_full.parquet"]
    training = flat._order(pd.read_parquet(source, filters=[("race_date", "<", END)]))
    labels = flat._order(pd.read_parquet(
        files["historical_labels"], columns=[*KEYS, *LABELS],
        filters=[("race_date", ">=", BEGIN), ("race_date", "<", END)],
    ))
    target = flat._order(training.loc[training.race_date.ge(BEGIN) & training.track_code.eq(1)])
    pd.testing.assert_frame_equal(
        target[[*KEYS, "finish_order"]], labels[[*KEYS, "finish_order"]],
        check_dtype=False, check_exact=True,
    )
    c.require(
        labels.race_id.nunique() == 1590 and len(labels) == 21314
        and labels.race_date.str[5:7].nunique() == 12 and labels.place_training_eligible.all(),
        "TURF_CLOSER_TARGET_CENSUS",
    )
    windows = [train.period(date.fromisoformat(stamp), config) for stamp in ANCHORS]
    return training, labels, config, contract, windows


def _signed_control(pins):
    report = flat.production._doc(REFERENCE / "report.json", "report_sha", pins)
    name = "small_leaves.parquet"
    probabilities = flat.production._table(REFERENCE / name, report["predictions_sha"][name], pins)
    files = {
        stamp: report["models"][i]["small_leaves"]["files"] for i, stamp in enumerate(ANCHORS)
    }
    return probabilities, files


def _check_control(store, pins, stamp, fitted, reference):
    probabilities, files = reference
    for name, fresh_name in (("model-inputs.json", "model-inputs.json"), ("model.txt", "stage-1.txt")):
        source = f"models/{stamp}/small_leaves/{name}"
        flat._checked_file(REFERENCE / source, files[stamp][source], pins)
        flat._checked_file(store.root / f"fits/{stamp}/control/control/{fresh_name}", files[stamp][source], pins)
    witness = flat._join(fitted[KEYS], probabilities, HEADS)
    np.testing.assert_array_equal(annual._forecast(fitted, "raw_control"), witness[HEADS].to_numpy(float))
    return {"model_file_identical": True, "input_spec_identical": True, "predictions_bitwise": True}


def _paired_fit(training, labels, config, contract, windows, features, store, pins, reference):
    targets = flat._join(labels, training, [name for name in training if name not in {*KEYS, *LABELS}])
    paired, receipts = [], {}
    through = training.race_date.max()
    with patch.object(base, "EXTRA", features), patch.object(shared, "EXTRA", features):
        for rules in windows:
            stamp = rules["anchor"]
            held = base.study._rows_for_fold(targets, rules)
            frame, detail = base._save_fold(store, rules, config, contract, training, held, through)
            detail["control_parity"] = _check_control(store, pins, stamp, frame, reference)
            detail["candidate_feature_use"] = shared._candidate_feature_use(store, stamp)
            paired.append(frame)
            receipts[stamp] = detail
    rows = flat._order(pd.concat(paired, ignore_index=True))
    pd.testing.assert_frame_equal(rows[[*KEYS, *LABELS]], labels, check_dtype=False, check_exact=True)
    return rows, receipts


def _scores(rows, stages):
    cohorts = {"overall": rows}
    cohorts.update({stamp: rows.loc[rows.training_anchor.eq(stamp)] for stamp in ANCHORS})
    return {name: {stage: base._score(cohort, stage) for stage in stages}
            for name, cohort in cohorts.items()}


@threadpool_limits.wrap(limits=1)
def raw(output, protocol_path):
    from . import turf_closer_response_features as projection

    store = ArtifactStore(output.resolve())
    protocol_path = protocol_path.resolve()
    pins = {str(Path(path).resolve()): c.file_sha(path) for path in (
        __file__, projection.__file__, shared.__file__, base.__file__, train.__file__, protocol_path,
    )}
    protocol = c.read(protocol_path)
    features = tuple(projection.EXTRA)
    c.require(
        len(features) == len(set(features)) == 4
        and protocol["evaluation"] == [BEGIN, END]
        and protocol["refit_anchors"] == list(ANCHORS)
        and protocol["candidate_columns"] == list(features),
        "TURF_CLOSER_FROZEN_PROTOCOL",
    )
    training, labels, config, contract, windows = _sources(pins)
    reference = _signed_control(pins)
    c.require(set(features).isdisjoint(training), "TURF_CLOSER_OVERLAPPING_FEATURE")
    registration = c.seal({
        "historical_year": YEAR,
        "period_inclusive_start_exclusive_end": [BEGIN, END],
        "windows": windows,
        "prior_exposure": "The current recipe used 2021/2022 diagnosis. Earlier start/pace studies independently used the 2023 archive.",
        "frozen_protocol_file_sha": pins[str(protocol_path)], "protocol": protocol,
        "candidate_only_columns": features,
        "control": "Exact half-year flat small-leaves refit, verified against both signed 2023 model files and runner predictions.",
        "actual_same_day_market_inputs": False,
        "inherited_price_features": "Prior-race odds and JRDB reference odds shared across both arms.",
        "correction": "Signed archival v16 chronology with an identical annual fit for both arms.",
        "runtime": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__, "threads": 1},
        "source_pins": pins.copy(),
    }, "registration_sha")
    store.write_json("registration.json", registration)
    enriched, coverage = projection.add_features(training, pins)
    c.require(set(enriched.columns) - set(training.columns) == set(features), "TURF_CLOSER_UNEXPECTED_PROJECTION_COLUMNS")
    pd.testing.assert_frame_equal(enriched[training.columns], training, check_exact=True)
    c.require(enriched.loc[enriched.track_code.ne(1), list(features)].isna().all().all(), "TURF_CLOSER_NON_TURF_FEATURE")
    paired, fits = _paired_fit(enriched, labels, config, contract, windows, features, store, pins, reference)
    result = store.write_parquet(RAW_TAPE, paired)
    return store.write_json("raw-report.json", c.seal({
        "registration_sha": registration["registration_sha"], "fitted_models": 2 * len(windows),
        "fits": fits, "scores": _scores(paired, ("raw",)), "projection_receipt": coverage,
        "same_day_market_and_outcome_invariance": True,
        "files": {result.name: c.file_sha(result)}, "source_pins": pins, "production_changed": False,
    }, "report_sha"))


@threadpool_limits.wrap(limits=1)
def correct(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(p).resolve()): c.file_sha(p) for p in (__file__, annual.__file__)}
    read, table = flat.production._doc, flat.production._table
    registration = read(store.root / "registration.json", "registration_sha", pins)
    raw_report = read(store.root / "raw-report.json", "report_sha", pins)
    c.require(
        registration["historical_year"] == YEAR
        and raw_report["registration_sha"] == registration["registration_sha"],
        "TURF_CLOSER_CORRECTION_REGISTRATION",
    )
    rows = table(store.root / RAW_TAPE, raw_report["files"][RAW_TAPE], pins)
    with patch.multiple(annual, YEARS=(YEAR,), SUPPORT=("2022", YEAR)):
        manifest, ancestry, _, v13 = annual._ancestry(pins)
        context, history, form, cards = annual._annual_reference(manifest, ancestry, v13, pins)
    expected = annual._year(ancestry["v16"], YEAR)
    pd.testing.assert_frame_equal(
        annual._whole_targets(rows, expected), rows, check_dtype=False, check_exact=True
    )
    canonical = annual._public_roots(pins)[YEAR]
    canonical_root = annual._forecast(flat._join(rows[KEYS], canonical, HEADS))
    source = context[YEAR]
    signed, _, _ = annual._inject(rows, source, history, form, cards, canonical, canonical_root)
    parity = annual._assert_vectors(signed, annual._forecast(expected))
    stages = {}
    quote_probe = base.study.parent.ODDS_PROBES
    altered_source = {**source, "card": source["card"].assign(**quote_probe)}
    altered_cards = cards.assign(**quote_probe)
    for arm in base.ARMS:
        probability = annual._forecast(rows, f"raw_{arm}")
        fixed, detail, _ = annual._inject(rows, source, history, form, cards, canonical, probability)
        perturbed, _, _ = annual._inject(rows, altered_source, history, form, altered_cards, canonical, probability)
        np.testing.assert_array_equal(fixed, perturbed)
        c.require(all(not stage["held_by_race"] for stage in detail.values()), "TURF_CLOSER_CORRECTION_FALLBACK")
        rows = annual._with_predictions(rows, fixed, f"corrected_{arm}")
        stages[arm] = detail
    c.require(np.isfinite(rows.filter(regex="^corrected_").to_numpy()).all(), "TURF_CLOSER_CORRECTION_MISSING")
    saved = store.write_parquet(CORRECTED_TAPE, rows)
    return store.write_json("corrected-report.json", c.seal({
        "registration_sha": registration["registration_sha"],
        "raw_report_sha": raw_report["report_sha"],
        "correction": "Shared signed archived v16 replay; same calendar-specific correction fit for each arm.",
        "signed_v16_fixture_max_error": parity,
        "correction_fits_through": {name: source[name] for name in ("before_v13_fit_through", "v15_fit_through", "v16_fit_through")},
        "correction_stages": stages,
        "price_mutation_bitwise": True,
        "scores": _scores(rows, ("raw", "corrected")),
        "files": {saved.name: c.file_sha(saved)}, "source_pins": pins, "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("raw", "correct"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    options = parser.parse_args()
    result = raw(options.output, options.protocol) if options.command == "raw" else correct(options.output)
    print(result, flush=True)
