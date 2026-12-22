"""Paired 2022 turf pace-pressure fit and archived v16 correction replay."""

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

from . import stable_dirt_frozen_candidate_recheck as signed_base
from . import step23_market_turf_holdout as earlier

base, early = earlier.base, earlier.early
annual, c, flat, train = earlier.annual, earlier.c, earlier.flat, earlier.train
KEYS, HEADS, LABELS = earlier.KEYS, earlier.HEADS, earlier.LABELS
OUT = base.OUT.with_name("turf-pressure-holdout-2022-v1")
PROTOCOL = OUT.with_name("turf-pace-pressure-v1") / "protocol.json"
YEAR, BEGIN, END = earlier.YEAR, earlier.BEGIN, earlier.END
ANCHORS = ("2022-01-01", "2022-07-01")
RAW_TAPE, CORRECTED_TAPE = earlier.RAW_TAPE, earlier.CORRECTED_TAPE


def _mirror_control(store, pins, reference, stamp, held, paired):
    folder = signed_base.OUT / f"fits/{stamp}/control"
    fit_folder = store.root / f"fits/{stamp}/control/control"
    for name, reproduced in (("model-inputs.json", "model-inputs.json"), ("model.txt", "stage-1.txt")):
        original = folder / name
        digest = reference["files"][str(original.relative_to(signed_base.OUT))]
        flat._checked_file(original, digest, pins)
        flat._checked_file(fit_folder / reproduced, digest, pins)
    model, spec = signed_base._models(
        signed_base.OUT,
        {str(path.relative_to(signed_base.OUT)): pins[str(path)] for path in (folder / "model.txt", folder / "model-inputs.json")},
        pins,
    )
    inherited = flat._predict(model, held, spec)
    pd.testing.assert_frame_equal(paired[KEYS], inherited[KEYS], check_exact=True)
    np.testing.assert_array_equal(annual._forecast(paired, "raw_control"), inherited[HEADS].to_numpy(float))
    return {"model_file_identical": True, "input_spec_identical": True, "probabilities_bitwise": True}


def _same_field_target(labels, rows):
    target = flat._join(labels, rows, [name for name in rows if name not in {*KEYS, *LABELS}])
    c.require(
        target.race_id.nunique() == 1552 and len(target) == 20723 and target.place_training_eligible.all(),
        "TURF_PRESSURE_TARGET_CENSUS",
    )
    return target


def _fit_paired(store, pins, windows, training, labels, config, contract, through, reference, features):
    target = _same_field_target(labels, training)
    forecasts, fits, scores = [], {}, {}
    with patch.object(base, "EXTRA", features), patch.object(earlier, "EXTRA", features):
        for rules in windows:
            stamp = rules["anchor"]
            held = base.study._rows_for_fold(target, rules)
            frame, proof = base._save_fold(store, rules, config, contract, training, held, through)
            proof["control_parity"] = _mirror_control(store, pins, reference, stamp, held, frame)
            proof["candidate_feature_use"] = earlier._candidate_feature_use(store, stamp)
            fits[stamp], scores[stamp] = proof, base._score(frame, "raw")
            forecasts.append(frame)
    paired = flat._order(pd.concat(forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(paired[[*KEYS, *LABELS]], labels, check_dtype=False, check_exact=True)
    scores["overall"] = base._score(paired, "raw")
    return paired, fits, scores


def _scores(rows):
    cohorts = {"overall": rows}
    cohorts.update({stamp: rows.loc[rows.training_anchor.eq(stamp)] for stamp in ANCHORS})
    return {
        name: {stage: base._score(cohort, stage) for stage in ("raw", "corrected")}
        for name, cohort in cohorts.items()
    }


@threadpool_limits.wrap(limits=1)
def raw(output):
    from . import turf_pressure_features as projection

    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, projection.__file__, earlier.__file__, base.__file__, signed_base.__file__, PROTOCOL)
    }
    protocol = c.read(PROTOCOL)
    features = tuple(projection.EXTRA)
    c.require(
        len(features) == len(set(features)) == 4
        and protocol["evaluation"] == [BEGIN, END]
        and protocol["refit_anchors"] == list(ANCHORS)
        and protocol["candidate_columns"] == list(features),
        "TURF_PRESSURE_FEATURE_CONTRACT",
    )
    training, labels, config, contract, through = earlier._sources(pins)
    c.require(set(features).isdisjoint(training), "TURF_PRESSURE_OVERLAPPING_FEATURE")
    windows = [train.period(date.fromisoformat(stamp), config) for stamp in ANCHORS]
    reference = flat.production._doc(signed_base.OUT / "report.json", "report_sha", pins)
    registration = c.seal({
        "historical_year": YEAR,
        "period_inclusive_start_exclusive_end": [BEGIN, END],
        "windows": windows,
        "prior_exposure": "2022 is distinct from the preceding 2024/2025 turf refinement. Earlier descriptive market work and a different bounded-start recipe used 2022.",
        "immutable_protocol_sha": pins[str(PROTOCOL)],
        "protocol": protocol,
        "candidate_only_columns": features,
        "control": "Fresh exact small-leaves flat production-style fit at each half, checked against the signed prior 2022 foundation.",
        "price_scope": "Inherited previous-race odds and assigned JRDB reference odds are shared. Same-day actual market odds are excluded from prediction and correction.",
        "correction": "Identical archived 2022 v16 analogue; its late stages estimate using 2021 only.",
        "runtime": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__, "threads": 1},
        "source_pins": pins.copy(),
    }, "registration_sha")
    store.write_json("registration.json", registration)
    enriched, projection_receipt = projection.add_features(training, pins)
    c.require(set(enriched.columns) - set(training.columns) == set(features), "TURF_PRESSURE_UNEXPECTED_PROJECTION_COLUMNS")
    pd.testing.assert_frame_equal(enriched[training.columns], training, check_exact=True)
    c.require(enriched.loc[enriched.track_code.ne(1), list(features)].isna().all().all(), "TURF_PRESSURE_NON_TURF_FEATURE")
    paired, fits, scores = _fit_paired(store, pins, windows, enriched, labels, config, contract, through, reference, features)
    path = store.write_parquet(RAW_TAPE, paired)
    return store.write_json("raw-report.json", c.seal({
        "registration_sha": registration["registration_sha"], "fitted_models": 2 * len(windows),
        "fits": fits, "scores": scores, "projection_receipt": projection_receipt,
        "files": {path.name: c.file_sha(path)}, "same_day_market_and_outcome_invariance": True,
        "source_pins": pins, "production_changed": False,
    }, "report_sha"))


@threadpool_limits.wrap(limits=1)
def correct(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, early.__file__, annual.__file__)
    }
    read, table = flat.production._doc, flat.production._table
    registration = read(store.root / "registration.json", "registration_sha", pins)
    raw = read(store.root / "raw-report.json", "report_sha", pins)
    c.require(
        registration["historical_year"] == YEAR and raw["registration_sha"] == registration["registration_sha"],
        "TURF_PRESSURE_CORRECTION_REGISTRATION",
    )
    rows = table(store.root / RAW_TAPE, raw["files"][RAW_TAPE], pins)
    expected = earlier._label_tape(pins)
    pd.testing.assert_frame_equal(rows[[*KEYS, *LABELS]], expected[[*KEYS, *LABELS]], check_dtype=False, check_exact=True)
    manifest, signed, _, v13 = annual._ancestry(pins)
    context, history, form, cards, parity = early._clock_analogue(manifest, signed, v13, pins)
    canonical = early._earlier_raw(pins)
    witness = annual._forecast(flat._join(rows[KEYS], canonical, HEADS))
    witness, _, _ = annual._inject(rows, context, history, form, cards, canonical, witness)
    parity["prior_2022_v16_public_analogue"] = annual._assert_vectors(
        witness, annual._forecast(expected, f"corrected_{early.PUBLIC}")
    )
    stages = {}
    quote_probe = base.study.parent.ODDS_PROBES
    for arm in base.ARMS:
        probability = annual._forecast(rows, f"raw_{arm}")
        fixed, fallback, _ = annual._inject(rows, context, history, form, cards, canonical, probability)
        perturbed, _, _ = annual._inject(
            rows, {**context, "card": context["card"].assign(**quote_probe)},
            history, form, cards.assign(**quote_probe), canonical, probability,
        )
        np.testing.assert_array_equal(fixed, perturbed)
        c.require(all(not item["held_by_race"] for item in fallback.values()), "TURF_PRESSURE_CORRECTION_FALLBACK")
        rows = annual._with_predictions(rows, fixed, f"corrected_{arm}")
        stages[arm] = fallback
    c.require(np.isfinite(rows.filter(regex="^corrected_").to_numpy()).all(), "TURF_PRESSURE_CORRECTION_MISSING")
    saved = store.write_parquet(CORRECTED_TAPE, rows)
    return store.write_json("corrected-report.json", c.seal({
        "registration_sha": registration["registration_sha"],
        "raw_report_sha": raw["report_sha"],
        "correction": "Shared archived 2022 v16 analogue. Signed annual upstream and 2021-only estimates for the later stages.",
        "fixture_reproduction_max_gap": parity,
        "correction_fits_through": {name: context[name] for name in ("v10_v13_fit_through", "v15_fit_through", "v16_fit_through")},
        "correction_stages": stages,
        "price_mutation_bitwise": True,
        "scores": _scores(rows),
        "files": {saved.name: c.file_sha(saved)},
        "source_pins": pins,
        "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("raw", "correct"))
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    action = {"raw": raw, "correct": correct}[options.command]
    print(action(options.output), flush=True)
