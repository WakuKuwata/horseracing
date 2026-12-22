"""Cross-check the frozen turf start refinement on the signed 2025 vintages."""

from __future__ import annotations

from argparse import ArgumentParser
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
OUT = base.OUT.with_name("turf-start-refinement-2025-v1")
PROTOCOL = OUT.with_name("turf-start-refinement-v1") / "protocol.json"
REFERENCE = OUT.with_name("stable-flat-base-improvement-20261203-v1")
YEAR, BEGIN, END = "2025", "2025-01-01", "2026-01-01"
ANCHORS = ("2025-01-01", "2025-07-01")


def _labels(path):
    return flat._order(pd.read_parquet(
        path, columns=[*KEYS, *LABELS],
        filters=[("race_date", ">=", BEGIN), ("race_date", "<", END)],
    ))


def _mirror_saved_control(store, pins, report, anchor, held, paired):
    variant = report["fits"][anchor]["small_leaves"]
    old_files = [f"models/{anchor}/small_leaves/{name}" for name in ("model.txt", "model-inputs.json")]
    saved_model, saved_spec = (
        flat._checked_file(REFERENCE / name, variant["files"][name], pins)
        for name in old_files
    )
    model = lightgbm.Booster(model_file=str(saved_model))
    spec = c.read(saved_spec)
    witness = flat._predict(model, held, spec)
    pd.testing.assert_frame_equal(witness[KEYS], paired[KEYS], check_exact=True)
    renewed = annual._forecast(paired, "raw_control")
    np.testing.assert_array_equal(witness[list(HEADS)].to_numpy(), renewed)
    folder = store.root / f"fits/{anchor}/control/control"
    return {
        "live_style_archive_control_rerun_bitwise": True,
        "model_file_identical": c.file_sha(saved_model) == c.file_sha(folder / "stage-1.txt"),
        "input_spec_identical": c.file_sha(saved_spec) == c.file_sha(folder / "model-inputs.json"),
        "signed_reference_train_through": variant["trained_through"],
        "signed_reference_calibration_through": variant["calibrated_through"],
        "races": int(paired.race_id.nunique()),
    }


def _compare(rows):
    panels = {"2025_full": rows}
    panels.update({stamp: rows.loc[rows.training_anchor.eq(stamp)] for stamp in ANCHORS})
    return {name: {stage: base._score(block, stage) for stage in ("raw", "corrected")}
            for name, block in panels.items()}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(p).resolve()): c.file_sha(p) for p in (
        __file__, shared.__file__, base.__file__, annual.__file__, train.__file__, PROTOCOL,
    )}
    protocol = c.read(PROTOCOL)
    c.require(
        protocol["secondary_evaluation"]["period"] == [BEGIN, END]
        and protocol["secondary_evaluation"]["anchors"] == list(ANCHORS),
        "TURF_REFINEMENT_2025_PROTOCOL",
    )
    files, config, contract = base._load_source(pins)
    labels = _labels(files["historical_labels"])
    training = pd.read_parquet(files["training_full.parquet"], filters=[("race_date", "<", END)])
    targets = flat._order(training.loc[training.race_date.ge(BEGIN) & training.track_code.eq(1)])
    pd.testing.assert_frame_equal(targets[[*KEYS, "finish_order"]], labels[[*KEYS, "finish_order"]],
                                  check_dtype=False, check_exact=True)
    c.require(labels.race_id.nunique() == 1553 and len(labels) == 20886
              and labels.race_date.str[5:7].nunique() == 12
              and labels.place_training_eligible.all(), "TURF_REFINEMENT_2025_LABEL_CENSUS")
    windows = [train.period(date.fromisoformat(stamp), config) for stamp in ANCHORS]
    signed = flat.production._doc(REFERENCE / "report.json", "report_sha", pins)
    registration = c.seal({
        "source_pins": pins.copy(), "frozen_protocol_sha": pins[str(PROTOCOL)],
        "prior_exposure": "2025 appeared in STEP1 descriptive work; 2023 diagnosed and selected this fixed recipe. The 2025 results are a separate calendar cross-check for the fixed recipe.",
        "exact_scope": "Signed small_leaves raw reference and archived v16 annual graph. July 2026 production artifacts have later corrections and are outside this historical reconstruction.",
        "history_limit": "Revised historic JRDB KYI edition, with no authenticated historical morning publication timestamp. Prior formal SED form retains the D-7 rule.",
        "market_data_in_predictors": False, "mutate_market_and_outcome_in_outputs": True,
        "candidate_only_feature_columns": list(shared.EXTRA), "windows": windows,
        "races": 1553, "runners": 20886, "source_reference_report_sha": signed["report_sha"],
    }, "registration_sha")
    store.write_json("registration.json", registration)

    training = shared._add_features(training, shared._archived_starts(training, pins))
    targets = flat._join(labels, training, [name for name in training if name not in {*KEYS, *LABELS}])
    through = training.race_date.max()
    models, forecasts = {}, []
    with patch.object(base, "EXTRA", shared.EXTRA):
        for rules in windows:
            stamp = rules["anchor"]
            held = base.study._rows_for_fold(targets, rules)
            frame, receipt = base._save_fold(store, rules, config, contract, training, held, through)
            receipt["control_parity"] = _mirror_saved_control(store, pins, signed, stamp, held, frame)
            receipt["candidate_feature_use"] = shared._candidate_feature_use(store, stamp)
            models[stamp] = receipt
            forecasts.append(frame)
    rows = flat._order(pd.concat(forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(rows[[*KEYS, *LABELS]], labels, check_dtype=False, check_exact=True)
    raw_file = store.write_parquet(shared.RAW_TAPE, rows)
    raw_report = c.seal({
        "registration_sha": registration["registration_sha"], "fits": models,
        "scores": {"overall": base._score(rows, "raw"),
                   **{stamp: base._score(part, "raw") for stamp, part in zip(ANCHORS, forecasts, strict=True)}},
        "files": {raw_file.name: c.file_sha(raw_file)}, "same_day_market_and_outcome_invariance": True,
        "source_pins": pins.copy(),
    }, "report_sha")
    store.write_json("raw-report.json", raw_report)

    with patch.object(annual, "YEARS", (YEAR,)):
        manifest, ancestry, _, v13 = annual._ancestry(pins)
        context, history, form, cards = annual._annual_reference(manifest, ancestry, v13, pins)
    expected = annual._year(ancestry["v16"], YEAR)
    pd.testing.assert_frame_equal(annual._whole_targets(rows, expected), rows, check_dtype=False, check_exact=True)
    canonical = annual._public_roots(pins)[YEAR]
    reference_root = annual._forecast(flat._join(rows[KEYS], canonical, HEADS))
    incumbent = context[YEAR]
    prior, _, _ = annual._inject(rows, incumbent, history, form, cards, canonical, reference_root)
    parity = annual._assert_vectors(prior, annual._forecast(expected))
    stages = {}
    for arm in base.ARMS:
        fixed, support, _ = annual._inject(
            rows, incumbent, history, form, cards, canonical, annual._forecast(rows, f"raw_{arm}"),
        )
        c.require(all(not s["held_by_race"] for s in support.values()), "TURF_REFINEMENT_2025_HELD_FIELD")
        rows = annual._with_predictions(rows, fixed, f"corrected_{arm}")
        stages[arm] = support
    file = store.write_parquet(shared.CORRECTED_TAPE, rows)
    c.require(np.isfinite(rows.filter(regex="^corrected_").to_numpy()).all(), "TURF_REFINEMENT_2025_NO_PREDICTION")
    return store.write_json("corrected-report.json", c.seal({
        "registration_sha": registration["registration_sha"], "raw_report_sha": raw_report["report_sha"],
        "correction_fits_through": {name: incumbent[name] for name in ("before_v13_fit_through", "v15_fit_through", "v16_fit_through")},
        "signed_v16_fixture_max_error": parity, "correction_stages": stages,
        "scores": _compare(rows), "source_pins": pins, "races": 1553, "runners": 20886,
        "files": {file.name: c.file_sha(file)}, "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
