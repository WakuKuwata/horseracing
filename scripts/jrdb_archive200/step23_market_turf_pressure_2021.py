"""Blind 2021 calendar check for the frozen turf pressure predictors."""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_interactions_archive_replay as old_backbone
from . import stable_turf_transport_locked_replay as official
from . import step23_market_turf_holdout as shared

base, annual, c, flat, train = shared.base, shared.annual, shared.c, shared.flat, shared.train
KEYS, HEADS, LABELS = shared.KEYS, shared.HEADS, shared.LABELS
YEAR, BEGIN, END = "2021", "2021-01-01", "2022-01-01"
ANCHORS = ("2021-01-01", "2021-07-01")
OUT = base.OUT.with_name("turf-pressure-holdout-2021-v1")


def _label_tape(training, pins):
    report = flat.production._doc(official.OUT / "report.json", "report_sha", pins)
    path = flat._checked_file(official.OUT / "predictions.parquet", report["predictions_sha"], pins)
    historical_labels = pd.read_parquet(
        path, columns=[*KEYS, *official.LABELS],
        filters=[("race_date", ">=", BEGIN), ("race_date", "<", END)],
    )
    target = flat._order(training.loc[training.race_date.ge(BEGIN) & training.track_code.eq(1)])
    labels = flat._join(historical_labels, target, ["finish_order"])[[*KEYS, *LABELS]]
    pd.testing.assert_frame_equal(labels[KEYS], target[KEYS], check_dtype=False, check_exact=True)
    pd.testing.assert_series_equal(labels.finish_order, target.finish_order, check_dtype=False, check_exact=True)
    c.require(labels.race_id.nunique() == 1527 and len(labels) == 20752
              and labels.race_date.str[5:7].nunique() == 12
              and labels.place_training_eligible.all()
              and labels.groupby("race_id").win.sum().eq(1).all()
              and labels.groupby("race_id").place.sum().isin((2, 3)).all(),
              "TURF_PRESSURE_2021_OFFICIAL_LABEL_CENSUS")
    return labels


def _score(rows, stages):
    panels = {"overall": rows}
    panels.update({stamp: rows.loc[rows.training_anchor.eq(stamp)] for stamp in ANCHORS})
    return {name: {stage: base._score(block, stage) for stage in stages}
            for name, block in panels.items()}


@threadpool_limits.wrap(limits=1)
def raw(output, protocol):
    from . import turf_pressure_features as pressure

    store = ArtifactStore(output.resolve())
    files_to_pin = [__file__, base.__file__, shared.__file__, train.__file__, pressure.__file__, protocol]
    pins = {str(Path(path).resolve()): c.file_sha(path) for path in files_to_pin}
    files, config, contract = base._load_source(pins)
    training = flat._order(pd.read_parquet(files["training_full.parquet"], filters=[("race_date", "<", END)]))
    labels = _label_tape(training, pins)
    windows = [train.period(date.fromisoformat(stamp), config) for stamp in ANCHORS]
    c.require(set(pressure.EXTRA).isdisjoint(contract["numeric"]), "TURF_PRESSURE_2021_DUPLICATE_COLUMN")
    registration = c.seal({
        "fixed_feature_protocol_sha": pins[str(protocol.resolve())], "source_pins": pins.copy(),
        "evaluation_window": [BEGIN, END], "windows": windows, "races": 1527, "runners": 20752,
        "scope": "2021 independent calendar. The feature recipe was specified outside 2021 before scoring. Earlier retroactive model studies used this year.",
        "control": "Fresh paired exact flat small-leaves-v1 Jan/Jul recipe; there is no prior signed same-spec 2021 model for bitwise parity.",
        "candidate_features": list(pressure.EXTRA),
        "time_scope": "Same D-8 model label embargo and lagged SED in both arms. Historical revised archives do not certify the live pre-race edition.",
        "metrics": ["winner_nll", "top2_brier", "official_place_brier"],
        "historical_v14": "Supplementary common reconstruction. No signed 2021 v14 or v16 served-probability witness.",
        "same_day_actual_win_place_in_predictors": False,
    }, "registration_sha")
    store.write_json("registration.json", registration)
    training, feature_receipt = pressure.add_features(training, pins)
    targets = flat._join(labels, training, [name for name in training if name not in {*KEYS, *LABELS}])
    through = training.race_date.max()
    models, forecasts = {}, []
    with patch.object(base, "EXTRA", pressure.EXTRA), patch.object(shared, "EXTRA", pressure.EXTRA):
        for rules in windows:
            stamp = rules["anchor"]
            held = base.study._rows_for_fold(targets, rules)
            frame, proof = base._save_fold(store, rules, config, contract, training, held, through)
            proof["candidate_feature_use"] = shared._candidate_feature_use(store, stamp)
            models[stamp] = proof
            forecasts.append(frame)
    rows = flat._order(pd.concat(forecasts, ignore_index=True))
    pd.testing.assert_frame_equal(rows[[*KEYS, *LABELS]], labels, check_dtype=False, check_exact=True)
    path = store.write_parquet(shared.RAW_TAPE, rows)
    return store.write_json("raw-report.json", c.seal({
        "registration_sha": registration["registration_sha"], "fits": models,
        "scores": _score(rows, ("raw",)), "feature_projection": feature_receipt,
        "score_feature_coverage": {name: int(targets[name].notna().sum()) for name in pressure.EXTRA},
        "same_day_actual_market_and_target_label_mutation_bitwise": True,
        "files": {path.name: c.file_sha(path)}, "source_pins": pins,
        "production_changed": False,
    }, "report_sha"))


def _reference_root(pins):
    directory = old_backbone.ARCHIVE
    report = flat.production._doc(directory / "report.json", "report_sha", pins)
    prediction, training = (f"{YEAR}/global/predictions.parquet", f"{YEAR}/training.json")
    proof = c.read(flat._checked_file(directory / training, report["outputs"][training], pins))["global"]
    raw = flat.production._table(directory / prediction, report["outputs"][prediction], pins)
    names = old_backbone.w.rank.PREDICTIONS
    c.require(
        old_backbone.c._hash(raw[list(names)].to_numpy()) == proof["prediction_values_sha256"]
        and str(proof["training_last_day"]) < "2020" and proof["calibration_year"] == 2020,
        "TURF_PRESSURE_2021_REFERENCE_ROOT_ATTESTATION",
    )
    return flat._order(raw.rename(columns=dict(zip(names, HEADS, strict=True))))


def _context(pins):
    earlier, history, _ = annual.chronology._anchors(pins)
    past, past_card, past_design = earlier["2020"]
    reference, card, design = earlier[YEAR]
    c.require((date.fromisoformat(str(reference.days.min())) - date.fromisoformat(str(past.days.max()))).days
              >= annual.matchup.LAG, "TURF_PRESSURE_2021_CORRECTION_DATE")
    clock = annual.matchup.residual._fit(past, past_design, annual.v10.RECIPE["penalty"])
    before = annual.chronology.turf.replay._incumbent(past, past_design, clock)
    fit_design, _ = annual.matchup._window_features(before, past_card, history)
    spec = annual.previous.RECIPE
    matchup = annual.matchup.residual._fit(before, fit_design[spec["family"]], spec["penalty"])
    native = annual.p.forecast.dirt.t.HISTORY
    cards = pd.read_parquet(
        flat._checked_file(native, pins[str(native)], pins),
        columns=[*KEYS, *annual.v15.CONNECTIONS, "track_code"],
        filters=[("track_code", "=", 1), ("race_date", ">=", BEGIN), ("race_date", "<", END)],
    )
    return reference, card, design, cards, clock, matchup, history, str(past.days.max())


@threadpool_limits.wrap(limits=1)
def correct(output):
    store = ArtifactStore(output.resolve())
    files_to_pin = (__file__, annual.__file__, old_backbone.__file__, annual.chronology.__file__)
    pins = {str(Path(path).resolve()): c.file_sha(path) for path in files_to_pin}
    read, table = flat.production._doc, flat.production._table
    reg = read(store.root / "registration.json", "registration_sha", pins)
    proof = read(store.root / "raw-report.json", "report_sha", pins)
    c.require(proof["registration_sha"] == reg["registration_sha"], "TURF_PRESSURE_2021_RAW_REGISTRATION")
    rows = table(store.root / shared.RAW_TAPE, proof["files"][shared.RAW_TAPE], pins)
    reference, card, design, cards, clock, matchup, history, through = _context(pins)
    root = flat._join(rows[KEYS], _reference_root(pins), HEADS)
    pd.testing.assert_frame_equal(rows[[*KEYS, *LABELS]], reference.rows[[*KEYS, *LABELS]],
                                  check_dtype=False, check_exact=True)
    mixture = annual.specialist.WEIGHT
    canonical = annual._forecast(root)
    signed_v7 = annual._forecast(reference.rows)
    reference.check((signed_v7 - (1 - mixture) * canonical) / mixture)
    receipts = {}
    for arm in base.ARMS:
        injected = signed_v7 + (1 - mixture) * (annual._forecast(rows, f"raw_{arm}") - canonical)
        reference.check(injected)
        panel = annual.p.Panel(annual._with_predictions(reference.rows, injected))
        p10, p13 = annual._v13_projection(panel, card, design, clock, matchup, history)
        fixed, fallback, changed = annual._v14_with_cards(rows, cards, p10, p13)
        quoted = base.study.parent.ODDS_PROBES
        q10, q13 = annual._v13_projection(panel, card.assign(**quoted), design, clock, matchup, history)
        mutated, changed_fallback, changed_count = annual._v14_with_cards(rows, cards.assign(**quoted), q10, q13)
        np.testing.assert_array_equal(p10, q10)
        np.testing.assert_array_equal(p13, q13)
        np.testing.assert_array_equal(annual._forecast(fixed), annual._forecast(mutated))
        c.require(not fallback and not changed_fallback and changed == changed_count and changed > 0,
                  "TURF_PRESSURE_2021_CORRECTION_FALLBACK")
        pd.testing.assert_frame_equal(rows[KEYS], fixed[KEYS], check_dtype=False, check_exact=True)
        rows = annual._with_predictions(rows, annual._forecast(fixed), f"corrected_{arm}")
        receipts[arm] = {"v14_changed_races": changed, "fallback_races": 0}
    path = store.write_parquet(shared.CORRECTED_TAPE, rows)
    return store.write_json("v14-analogue-report.json", c.seal({
        "registration_sha": reg["registration_sha"], "raw_report_sha": proof["report_sha"],
        "method": "Identical v10/v13 formulas fitted on 2020-only signed forecasts and history. Inject both raw roots into the signed 2021 v7 parent and apply the shared v14 formula. v15/v16 were not replayed, no signed served 2021 v14 witness.",
        "correction_labels_through": through, "correction": receipts,
        "same_day_actual_quote_mutation_bitwise": True,
        "scores": _score(rows, ("raw", "corrected")), "files": {path.name: c.file_sha(path)},
        "source_pins": pins, "production_changed": False,
    }, "report_sha"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("raw", "correct"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    if args.command == "raw" and args.protocol is None:
        parser.error("--protocol is required for the 2021 frozen raw comparison")
    result = raw(args.output, args.protocol) if args.command == "raw" else correct(args.output)
    print(result, flush=True)
