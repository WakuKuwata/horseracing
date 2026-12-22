"""Compare expanding and fixed 36-month core training with the same calibration."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connection_peer_2023 as reference

c, flat, parent = reference.c, reference.flat, reference.parent
peer, fitting, protocol = reference.peer, reference.fitting, reference.protocol
KEYS, LABELS, HEADS = reference.KEYS, reference.LABELS, reference.HEADS
CONTROL, CANDIDATE = reference.CANDIDATE, "peer_noids_36_month_core"
ARMS = (CONTROL, CANDIDATE)
OUT = reference.OUT.with_name(
    "stable-goal-annual-dirt-peer-noids-short-core-2023-20261205-v1"
)
REFERENCE_SHA = "29185a78457147677195710e7f815b50c603d9f4cf69163781da921eb3bbfa23"
MONTHS = 36


def _split_core(learn, tune, bounds):
    cut = (
        (pd.Timestamp(bounds["calibration_from"]) - pd.DateOffset(months=MONTHS))
        .date()
        .isoformat()
    )
    short = flat._order(learn.loc[learn.race_date.ge(cut)])
    c.require(
        learn.race_date.min()
        < cut
        <= short.race_date.min()
        < short.race_date.max()
        == learn.race_date.max()
        < tune.race_date.min()
        and len(short) < len(learn),
        "DIRT_SHORT_CORE_STRICT_START_AND_COMMON_END",
    )
    return cut, short


def _model_files(old, windows, spec, pins):
    result = {}
    for bounds in windows:
        stamp = bounds["anchor"]
        receipt = flat.production._doc(
            reference.OUT / "fits" / stamp / "receipt.json", "fit_sha", pins
        )
        c.require(
            receipt["fit_sha"] == old["fit_receipts"][stamp]
            and receipt["registration_sha"] == old["registration_sha"]
            and receipt["period"] == bounds
            and receipt["actual_model_fits"] == 4,
            "DIRT_SHORT_CORE_FROZEN_CONTROL_FIT",
        )
        checked = {
            Path(name): protocol._file(reference.OUT, name, digest, pins)
            for name, digest in receipt["files"][CONTROL].items()
        }
        pairs = {}
        for role in parent.adopted.COMPONENTS:
            paths = {
                name.name: path
                for name, path in checked.items()
                if name.parent.name == role
            }
            metadata = c.read(paths["model-inputs.json"])
            c.require(
                {key: metadata[key] for key in ("numeric", "categorical")}
                == {key: spec[key] for key in ("numeric", "categorical")}
                and metadata["reference_offset"] == 0.65,
                "DIRT_SHORT_CORE_SAME_SCHEMA_AS_CONTROL",
            )
            pairs[role] = (paths["stage-1.txt"], metadata)
        result[stamp] = (receipt, pairs)
    return result


def _inputs(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            reference,
            peer,
            fitting,
            protocol,
            protocol.correction,
            protocol.correction_source,
            parent.train,
            parent.margin,
            parent.adopted,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    old = read(reference.OUT / "report.json", "report_sha", pins)
    prior = read(reference.OUT / "registration.json", "registration_sha", pins)
    c.require(
        old["report_sha"] == REFERENCE_SHA
        and old["registration_sha"] == prior["registration_sha"]
        and old["same_day_jra_odds_mutation_bitwise"]
        and old["dropped_connection_ids_mutation_bitwise"]
        and not old["saved_morning_used"]
        and prior["fixed_change"] == list(reference.prior.connection.CONNECTIONS),
        "DIRT_SHORT_CORE_CONTROL_LINEAGE",
    )
    old_raw, old_corrected = (
        table(reference.OUT / name, old["files"][name], pins)
        for name in ("raw.parquet", "corrected.parquet")
    )
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    filename = "training_full.parquet"
    rows = table(fitting.OUT / filename, source["files"][filename], pins)
    training = flat._order(rows.loc[rows.race_date.lt(protocol.STOP)])
    graph, graph_plan, signed, weights = protocol._graph_sources(pins)
    c.require(
        graph["report_sha"] == prior["signed_2023_graph_sha"],
        "DIRT_SHORT_CORE_SAME_CORRECTION_GRAPH",
    )
    for tape in (old_raw, old_corrected):
        pd.testing.assert_frame_equal(
            tape[[*KEYS, *LABELS]],
            signed[[*KEYS, *LABELS]],
            check_exact=True,
            check_dtype=False,
        )
    held = flat._join(
        signed[[*KEYS, *LABELS]],
        training.loc[training.track_code.eq(2)],
        [x for x in training if x not in {*KEYS, *LABELS}],
    )
    config = parent.train.policy()
    base = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    spec = {
        **base,
        "numeric": [*base["numeric"], *peer.FEATURES],
        "categorical": [
            x
            for x in base["categorical"]
            if x not in reference.prior.connection.CONNECTIONS
        ],
    }
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    manifest = read(teacher.with_name("manifest.json"), "release_sha", pins)
    protocol._file(teacher.parent, teacher.name, manifest["files"][teacher.name], pins)
    windows = [parent.train.period(date(2023, month, 1), config) for month in (1, 7)]
    c.require(
        windows == prior["chronological_folds"], "DIRT_SHORT_CORE_FIXED_FOLD_AGES"
    )
    known = _model_files(old, windows, spec, pins)
    spans = {}
    for bounds in windows:
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        start, short = _split_core(learn, tune, bounds)
        stamp = bounds["anchor"]
        receipt, _ = known[stamp]
        c.require(
            learn.race_date.max() == receipt["training_last"]
            and tune.race_date.max() == receipt["calibration_last"],
            "DIRT_SHORT_CORE_CONTROL_HISTORY_END",
        )
        spans[stamp] = {
            "fixed_core_floor": start,
            "actual_core_first": short.race_date.min(),
            "actual_expanding_first": learn.race_date.min(),
            "core_last_both": short.race_date.max(),
            "calibration_first_both": tune.race_date.min(),
            "calibration_last_both": tune.race_date.max(),
            "short_core_runners": len(short),
            "expanding_core_runners": len(learn),
            "calibration_runners": len(tune),
        }
    plan = c.seal(
        {
            "fixed_hypothesis": "Eras from 2016 onward may dilute the modern fit. Hold the recalibration data and training policy constant, and use precisely 36 calendar months before each calibration boundary for rank-model training.",
            "fixed_calendar": [protocol.START, protocol.STOP],
            "novel_candidate_before_scores": "2023 was used in other research and to establish the same fixed no-ID comparator. Its outcomes were not used to choose 36 months or any settings of this hypothesis. No duration search is performed.",
            "months_in_training_candidate": MONTHS,
            "months_in_calibration_both": config["calibration_months"],
            "paired_training_spans": spans,
            "windows": windows,
            "frozen_current_report_sha": REFERENCE_SHA,
            "frozen_current_fit_receipts": old["fit_receipts"],
            "frozen_correction_graph_sha": graph["report_sha"],
            "field_roster": sorted(signed.race_id.unique()),
            "same_day_jra_odds_in_prediction": False,
            "saved_morning_scored": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        training,
        held,
        signed,
        graph_plan,
        weights,
        config,
        spec,
        known,
        old_raw,
        old_corrected,
        pins,
    )


def _fit(store, plan, training, held, config, spec, known, old_raw, pins):
    training, held = peer._project_verified(training), peer._project_verified(held)
    forecasts, reports = [], {}
    control_columns = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    for bounds in plan["windows"]:
        stamp = bounds["anchor"]
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        cut, short = _split_core(learn, tune, bounds)
        c.require(
            cut == plan["paired_training_spans"][stamp]["fixed_core_floor"],
            "DIRT_SHORT_CORE_FLOOR_CHANGED",
        )
        tune = flat._order(tune)
        reference_fit, links = known[stamp]
        control = {
            role: (lgb.Booster(model_file=str(path)), metadata)
            for role, (path, metadata) in links.items()
        }
        candidate = peer._fit_components(
            short, tune, spec, date.fromisoformat(stamp), pins
        )
        c.require(
            all(
                model.num_trees() == control[role][0].num_trees()
                and metadata["reference_offset"]
                == control[role][1]["reference_offset"]
                == 0.65
                for role, (model, metadata) in candidate.items()
            ),
            "DIRT_SHORT_CORE_PAIRED_MODEL_PARAMETERS",
        )
        rows = fitting._rows_for_fold(held, bounds)
        models = {CONTROL: control, CANDIDATE: candidate}
        pred = peer._predict(rows, models)
        actual = fitting._rows_for_fold(old_raw, bounds)
        pd.testing.assert_frame_equal(
            pred[control_columns],
            actual[control_columns],
            check_dtype=False,
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            pred,
            peer._predict(rows.assign(**parent.ODDS_PROBES), models),
            check_exact=True,
        )
        files = parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {
                role: ([model], metadata)
                for role, (model, metadata) in candidate.items()
            },
        )
        reports[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fixed_full_core_fit_sha": reference_fit["fit_sha"],
                "chronology": plan["paired_training_spans"][stamp],
                "actual_candidate_fits": len(candidate),
                "candidate_model_files": files,
                "frozen_control_raw_bitwise": True,
                "same_day_jra_odds_mutation_bitwise": True,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", reports[stamp])
        forecasts.append(pred)
        print(stamp, "two short-core trees refit", flush=True)
    return flat._order(pd.concat(forecasts, ignore_index=True)), reports


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan,
        training,
        held,
        signed,
        graph_plan,
        weights,
        config,
        spec,
        known,
        old_raw,
        old_corrected,
        pins,
    ) = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(store, plan, training, held, config, spec, known, old_raw, pins)
    with patch.object(reference, "ARMS", ARMS):
        corrected, parity = reference._correct(raw, signed, graph_plan, weights, pins)
    expected = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    pd.testing.assert_frame_equal(
        corrected[expected],
        old_corrected[expected],
        check_dtype=False,
        check_exact=True,
    )
    tapes = {
        name: store.write_parquet(f"{name}.parquet", tape)
        for name, tape in (("raw", raw), ("corrected", corrected))
    }
    scores = {
        name: fitting.measure(tape, reference=CONTROL, arms=ARMS)
        for name, tape in (("raw", raw), ("corrected", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "fixed_full_core_model_sha": REFERENCE_SHA,
                "fixed_36_month_core_all_three_improved": all(
                    max(item["arms"][CANDIDATE]["delta"].values()) < 0
                    for item in scores.values()
                ),
                "scores": scores,
                "actual_candidate_refits": sum(
                    x["actual_candidate_fits"] for x in fits.values()
                ),
                "same_day_jra_odds_mutation_bitwise": True,
                "matched_baseline_bitwise_before_and_after": True,
                "correction_stage_reference_max_gap": parity,
                "saved_morning_used": False,
                "production_changed": False,
                "fit_receipts": {
                    stamp: item["fit_sha"] for stamp, item in fits.items()
                },
                "files": {path.name: c.file_sha(path) for path in tapes.values()},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
