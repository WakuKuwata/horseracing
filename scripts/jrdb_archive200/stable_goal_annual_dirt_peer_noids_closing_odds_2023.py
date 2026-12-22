"""Test the incremental signal of earlier closing quotes in the dirt peer model."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import odds_ablation as odds
from . import stable_flat_walkforward_retrain as clocks
from . import stable_goal_annual_dirt_peer_noids_short_core_2023 as known_core

reference = known_core.reference
c, flat, parent = reference.c, reference.flat, reference.parent
peer, fitting, protocol = reference.peer, reference.fitting, reference.protocol
KEYS, LABELS, HEADS = reference.KEYS, reference.LABELS, reference.HEADS
CONTROL, CANDIDATE = reference.CANDIDATE, "peer_noids_without_previous_closing_quotes"
ARMS = (CONTROL, CANDIDATE)
OUT = reference.OUT.with_name(
    "stable-goal-annual-dirt-peer-noids-closing-odds-20261205-v1"
)


def _quote_columns(groups):
    return [
        f"{name}_{stat}"
        for group in groups
        for name in odds.PAST_GROUPS[group]
        for stat in ("last", "mean3")
    ]


REMOVED = _quote_columns(("final", "movement"))
KEPT_MORNING = _quote_columns(("morning",))


def _inputs(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            reference,
            known_core,
            peer,
            fitting,
            odds,
            clocks,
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
        old["report_sha"] == known_core.REFERENCE_SHA
        and old["registration_sha"] == prior["registration_sha"]
        and old["same_day_jra_odds_mutation_bitwise"]
        and not old["saved_morning_used"],
        "DIRT_CLOSING_ODDS_FROZEN_CONTROL_LINEAGE",
    )
    history = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    name = "training_full.parquet"
    all_rows = table(fitting.OUT / name, history["files"][name], pins)
    training = flat._order(all_rows.loc[all_rows.race_date.lt(protocol.STOP)])
    graph, graph_plan, signed, weights = protocol._graph_sources(pins)
    c.require(
        graph["report_sha"] == prior["signed_2023_graph_sha"],
        "DIRT_CLOSING_ODDS_GRAPH_LINEAGE",
    )
    baseline_tapes = {}
    for name in ("raw", "corrected"):
        path = f"{name}.parquet"
        baseline_tapes[name] = table(reference.OUT / path, old["files"][path], pins)
        pd.testing.assert_frame_equal(
            baseline_tapes[name][[*KEYS, *LABELS]],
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
    foundation = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])[
        "flat"
    ]
    control = {
        **foundation,
        "numeric": [*foundation["numeric"], *peer.FEATURES],
        "categorical": [
            x
            for x in foundation["categorical"]
            if x not in reference.prior.connection.CONNECTIONS
        ],
    }
    spec = {**control, "numeric": [x for x in control["numeric"] if x not in REMOVED]}
    source_coverage = (
        training.loc[training.race_date.lt(protocol.START), odds.GROUPS["H"]]
        .notna()
        .sum()
        .astype(int)
    )
    c.require(
        odds.MIN_LAG_DAYS == 7
        and len(REMOVED) == 8
        and set(REMOVED + KEPT_MORNING) == set(odds.GROUPS["H"])
        and set(control["numeric"]) - set(spec["numeric"]) == set(REMOVED)
        and set(KEPT_MORNING + odds.GROUPS["K"] + clocks.CLOCK) <= set(spec["numeric"])
        and set(odds.GROUPS["W"] + odds.GROUPS["P"]).isdisjoint(control["numeric"])
        and source_coverage.gt(0).all(),
        "DIRT_CLOSING_ODDS_ONLY_PRIOR_CLOSING_DERIVATIVES_REMOVED",
    )
    windows = [parent.train.period(date(2023, m, 1), config) for m in (1, 7)]
    c.require(windows == prior["chronological_folds"], "DIRT_CLOSING_ODDS_SAME_FOLDS")
    known = known_core._model_files(old, windows, control, pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    manifest = read(teacher.with_name("manifest.json"), "release_sha", pins)
    protocol._file(teacher.parent, teacher.name, manifest["files"][teacher.name], pins)
    plan = c.seal(
        {
            "hypothesis": "Do previous closing odds add information to the verified peer model when early historical market quotes, real JRDB form and reference odds already enter?",
            "fixed_removed_learned_columns": REMOVED,
            "fixed_retained_historical_early_quote_columns": KEPT_MORNING,
            "fixed_retained_reference_odds_columns": odds.GROUPS["K"],
            "fixed_retained_clock_columns": clocks.CLOCK,
            "provenance": "Archived JRDB SED reads final_win_odds, final_place_odds_low, odds10_win, odds10_place. The closing fields and closing-minus-morning fields use race-normalized log shares, previous race/rolling three and D−7 availability. Only direct or derived closing inputs leave. Historical 10:00-only input and non-market past clock features remain.",
            "confirmed_pre_2023_nonmissing_runner_features": source_coverage.to_dict(),
            "closest_prior_studies": "Old stable_accuracy_search removed an entire past_ prefix and the earlier turf specialist altered market subsets. Dirt reference-offset-only removed current KYI reference inputs. No identical fixed-v19 prior closing-only test located.",
            "frozen_full_year": [protocol.START, protocol.STOP],
            "2023_reuse": "Exact same signed field as other historical model tests. No score from this closing-only ablation used to choose the year or columns.",
            "frozen_control_report_sha": known_core.REFERENCE_SHA,
            "frozen_control_fit_receipts": old["fit_receipts"],
            "frozen_correction_graph_sha": graph["report_sha"],
            "halfyear_folds": windows,
            "holdout_keys": sorted(signed.race_id.unique()),
            "saved_morning_used": False,
            "same_day_jra_odds_in_prediction": False,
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
        baseline_tapes,
        pins,
    )


def _fit(store, plan, training, held, config, spec, known, old_raw, pins):
    training, held = peer._project_verified(training), peer._project_verified(held)
    parts, receipts = [], {}
    control_columns = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    for bounds in plan["halfyear_folds"]:
        stamp = bounds["anchor"]
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        fixed, models = known[stamp]
        control = {
            role: (lgb.Booster(model_file=str(path)), data)
            for role, (path, data) in models.items()
        }
        candidate = peer._fit_components(
            learn, tune, spec, date.fromisoformat(stamp), pins
        )
        c.require(
            learn.race_date.max() == fixed["training_last"]
            and tune.race_date.max() == fixed["calibration_last"]
            and all(
                model.num_trees() == control[role][0].num_trees()
                and data["reference_offset"]
                == control[role][1]["reference_offset"]
                == 0.65
                and data["cat_maps"] == control[role][1]["cat_maps"]
                for role, (model, data) in candidate.items()
            ),
            "DIRT_CLOSING_ODDS_MATCHED_CONTROL_TRAINING",
        )
        rows = fitting._rows_for_fold(held, bounds)
        arms = {CONTROL: control, CANDIDATE: candidate}
        pred = peer._predict(rows, arms)
        pd.testing.assert_frame_equal(
            pred[control_columns],
            fitting._rows_for_fold(old_raw, bounds)[control_columns],
            check_exact=True,
            check_dtype=False,
        )
        pd.testing.assert_frame_equal(
            pred,
            peer._predict(rows.assign(**parent.ODDS_PROBES), arms),
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            peer._predict(rows, {CANDIDATE: candidate}),
            peer._predict(
                rows.assign(**dict.fromkeys(REMOVED, 99.9)), {CANDIDATE: candidate}
            ),
            check_exact=True,
        )
        files = parent._weights_files(
            store,
            stamp,
            CANDIDATE,
            {role: ([model], data) for role, (model, data) in candidate.items()},
        )
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "window": bounds,
                "same_control_fit_sha": fixed["fit_sha"],
                "training_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "actual_candidate_fits": len(candidate),
                "files": files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        parts.append(pred)
        print(stamp, "two prior-closing-quote-free trees refit", flush=True)
    return flat._order(pd.concat(parts, ignore_index=True)), receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan,
        train,
        held,
        signed,
        graph_plan,
        weights,
        config,
        spec,
        known,
        baseline_tapes,
        pins,
    ) = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(
        store, plan, train, held, config, spec, known, baseline_tapes["raw"], pins
    )
    with patch.object(reference, "ARMS", ARMS):
        corrected, parity = reference._correct(raw, signed, graph_plan, weights, pins)
    expected = [*KEYS, *LABELS, *[f"{CONTROL}_{h}" for h in HEADS]]
    pd.testing.assert_frame_equal(
        corrected[expected],
        baseline_tapes["corrected"][expected],
        check_dtype=False,
        check_exact=True,
    )
    tapes = {
        label: store.write_parquet(f"{label}.parquet", rows)
        for label, rows in (("raw", raw), ("corrected", corrected))
    }
    scores = {
        label: fitting.measure(rows, reference=CONTROL, arms=ARMS)
        for label, rows in (("raw", raw), ("corrected", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "frozen_control_sha": known_core.REFERENCE_SHA,
                "prior_closing_odds_ablation_all_three_improved": all(
                    max(stage["arms"][CANDIDATE]["delta"].values()) < 0
                    for stage in scores.values()
                ),
                "scores": scores,
                "fixed_removed_learned_columns": REMOVED,
                "fixed_retained_historical_early_quote_columns": KEPT_MORNING,
                "actual_candidate_refits": sum(
                    record["actual_candidate_fits"] for record in fits.values()
                ),
                "frozen_control_raw_and_complete_correction_bitwise": True,
                "same_day_jra_odds_mutation_bitwise": True,
                "prior_closing_odds_candidate_mutation_bitwise": True,
                "matched_correction_stage_max_gap": parity,
                "saved_morning_used": False,
                "production_changed": False,
                "fit_receipts": {
                    stamp: value["fit_sha"] for stamp, value in fits.items()
                },
                "files": {p.name: c.file_sha(p) for p in tapes.values()},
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
