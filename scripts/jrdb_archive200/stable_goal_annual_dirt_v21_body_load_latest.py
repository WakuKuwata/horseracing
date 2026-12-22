"""Confirm one fixed dirt body-mass candidate against v21 on the latest full year."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_latest_reservoir as reservoir
from . import stable_goal_annual_dirt_latest_stock as stock
from . import stable_goal_annual_dirt_v21_body_load as physical
from . import stable_goal_dirt_new_ukc_age_july as july


OUT = physical.OUT.with_name("stable-goal-annual-dirt-v21-body-load-latest-20261205-v1")
KEYS, LABELS, HEADS = reservoir.KEYS, reservoir.LABELS, reservoir.HEADS
graph, c, flat = reservoir.graph, reservoir.c, reservoir.flat
peer, train = july.peer, july.train
v20, fitting = july.incumbent, peer.fitting
CONTROL, CHALLENGER = ARMS = ("current_v21", "v21_plus_fixed_sed_mass_load")
RESERVOIR_SHA = "caf3db48e19c4e0f37ae136410ff99f41dcd99705030a5d36cbd0970d49421c2"
STOCK_SHA = "998909cc4b6e4a5365bd9f40a2c7864a5e7e729d4e0f6608e95edce7eef9add1"


def _register(store):
    read, table = flat.production._doc, flat.production._table
    pins = reservoir.sources.code_pins(Path(__file__))
    for mod in (physical, reservoir, stock, july, v20, v20.trial, july.ukc, peer, train):
        path = Path(mod.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    definition = read(physical.OUT / "physical-preregistration.json", "registration_sha", pins)
    reserved = read(reservoir.OUT / "report.json", "report_sha", pins)
    certified = read(stock.OUT / "report.json", "report_sha", pins)
    model = read(july.OUT / "report.json", "report_sha", pins)
    model_plan = read(july.OUT / "registration.json", "registration_sha", pins)
    c.require(
        definition["source_pins"][str(Path(physical.__file__).resolve())]
        == pins[str(Path(physical.__file__).resolve())]
        and definition["fixed_features"] == list(physical.FEATURES)
        and definition["candidate_holdout_interval_end_exclusive"] == list(physical.CONFIRMATION)
        and reserved["report_sha"] == RESERVOIR_SHA
        and tuple(reserved["locked_interval_end_exclusive"]) == physical.CONFIRMATION
        and reserved["matched_complete_fields"]["races"] == 1517
        and reserved["matched_complete_fields"]["runners"] == 21522
        and certified["report_sha"] == STOCK_SHA
        and certified["full_bitwise_equality"]
        and certified["certified_reserved_fields"] == 1517
        and model["report_sha"] == physical.BASELINE_JULY_SHA
        and model["registration_sha"] == model_plan["registration_sha"]
        and not any((definition["fits_or_candidate_scores"], reserved["candidate_scores_calculated_or_read"],
                     certified["new_candidate_scores_or_predictions"])),
        "DIRT_BODY_LATEST_FIXED_INPUTS",
    )
    anchor_names = tuple(sorted(reserved["semesters"]))
    schedule = train.policy()
    windows = [train.period(date.fromisoformat(anchor), schedule) for anchor in anchor_names]
    c.require(windows == [reserved["semesters"][anchor]["bounds"] for anchor in anchor_names],
              "DIRT_BODY_LATEST_FIXED_ANCHORS")
    foundation = train._contracts(pins, flat_recipe=schedule["flat_recipe"])["flat"]
    control = {
        **foundation,
        "numeric": [*foundation["numeric"], *peer.FEATURES, *v20.NEW, *july.AGE],
        "categorical": [name for name in foundation["categorical"] if name not in v20.trial.ROLES],
    }
    variant = {**control, "numeric": [*control["numeric"], *physical.FEATURES]}
    c.require(control["numeric"] + control["categorical"] == model_plan["predictor_order"]
              and set(variant["numeric"] + variant["categorical"]).isdisjoint(peer.parent.ODDS_PROBES),
              "DIRT_BODY_LATEST_EXACT_V21_PREDICTOR_ORDER")
    name = "immutable-matched-evaluation-keys.parquet"
    eligible = table(reservoir.OUT / name, reserved["files"][name], pins)
    for artifact, digest in model["files"].items():
        flat._checked_file(july.OUT / artifact, digest, pins)
    plan = c.seal({
        "research_only": True,
        "fixed_before_new_candidate_predictions_or_scores": True,
        "control_release": physical.BASELINE,
        "control_july_tree_reference_sha": model["report_sha"],
        "control_model_features": control["numeric"] + control["categorical"],
        "candidate_added_only": list(physical.FEATURES),
        "unchanged_training": "Two v21 components with unchanged peer/connection/UKC predictors, anchor training and calibration, reference offset, data eligibility, 50:50 objectives, parameters and exclusions",
        "feature_definition_sha": definition["registration_sha"],
        "frozen_temporal_holdout": list(physical.CONFIRMATION),
        "prior_use": "Candidate-specific confirmation, not globally unseen outcomes. 2024 physical coverage only. Earlier settled dates can enter later folds' time-valid learning.",
        "frozen_cohort_sha": reserved["files"][name],
        "source_population_and_matched": {key: reserved[key] for key in ("official_population", "matched_complete_fields")},
        "annual_correction_roster_and_provenance_sha": reserved["report_sha"],
        "annual_correction_numerical_witness_sha": certified["report_sha"],
        "configured_halfyear_folds": windows,
        "raw_comparison": "Matched dated v21 root refits, exact July control model bytes required",
        "served_comparison": "Shared dated fixed v4–v7 specialist terms and v8–v13 correction replay on full annual stock rosters; unchanged rows outside frozen match; v14–v16 dirt passthrough. This is historical reconstruction, archived inputs are not original morning captures.",
        "gate": "All three official proper losses decrease at raw and corrected paired stages. Report paired day bootstrap and sensitivity by semester and year before promotion discussion.",
        "today_jra_odds_used_by_predictors": False,
        "saved_morning_used": False,
        "source_pins": pins.copy(),
    }, "registration_sha")
    store.write_json("registration.json", plan)
    return plan, pins, eligible, schedule, foundation, control, variant


def _inputs(plan, eligible, foundation, schedule, pins):
    targets, official, _, _ = reservoir.official_scope(pins)
    pd.testing.assert_frame_equal(targets[KEYS], eligible, check_exact=True, check_dtype=False)
    c.require(official.race_id.nunique() == 1646 and len(targets) == 21522, "DIRT_BODY_LATEST_TRUE_POPULATION")
    windows = plan["configured_halfyear_folds"]
    base, through, _ = v20.v19.incumbent._training_rows(windows[-1], foundation, pins)
    # UKC dates and D−7 physical history are resolved once on these archived cards.
    train_cards = flat._order(pd.concat([frame for rules in windows for frame in train._split(base, "flat", rules, schedule, through)],
                                       ignore_index=True).drop_duplicates(KEYS))
    last = date.fromisoformat(targets.race_date.max()) - timedelta(days=physical.LAG_DAYS)
    first = date.fromisoformat(train_cards.race_date.min()) - timedelta(days=physical.WINDOW_DAYS)
    archive, sources = physical.archive_history(first, last)
    connection, connection_sources = v20._fit_history({"results_through": last.isoformat()}, pins)

    def features(rows):
        complete = v20.trial.project(peer._project_verified(rows), connection)
        aged, _, births = july.ukc._attach_archival(complete, pins)
        return physical.project(aged, archive), dict(births)

    enriched_train, training_births = features(train_cards)
    enriched_target, target_births = features(targets)
    c.require(all(enriched_target[name].nunique() > 1 for name in physical.FEATURES), "DIRT_BODY_LATEST_NONTRIVIAL")
    witnesses = {
        "historical_formal_sources": sources, "historical_connection_sources": connection_sources,
        "training_ukc_counts": training_births, "target_ukc_counts": target_births,
        "target_feature_coverage": {name: int(enriched_target[name].notna().sum()) for name in physical.FEATURES},
    }
    return base, through, enriched_train, enriched_target, witnesses


def _fit(store, plan, pins, eligible, schedule, base_contract, control, variant):
    base, through, training, target, source_proof = _inputs(plan, eligible, base_contract, schedule, pins)
    join_features = [*peer.FEATURES, *v20.NEW, *july.AGE, *physical.FEATURES]
    store.write_json("source-projection.json", c.seal({
        "registration_sha": plan["registration_sha"], "source_proof": source_proof,
        "predictor_sources": pins.copy(), "candidate_scores_computed": False,
    }, "sources_sha"))
    results, receipts = [], {}
    # Verify the signed production July control before fitting any candidate.
    for rules in reversed(plan["configured_halfyear_folds"]):
        stamp = rules["anchor"]
        anchor = date.fromisoformat(stamp)
        split = train._split(base, "flat", rules, schedule, through)
        learn, tune = (flat._join(rows, training, join_features) for rows in split)
        models = {CONTROL: peer._fit_components(learn, tune, control, anchor, pins)}
        if stamp == "2026-07-01":
            for role, (tree, inputs) in models[CONTROL].items():
                c.require(tree.model_to_string().encode() == (july.OUT / role / "model.txt").read_bytes()
                          and canonical_json(inputs) + b"\n" == (july.OUT / role / "model-inputs.json").read_bytes(),
                          f"DIRT_BODY_LATEST_EXACT_V21_JULY_TREES: {role}")
        models[CHALLENGER] = peer._fit_components(learn, tune, variant, anchor, pins)
        for role, (model, inputs) in models[CHALLENGER].items():
            incumbent, spec = models[CONTROL][role]
            c.require(incumbent.num_trees() == model.num_trees()
                      and inputs["numeric"] == [*spec["numeric"], *physical.FEATURES]
                      and all(spec[k] == inputs[k] for k in ("categorical", "cat_maps", "reference_offset")),
                      "DIRT_BODY_LATEST_IDENTICAL_COMPONENT_CONTRACT")
        cards = fitting._rows_for_fold(target, rules)
        scores = peer._predict(cards, models)
        pd.testing.assert_frame_equal(scores, peer._predict(cards.assign(**peer.parent.ODDS_PROBES), models), check_exact=True)
        results.append(scores)
        files = {arm: peer.parent._weights_files(store, stamp, arm, {
            role: ([booster], schema) for role, (booster, schema) in components.items()
        }) for arm, components in models.items()}
        receipts[stamp] = c.seal({
            "registration_sha": plan["registration_sha"], "train_last": learn.race_date.max(),
            "calibration_last": tune.race_date.max(), "train_rows": len(learn), "calibration_rows": len(tune),
            "heldout_races": int(cards.race_id.nunique()), "files": files,
            "four_actual_component_tree_fits": True, "mutated_odds_bitwise_equal": True,
        }, "fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json", receipts[stamp])
        print(f"{stamp} matched v21/candidate refits complete, {cards.race_id.nunique()} fields", flush=True)
    return flat._order(pd.concat(results, ignore_index=True)), receipts


def _correct(raw, pins):
    roots, context, witness, _ = reservoir.archived_stock(pins)
    baseline_global, _ = reservoir.archived_global(roots, pins)
    opponent, formal, _ = reservoir._prior_inputs(pins)
    parts = []
    for year, initial in roots.items():
        reference = witness.loc[witness.race_date.str.startswith(year)].reset_index(drop=True)
        common = raw.loc[raw.race_date.str.startswith(year)]
        verified = reference.merge(common[[*KEYS, *LABELS]], on=[*KEYS, *LABELS], validate="one_to_one")
        pd.testing.assert_frame_equal(verified[[*KEYS, *LABELS]], common[[*KEYS, *LABELS]].reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
        original_values = baseline_global[year]["data"][HEADS].to_numpy(float)
        panel = reservoir.StockPanel(initial, initial[HEADS].to_numpy(float))
        weights = stock.load_coefficients(int(year), pins=pins)
        with patch.object(graph.dirt.parents, "_panel", stock._panel):
            parity = graph.apply(panel, context, opponent, formal, weights)
            for stage, family in (("v12", "baseline"), ("v13", "candidate")):
                np.testing.assert_array_equal(parity[stage], reference[[f"{family}_{head}" for head in HEADS]])
            forecast = initial[KEYS].merge(common, on=KEYS, how="left", validate="one_to_one")
            selected = forecast[f"{CONTROL}_{HEADS[0]}"].notna().to_numpy()
            scored = forecast.loc[selected, [*KEYS, *LABELS]].copy()
            for arm in ARMS:
                new = original_values.copy()
                new[selected] = forecast.loc[selected, [f"{arm}_{name}" for name in HEADS]].to_numpy(float)
                adjusted = graph.replace_global(panel, context, original_values, new)
                stages = graph.apply(adjusted, context, opponent, formal, weights)
                odds = graph.apply(adjusted, context.assign(**peer.parent.ODDS_PROBES), opponent, formal, weights)
                for stage in stages:
                    np.testing.assert_array_equal(stages[stage], odds[stage])
                scored[[f"{arm}_{head}" for head in HEADS]] = stages["v13"][selected]
        parts.append(scored)
    return flat._order(pd.concat(parts, ignore_index=True))


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only):
    store = ArtifactStore(output.resolve())
    registered = _register(store)
    if register_only:
        return store.root / "registration.json"
    plan, pins, eligible, _, _, _, _ = registered
    raw, receipts = _fit(store, *registered)
    after = _correct(raw, pins)
    for frame in (raw, after):
        pd.testing.assert_frame_equal(frame[KEYS], eligible, check_exact=True, check_dtype=False)
    files, results = {}, {}
    for label, frame in (("raw", raw), ("corrected", after)):
        file = store.write_parquet(f"{label}.parquet", frame)
        files[file.name] = c.file_sha(file)
        results[label] = {
            "pooled": fitting.measure(frame, reference=CONTROL, arms=ARMS),
            "semesters": {rules["anchor"]: fitting.measure(fitting._rows_for_fold(frame, rules), reference=CONTROL, arms=ARMS)
                          for rules in plan["configured_halfyear_folds"]},
            "by_calendar_year": {year: fitting.measure(rows, reference=CONTROL, arms=ARMS)
                                 for year, rows in frame.groupby(frame.race_date.str[:4])},
        }
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "scores": results, "files": files,
        "degrees_of_candidate_search": 1,
        "actual_trainings": 4 * len(receipts), "v21_july_weight_parity": True,
        "archived_stock_v12_v13_bitwise_each_year": True, "same_day_jra_odds_mutation_bitwise_raw_and_corrected": True,
        "production_changed": False, "saved_morning_used": False,
        "raw_and_corrected_all_three_improve": all(max(results[stage]["pooled"]["arms"][CHALLENGER]["delta"].values()) < 0 for stage in results),
        "fit_receipts": {stamp: receipt["fit_sha"] for stamp, receipt in receipts.items()},
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
