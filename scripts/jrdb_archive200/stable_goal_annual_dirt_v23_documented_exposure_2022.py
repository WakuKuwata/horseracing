"""Confirm the fixed v23 exposure expert on a separate complete official year."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v23_distance_transition_2022 as witness
from . import stable_goal_annual_dirt_v23_documented_exposure as gate


baseline, frozen, latest = witness.baseline, witness.frozen, witness.latest
c, flat, peer, fitting = witness.c, witness.flat, witness.peer, witness.fitting
KEYS, LABELS, HEADS = witness.KEYS, witness.LABELS, witness.HEADS
CONTROL, CANDIDATE = ARMS = (witness.CONTROL, "v23_confirmed_limited_dirt_specialist")
OUT = gate.OUT.with_name("stable-goal-annual-dirt-v23-documented-exposure-2022-20261205-v1")
LATEST_SHA = "0d80f6fe38d0f996ce9efbebac95eb0e13bf24c0d73cdf01234515b8f1cb2960"


def _register(store):
    with TemporaryDirectory(prefix="v23-exposure-2022-") as scratch:
        context = baseline._register(ArtifactStore(Path(scratch).resolve()))
    original, train, hold, _, _, _, _, spec, _, _, _, pins = context
    read = flat.production._doc
    recipe = read(gate.OUT / "registration.json", "registration_sha", pins)
    result = read(gate.OUT / "report.json", "report_sha", pins)
    c.require(result["report_sha"] == LATEST_SHA and result["registration_sha"] == recipe["registration_sha"]
              and recipe["source_pins"][str(Path(gate.__file__).resolve())] == c.file_sha(gate.__file__)
              and recipe["share"] == gate.MIX and not recipe["new_predictor_columns"]
              and original["adoption_comparison_period"] == ["2022-01-01", "2023-01-01"]
              and hold.race_id.nunique() == 1612 and len(hold) == 22650,
              "DIRT_EXPOSURE_2022_FIXED_PRIOR_AND_COMPLETE_SCOPE")
    for m in (baseline, witness, gate):
        path = Path(m.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    experts, tapes = witness._witness(original, spec, pins)
    for tape in tapes.values():
        pd.testing.assert_frame_equal(tape[[*KEYS, *LABELS]], hold[[*KEYS, *LABELS]], check_dtype=False, check_exact=True)
    gate.assert_structural()
    plan = c.seal({
        "fixed_exposure_registration_sha": recipe["registration_sha"], "prior_full_latest_report_sha": LATEST_SHA,
        "fixed_source_rule": recipe["training_rule"], "fixed_application_rule": recipe["scoring_rule"], "share": gate.MIX,
        "independent_for_this_candidate_only": "The 2022 calendar was used for other experiments. The specialist recipe was fixed using 2024 source-only coverage before any candidate score, and is unchanged from the separate 2025–26 annual confirmation.",
        "calendar": original["adoption_comparison_period"], "whole_fields": original["frozen_whole_field_keys"],
        "official_census": original["full_calendar_roster_census"], "actual_halfyear_fits": original["actual_halfyear_refits"],
        "current_v23_2022_witness_sha": witness.WITNESS_SHA,
        "current_v23_2022_legacy_graph": original["frozen_annual_graph_sha_and_vintage_parity"],
        "learning_scope": {"first": train.race_date.min(), "last_available": train.race_date.max()},
        "metrics": recipe["primary_losses"], "compute_pooled_calendar_and_predeclared_activated_cases": True,
        "same_day_odds_as_predictors": False, "saved_morning_used": False,
        "no_candidate_2022_scores_before_registration": True, "source_pins": pins.copy(),
    }, "registration_sha")
    store.write_json("registration.json", plan)
    return plan, context, experts, tapes


def _scope(rows, mask):
    return {"races": int(rows.loc[mask,"race_id"].nunique()), "runners": int(mask.sum())}


def _fit(store, plan, context, experts, tapes):
    _, learning, hold, roles, clock, venues, schedule, spec, _, pooled, _, pins = context
    training, target = (frozen._project(rows, roles, clock, venues) for rows in (learning, hold))
    raw, receipts, activation = [], {}, []
    for period in plan["actual_halfyear_fits"]:
        stamp = period["anchor"]
        learn, tune = frozen.parent.train._split(training, "flat", period, schedule, learning.race_date.max())
        c.require(learn.race_date.max() < tune.race_date.max() <= period["results_through"], "DIRT_EXPOSURE_2022_CHRONOLOGY")
        masks = tuple(gate.novice_fields(rows) for rows in (learn, tune))
        local_learn, local_tune = (flat._order(rows.loc[mask]) for rows, mask in zip((learn, tune), masks, strict=True))
        rows = fitting._rows_for_fold(target, period)
        with patch.object(witness, "ARMS", (CONTROL,)):
            current = witness._predict(rows, {CONTROL: latest._models(pooled[stamp])}, latest._models(experts[stamp]))
        witness._parity(current, fitting._rows_for_fold(tapes["raw.parquet"], period))
        flags = gate.applies(rows)
        c.require(bool(flags.any()) and not (flags & frozen._gate(rows)).any(), "DIRT_EXPOSURE_2022_COMPLEMENTARY_GATE")
        local_cards = flat._order(rows.loc[flags])
        trained = peer._fit_components(local_learn, local_tune, spec, date.fromisoformat(stamp), pins)
        specialist = peer._predict(local_cards, {CANDIDATE: trained})
        odds = rows.assign(**peer.parent.ODDS_PROBES)
        pd.testing.assert_series_equal(flags, gate.applies(odds), check_exact=True)
        pd.testing.assert_frame_equal(specialist, peer._predict(flat._order(odds.loc[flags]), {CANDIDATE: trained}), check_exact=True)
        pd.testing.assert_frame_equal(current.loc[flags, KEYS].reset_index(drop=True), specialist[KEYS], check_exact=True, check_dtype=False)
        stock = current[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
        mixed = stock.copy()
        mixed[flags] = (1 - gate.MIX)*stock[flags] + gate.MIX*specialist[[f"{CANDIDATE}_{h}" for h in HEADS]].to_numpy(float)
        np.testing.assert_array_equal(mixed[~flags], stock[~flags])
        raw.append(current.assign(**{f"{CANDIDATE}_{h}": vals for h, vals in zip(HEADS, mixed.T, strict=True)}))
        activation.append(current.loc[flags, KEYS])
        model_files = peer.parent._weights_files(store, stamp, CANDIDATE,
            {role: ([tree], metadata) for role, (tree, metadata) in trained.items()})
        receipt = c.seal({"registration_sha": plan["registration_sha"], "model_files": model_files,
            "two_real_candidate_fits": len(trained) == 2, "raw_v23_and_quote_mutation_bitwise": True,
            "learn_latest": local_learn.race_date.max(), "calibration_latest": local_tune.race_date.max(),
            "learning": _scope(learn,masks[0]), "calibration": _scope(tune,masks[1]), "heldout_active": _scope(rows,flags)}, "fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json", receipt)
        receipts[stamp] = receipt["fit_sha"]
        print(stamp, "confirmed-exposure 2022 candidate fit", receipt["heldout_active"], flush=True)
    return flat._order(pd.concat(raw,ignore_index=True)), flat._order(pd.concat(activation,ignore_index=True)), receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only):
    store = ArtifactStore(output.resolve())
    plan, context, experts, tapes = _register(store)
    if register_only:
        return store.root / "registration.json"
    raw, active, receipts = _fit(store, plan, context, experts, tapes)
    with patch.object(witness, "ARMS", ARMS):
        after = witness._correct(raw, context[8])
    scores, reports, parity, promotion = {}, {}, {}, {}
    for name, rows in (("raw.parquet", raw), ("corrected.parquet", after)):
        witness._parity(rows, tapes[name])
        selected = rows.race_id.isin(active.race_id)
        old, improved = (rows[[f"{arm}_{head}" for head in HEADS]].to_numpy(float) for arm in ARMS)
        outside = float(np.abs(old[~selected]-improved[~selected]).max())
        c.require(outside <= (0 if name == "raw.parquet" else 1e-12), "DIRT_EXPOSURE_2022_INACTIVE_SCOPE")
        parity[name] = outside
        reports[name] = c.file_sha(store.write_parquet(name, rows))

        def score(data):
            return fitting.measure(data, reference=CONTROL, arms=ARMS)

        scores[name] = {"all_2022": score(rows), "activated_only_2022": score(rows.loc[selected]),
            "by_halfyear": {p["anchor"]: score(fitting._rows_for_fold(rows, p)) for p in plan["actual_halfyear_fits"]},
            "activated_by_halfyear": {p["anchor"]: score(fitting._rows_for_fold(rows.loc[selected], p)) for p in plan["actual_halfyear_fits"]}}
        promotion[name] = {subset: max(scores[name][subset]["arms"][CANDIDATE]["delta"].values())<0
                           for subset in ("all_2022","activated_only_2022")}
    reports["activated-field-keys.parquet"] = c.file_sha(store.write_parquet("activated-field-keys.parquet", active))
    return store.write_json("report.json", c.seal({"registration_sha": plan["registration_sha"], "matching_v23_2022_witness_sha": witness.WITNESS_SHA,
        "original_latest_fixed_result_sha": LATEST_SHA, "actual_model_fits": 2*len(receipts), "total_2022_races": int(raw.race_id.nunique()),
        "activated_races": int(active.race_id.nunique()), "v23_bitwise_raw_and_corrected": True,
        "same_day_quotes_mutation_unchanged": True, "maximum_inactive_differences": parity, "all_three_pooled_and_active": promotion,
        "scores": scores, "files": reports, "fit_receipts": receipts, "saved_morning_used": False, "production_changed": False}, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
