"""Replay one fixed mutually exclusive whole-field exposure expert against v23."""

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

from . import stable_goal_annual_dirt_v23_documented_exposure as gate
from . import stable_goal_annual_dirt_v23_shared_lineage_fit as comparator


exact, reference = comparator.exact, comparator.reference
c, flat, peer, train = exact.c, exact.flat, exact.peer, exact.train
KEYS, LABELS, HEADS = exact.KEYS, exact.LABELS, exact.HEADS
CONTROL, CANDIDATE = ARMS = (comparator.CONTROL, "v23_confirmed_limited_dirt_specialist")


def _register(store):
    with TemporaryDirectory(prefix="v23-exposure-verify-") as scratch:
        context = reference._register(ArtifactStore(Path(scratch).resolve()))
    plan, eligible, _, _, _, _, pins = context
    read, table = flat.production._doc, flat.production._table
    trial = read(store.root / "registration.json", "registration_sha", pins)
    active = read(reference.OUT / "report.json", "report_sha", pins)
    original = read(reference.OUT / "registration.json", "registration_sha", pins)
    protocol = read(reference.OUT / "replay-protocol.json", "protocol_sha", pins)
    c.require(
        trial["source_pins"][str(Path(gate.__file__).resolve())] == c.file_sha(gate.__file__)
        and active["report_sha"] == gate.BASELINE_SHA == trial["archived_baseline_report_sha"]
        and plan["registration_sha"] == original["registration_sha"] == active["registration_sha"]
        and protocol["protocol_sha"] == active["original_replay_protocol_sha"] == trial["signed_v23_specialist_fit_protocol"]
        and list(trial["candidate_specific_holdout"]) == list(exact.physical.CONFIRMATION) and trial["share"] == gate.MIX
        and len(eligible) == trial["matched_runners"] == 21522 and eligible.race_id.nunique() == trial["full_matched_races"] == 1517,
        "DIRT_DOCUMENTED_EXPOSURE_FIT_FROZEN_V23",
    )
    for module in (gate, comparator, comparator.v23):
        path = Path(module.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    frozen = {}
    for name in ("raw.parquet", "corrected.parquet"):
        witness = table(reference.OUT / name, active["files"][name], pins)
        pd.testing.assert_frame_equal(witness[KEYS], eligible, check_exact=True, check_dtype=False)
        mapping = {f"{reference.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS}
        frozen[name] = witness[[*KEYS, *LABELS, *mapping]].rename(columns=mapping)
    gate.assert_structural()
    implementation = c.seal({"registration_sha": trial["registration_sha"], "stock_v23_control_sha": gate.BASELINE_SHA,
        "v23_prespecified_replay_protocol_sha": protocol["protocol_sha"], "frozen_v23_current_models_unchanged": True,
        "prespecified_complementary_only_application": True, "no_new_inputs": True, "source_pins": pins.copy()}, "implementation_sha")
    store.write_json("implementation.json", implementation)
    return implementation, context, frozen, protocol


def _counts(rows, active):
    return {"races": int(rows.loc[active, "race_id"].nunique()), "runners": int(active.sum()),
            "days": int(rows.loc[active, "race_date"].nunique())}


def _fit(store, registered, context, frozen, protocol):
    plan, eligible, schedule, contract, current_spec, comparisons, pins = context
    base, through, learning, target, source = reference._inputs(plan, eligible, schedule, contract, pins)
    store.write_json("projected-sources.json", c.seal({"implementation_sha": registered["implementation_sha"],
        "source_proof": source, "source_pins": pins.copy(), "candidate_scores_read": False}, "projection_sha"))
    predictions, receipts, active_parts = [], {}, []
    feature_names = [*peer.FEATURES, *exact.v20.NEW, *exact.july.AGE]
    for period in reversed(plan["windows"]):
        stamp = period["anchor"]
        fit, components = comparisons[stamp]
        split = train._split(base, "flat", period, schedule, through)
        learned, calibrated = (flat._join(rows, learning, feature_names) for rows in split)
        c.require(len(learned) == fit["train_rows"] and len(calibrated) == fit["calibration_rows"]
                  and learned.race_date.max() == fit["train_last"] and calibrated.race_date.max() == fit["calibration_last"],
                  "DIRT_DOCUMENTED_EXPOSURE_FULL_CONTROL_TRAIN_SCOPE")
        launch_learn, launch_tune = (gate.novice_fields(rows) for rows in (learned, calibrated))
        local_learn, local_tune = (flat._order(rows.loc[filtered]) for rows, filtered in
                                   zip((learned, calibrated), (launch_learn, launch_tune), strict=True))
        c.require(not local_learn.empty and not local_tune.empty, "DIRT_DOCUMENTED_EXPOSURE_FIT_ENOUGH_RACE_HISTORY")
        candidate_source = {"learning": _counts(learned, launch_learn), "calibration": _counts(calibrated, launch_tune)}
        old = reference._models(components)
        direction, direction_sha = comparator._existing_specialist(period, plan, base, learning, through, schedule, fit, protocol, pins)
        target_rows = exact.fitting._rows_for_fold(target, period)
        directional = reference.frozen._gate(target_rows)
        shared_rows = target_rows.loc[directional].reset_index(drop=True)
        specialist = peer._predict(shared_rows, {reference.CANDIDATE: direction})
        v21 = peer._predict(target_rows, {CONTROL: old})
        current = v21[[*KEYS, *LABELS]].assign(**comparator._combined(target_rows, v21, specialist, CONTROL))
        comparator._verified(current, exact.fitting._rows_for_fold(frozen["raw.parquet"], period))
        selected = gate.applies(target_rows)
        c.require(selected.any() and not (selected & directional).any(), "DIRT_DOCUMENTED_EXPOSURE_DISJOINT_EXISTING_GATE")
        forecast_rows = target_rows.loc[selected].reset_index(drop=True)
        model = peer._fit_components(local_learn, local_tune, current_spec, date.fromisoformat(stamp), pins)
        for name, (booster, inputs) in model.items():
            old_tree, old_inputs = old[name]
            c.require(booster.current_iteration() == old_tree.current_iteration()
                      and all(inputs[k] == old_inputs[k] for k in ("numeric", "categorical", "reference_offset")),
                      "DIRT_DOCUMENTED_EXPOSURE_FIT_SAME_RECIPE_AND_COLUMNS")
        alternative = peer._predict(forecast_rows, {CANDIDATE: model})
        shifted = target_rows.assign(**peer.parent.ODDS_PROBES)
        pd.testing.assert_series_equal(selected, gate.applies(shifted), check_exact=True)
        pd.testing.assert_frame_equal(alternative, peer._predict(shifted.loc[selected].reset_index(drop=True), {CANDIDATE: model}), check_exact=True)
        pd.testing.assert_frame_equal(current.loc[selected, KEYS].reset_index(drop=True), alternative[KEYS], check_exact=True, check_dtype=False)
        matrix = current[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
        blend = matrix.copy()
        blend[selected] = (1 - gate.MIX) * matrix[selected] + gate.MIX * alternative[[f"{CANDIDATE}_{h}" for h in HEADS]].to_numpy(float)
        np.testing.assert_array_equal(matrix[~selected], blend[~selected])
        probabilities = current.assign(**{f"{CANDIDATE}_{h}": data for h, data in zip(HEADS, blend.T, strict=True)})
        archives = peer.parent._weights_files(store, stamp, CANDIDATE,
            {role: ([tree], spec) for role, (tree, spec) in model.items()})
        receipt = c.seal({"implementation_sha": registered["implementation_sha"], "exact_v23_original_fit": fit["fit_sha"],
            "fixed_existing_direction_expert_sha": direction_sha, "training_and_calibration_gate": candidate_source,
            "full_forecast_races": int(target_rows.race_id.nunique()), "activated": _counts(target_rows, selected),
            "qualified_but_direction_precedes": _counts(target_rows, gate.novice_fields(target_rows) & directional),
            "training_latest": local_learn.race_date.max(), "calibration_latest": local_tune.race_date.max(),
            "actual_true_fits": len(model), "model_files": archives, "existing_raw_v23_bitwise": True, "quote_invariant": True}, "fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json", receipt)
        receipts[stamp] = receipt["fit_sha"]
        predictions.append(probabilities)
        active_parts.append(current.loc[selected, KEYS])
        print(stamp, "confirmed-exposure expert refits complete", receipt["activated"], flush=True)
    return flat._order(pd.concat(predictions, ignore_index=True)), receipts, flat._order(pd.concat(active_parts, ignore_index=True))


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only):
    store = ArtifactStore(output.resolve())
    implementation, context, frozen, protocol = _register(store)
    if register_only:
        return store.root / "implementation.json"
    plan, eligible, _, _, _, _, pins = context
    raw, receipts, activated = _fit(store, implementation, context, frozen, protocol)
    with patch.object(exact, "ARMS", ARMS), patch.object(exact, "CONTROL", CONTROL):
        after = exact._correct(raw, pins)
    scores, files, differences = {}, {}, {}
    for label, frame in (("raw", raw), ("corrected", after)):
        pd.testing.assert_frame_equal(frame[KEYS], eligible, check_exact=True, check_dtype=False)
        comparator._verified(frame, frozen[f"{label}.parquet"])
        active = frame.race_id.isin(activated.race_id)
        old, new = (frame[[f"{arm}_{h}" for h in HEADS]].to_numpy(float) for arm in ARMS)
        difference = np.abs(new - old)
        outside = float(difference[~active].max())
        c.require(outside <= (0 if label == "raw" else 1e-12), "DIRT_DOCUMENTED_EXPOSURE_NO_EFFECT_OUTSIDE_SCOPE")

        def measure(part):
            return exact.fitting.measure(part, reference=CONTROL, arms=ARMS)

        scores[label] = {"pooled": measure(frame), "activated_only": measure(frame.loc[active]),
            "by_halfyear": {fold["anchor"]: measure(exact.fitting._rows_for_fold(frame, fold)) for fold in plan["windows"]},
            "activated_only_by_halfyear": {fold["anchor"]: measure(exact.fitting._rows_for_fold(frame.loc[active], fold)) for fold in plan["windows"]}}
        latest = frame.race_date.ge("2026-07-01") & active
        differences[label] = {"maximum_inactive_absolute_delta": outside,
            "latest_july_changed_rows": int((difference[latest] > 0).any(axis=1).sum()),
            "latest_july_max_absolute_delta": float(difference[latest].max())}
        filename = f"{label}.parquet"
        files[filename] = c.file_sha(store.write_parquet(filename, frame))
    files["activated-field-keys.parquet"] = c.file_sha(store.write_parquet("activated-field-keys.parquet", activated))
    return store.write_json("report.json", c.seal({"registration_sha": implementation["registration_sha"],
        "implementation_sha": implementation["implementation_sha"], "exact_v23_comparator": gate.BASELINE_SHA,
        "both_raw_and_corrected_v23_control_bitwise": True, "v23_direction_expert_preserved": True,
        "same_day_jra_quote_mutations_bitwise_raw_and_corrected": True, "actual_model_refits": len(receipts)*2,
        "shared_graph_scores": scores, "scope_changes": differences, "received_activated_races": int(activated.race_id.nunique()),
        "all_three_improved_by_stage_and_sample": {label: {subset: max(s[subset]["arms"][CANDIDATE]["delta"].values()) < 0
            for subset in ("pooled", "activated_only")} for label, s in scores.items()},
        "saved_morning_used": False, "production_changed": False, "fit_receipts": receipts, "files": files}, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=gate.OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
