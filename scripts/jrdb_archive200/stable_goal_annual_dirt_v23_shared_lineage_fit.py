"""Fit a single fixed role-sharing pedigree candidate against exact dated v23."""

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

from . import stable_goal_annual_dirt_v21_turn_specialist_latest_replay as v23
from . import stable_goal_annual_dirt_v23_shared_lineage as lineage


exact, reference = lineage.archive, lineage.reference
c, flat, peer, train = exact.c, exact.flat, exact.peer, exact.train
KEYS, LABELS, HEADS = exact.KEYS, exact.LABELS, exact.HEADS
CONTROL, CANDIDATE = ARMS = ("current_v23", "v23_shared_lineage")
PREREG = "64c06bd441c3e1731570ae98a7bd44dc62ce3c02bb4ddec88889ab3394e0a38c"
JULY = "2026-07-01"


def _prepare(store):
    read, table = flat.production._doc, flat.production._table
    with TemporaryDirectory(prefix="v23-lineage-reader-") as scratch:
        context = reference._register(ArtifactStore(Path(scratch).resolve()))
    plan, eligible, policy, base, spec, comparisons, pins = context
    prereg = read(store.root / "registration.json", "registration_sha", pins)
    proof = read(reference.OUT / "report.json", "report_sha", pins)
    original = read(reference.OUT / "registration.json", "registration_sha", pins)
    protocol = read(reference.OUT / "replay-protocol.json", "protocol_sha", pins)
    c.require(
        prereg["registration_sha"] == PREREG and proof["report_sha"] == lineage.BASELINE_SHA
        and plan["registration_sha"] == original["registration_sha"] == proof["registration_sha"]
        and proof["original_replay_protocol_sha"] == protocol["protocol_sha"]
        and prereg["source_pins"][str(Path(lineage.__file__).resolve())] == c.file_sha(lineage.__file__)
        and len(eligible) == 21522 and eligible.race_id.nunique() == 1517
        and list(prereg["representation"]["replace_only_categorical"]) == list(lineage.ROLES),
        "DIRT_LINEAGE_FIT_EXACT_PRECOMMITTED_V23",
    )
    for mod in (lineage, v23):
        code = Path(mod.__file__).resolve()
        pins[str(code)] = c.file_sha(code)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    witnesses = {}
    for name in ("raw.parquet", "corrected.parquet"):
        frozen = table(reference.OUT / name, proof["files"][name], pins)
        pd.testing.assert_frame_equal(eligible, frozen[KEYS], check_exact=True, check_dtype=False)
        mapping = {f"{reference.CANDIDATE}_{head}": f"{CONTROL}_{head}" for head in HEADS}
        witnesses[name] = frozen[[*KEYS, *LABELS, *mapping]].rename(columns=mapping)
    lineage.assert_structural()
    implementation = c.seal({
        "design_registration_sha": PREREG,
        "archived_v23_recipe_registration_sha": plan["registration_sha"],
        "archived_v23_graph_report_sha": proof["report_sha"],
        "archived_v23_specialists_preregistered_before_holdout_replay": protocol["protocol_sha"],
        "changed_only_v21_always_on_dirt_root_components": True,
        "actual_paired_fits_planned": 6,
        "same_dirt_direction_expert_models_and_full_field_gate": True,
        "source_pins": pins.copy(),
    }, "implementation_sha")
    store.write_json("implementation.json", implementation)
    return implementation, context, witnesses, protocol


def _existing_specialist(window, plan, base, learning, through, schedule, fit, protocol, pins):
    read = flat.production._doc
    stamp = window["anchor"]
    if stamp == JULY:
        local_learn, local_tune, counts = reference._bands(base, through, learning, schedule, window, fit)
        independent = read(reference.OUT / stamp / "split-proof.json", "split_sha", pins)
        c.require(independent["split_sha"] == protocol["independent_july_split_sha"]
                  and independent["gated_input"] == counts, "DIRT_LINEAGE_FIT_V23_SAME_JULY_GATE")
        models, package = v23._july_models(plan, v23._gate_key_receipts(local_learn, local_tune), protocol["july_fit_sha"], pins)
        return models[reference.CANDIDATE], package["report_sha"]
    record = read(reference.OUT / stamp / "fit-receipt.json", "fit_sha", pins)
    c.require(record["fit_sha"] == protocol["earlier_fit_shas"][stamp]
              and record["retained_v21_control_fit"] == fit["fit_sha"]
              and record["registration_sha"] == plan["registration_sha"], "DIRT_LINEAGE_FIT_V23_DATED_SPECIALIST")
    files = record["specialist_weights"][reference.CANDIDATE]
    bundles = {}
    for role in peer.parent.adopted.COMPONENTS:
        root = f"fits/{stamp}/{reference.CANDIDATE}/{role}"
        raw = [flat._checked_file(reference.OUT / f"{root}/{name}", files[f"{root}/{name}"], pins)
               for name in ("stage-1.txt", "model-inputs.json")]
        bundles[role] = (raw[0], c.read(raw[1]))
    return reference._models(bundles), record["fit_sha"]


def _verified(frame, witness):
    columns = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    pd.testing.assert_frame_equal(frame[columns], witness[columns], check_exact=True, check_dtype=False)


def _combined(cards, rooted, specialist_rows, arm):
    gate = reference.frozen._gate(cards).to_numpy(bool)
    c.require(gate.any(), "DIRT_LINEAGE_FIT_SHARED_SPECIALIST_NONEMPTY")
    pd.testing.assert_frame_equal(cards.loc[gate, KEYS].reset_index(drop=True), specialist_rows[KEYS],
                                  check_exact=True, check_dtype=False)
    roots = rooted[[f"{arm}_{head}" for head in HEADS]].to_numpy(float)
    selected = specialist_rows[[f"{reference.CANDIDATE}_{head}" for head in HEADS]].to_numpy(float)
    result = roots.copy()
    share = reference.frozen.SHARE
    result[gate] = (1 - share) * roots[gate] + share * selected
    np.testing.assert_array_equal(result[~gate], roots[~gate])
    return {f"{arm}_{head}": value for head, value in zip(HEADS, result.T, strict=True)}


def _fit(store, seal, context, witnesses, protocol):
    plan, eligible, schedule, contract, current_spec, comparisons, pins = context
    base, through, learning, target, source = reference._inputs(plan, eligible, schedule, contract, pins)
    store.write_json("projected-sources.json", c.seal({"implementation_sha": seal["implementation_sha"],
        "bound_source": source, "signed_sources": pins.copy(), "candidate_scores_read": False}, "sources_sha"))
    generated, receipts = [], {}
    fit_added = [*peer.FEATURES, *exact.v20.NEW, *exact.july.AGE]
    for window in reversed(plan["windows"]):
        stamp = window["anchor"]
        day = date.fromisoformat(stamp)
        proof, reference_components = comparisons[stamp]
        train_input, calibrate_input = train._split(base, "flat", window, schedule, through)
        learn = flat._join(train_input, learning, fit_added)
        tune = flat._join(calibrate_input, learning, fit_added)
        c.require(len(learn) == proof["train_rows"] and len(tune) == proof["calibration_rows"]
                  and learn.race_date.max() == proof["train_last"] and tune.race_date.max() == proof["calibration_last"],
                  "DIRT_LINEAGE_FIT_EXACT_V21_TRAINING_ROWS")
        old = reference._models(reference_components)
        specialist, specialist_sha = _existing_specialist(window, plan, base, learning, through, schedule, proof, protocol, pins)
        cards = exact.fitting._rows_for_fold(target, window)
        selected = cards.loc[reference.frozen._gate(cards)].reset_index(drop=True)
        shared = peer._predict(selected, {reference.CANDIDATE: specialist})
        root = peer._predict(cards, {CONTROL: old})
        current = root[[*KEYS, *LABELS]].assign(**_combined(cards, root, shared, CONTROL))
        expected = exact.fitting._rows_for_fold(witnesses["raw.parquet"], window)
        _verified(current, expected)
        visible, counts = lineage.vocabulary(learn)
        frozen_hash = c.digest({code: int(counts[code]) for code in visible})
        modified = lineage.schema(current_spec, visible)
        arm = peer._fit_components(lineage.project(learn, visible), lineage.project(tune, visible), modified, day, pins)
        for role, (booster, settings) in arm.items():
            parent, before = old[role]
            c.require(booster.current_iteration() == parent.current_iteration()
                      and settings["numeric"] == [*before["numeric"], *lineage.column_names(visible)]
                      and settings["categorical"] == [key for key in before["categorical"] if key not in lineage.ROLES]
                      and all(settings["cat_maps"][key] == before["cat_maps"][key] for key in settings["categorical"])
                      and settings["reference_offset"] == before["reference_offset"], "DIRT_LINEAGE_FIT_ONLY_REPRESENTATION_DIFFERS")
        changed = lineage.project(cards, visible)
        new_root = peer._predict(changed, {CANDIDATE: arm})
        corrupted = cards.assign(**peer.parent.ODDS_PROBES)
        pd.testing.assert_frame_equal(new_root, peer._predict(lineage.project(corrupted, visible), {CANDIDATE: arm}), check_exact=True)
        changed_specialist = peer._predict(corrupted.loc[reference.frozen._gate(corrupted)].reset_index(drop=True), {reference.CANDIDATE: specialist})
        pd.testing.assert_frame_equal(shared, changed_specialist, check_exact=True)
        combined = current.assign(**_combined(cards, new_root, shared, CANDIDATE))
        files = peer.parent._weights_files(store, stamp, CANDIDATE,
            {role: ([booster], settings) for role, (booster, settings) in arm.items()})
        receipt = c.seal({"implementation_sha": seal["implementation_sha"], "exact_v21_base_fit_sha": proof["fit_sha"],
            "frozen_v23_specialist": specialist_sha, "visible_lineage_codes": list(visible), "learn_distinct_horses_support_sha": frozen_hash,
            "vocabulary_learn_by": learn.race_date.max(), "calibration_by": tune.race_date.max(), "train_rows": len(learn), "calibrate_rows": len(tune),
            "target_races": int(cards.race_id.nunique()), "direction_gated_races": int(selected.race_id.nunique()),
            "target_supported_lineages": {name: int(changed[other].eq(0).sum()) for name, other in zip(lineage.ROLES, lineage.UNRECOGNIZED, strict=True)},
            "actual_candidate_refits": len(arm), "v23_raw_reference_bitwise": True, "same_day_quote_mutation_bitwise": True,
            "model_files": files}, "fit_sha")
        store.write_json(f"{stamp}/fit-receipt.json", receipt)
        receipts[stamp] = receipt["fit_sha"]
        generated.append(combined)
        print(stamp, "lineage root refit with unchanged v23 specialist complete", flush=True)
    return flat._order(pd.concat(generated, ignore_index=True)), receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only):
    store = ArtifactStore(output.resolve())
    implementation, context, witnesses, protocol = _prepare(store)
    if register_only:
        return store.root / "implementation.json"
    plan, eligible, _, _, _, _, pins = context
    raw, receipts = _fit(store, implementation, context, witnesses, protocol)
    with patch.object(exact, "ARMS", ARMS), patch.object(exact, "CONTROL", CONTROL):
        corrected = exact._correct(raw, pins)
    results, files, last_progress = {}, {}, {}
    for stage, frame in (("raw", raw), ("corrected", corrected)):
        pd.testing.assert_frame_equal(frame[KEYS], eligible, check_exact=True, check_dtype=False)
        _verified(frame, witnesses[f"{stage}.parquet"])
        filename = f"{stage}.parquet"
        files[filename] = c.file_sha(store.write_parquet(filename, frame))

        def measure(part):
            return exact.fitting.measure(part, reference=CONTROL, arms=ARMS)

        results[stage] = {"pooled": measure(frame),
            "by_halfyear": {period["anchor"]: measure(exact.fitting._rows_for_fold(frame, period)) for period in plan["windows"]},
            "by_calendar_year": {year: measure(rows) for year, rows in frame.groupby(frame.race_date.str[:4])}}
        july = exact.fitting._rows_for_fold(frame, plan["windows"][-1])
        change = np.abs(july[[f"{CANDIDATE}_{h}" for h in HEADS]].to_numpy() - july[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy())
        active = (change != 0).any(axis=1)
        last_progress[stage] = {"changed_races": int(july.loc[active,"race_id"].nunique()),
            "changed_runners": int(active.sum()), "max_abs_change": float(change.max())}
    return store.write_json("report.json", c.seal({
        "registration_sha": PREREG, "implementation_sha": implementation["implementation_sha"],
        "comparison_v23_report_sha": lineage.BASELINE_SHA, "v23_raw_and_corrected_bitwise": True,
        "actual_candidate_refits": 2 * len(receipts), "fixed_same_v23_specialists_and_gate": True,
        "same_day_quote_mutations_bitwise_raw_and_corrected": True, "saved_morning_used": False,
        "production_changed": False,
        "pooled_all_three_improve_raw_and_corrected": all(max(s["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0 for s in results.values()),
        "score_proof": results, "recent_prediction_changes": last_progress,
        "fit_receipts": receipts, "files": files,
    }, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=lineage.OUT)
    args = cli.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
