"""Verify the signed July exposure weights on original Dec 5 JRDB cards."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_turn_specialist_release as release
from . import stable_goal_annual_dirt_v23_documented_exposure_2022 as confirm


gate = confirm.gate
ROOT, runtime = release._runtime().ROOT, release._runtime()
KEYS, HEADS, c, flat = confirm.KEYS, confirm.HEADS, confirm.c, confirm.flat
OUT = gate.OUT.with_name("stable-goal-annual-dirt-v23-documented-exposure-native-20261205-v1")


def _weights(pins):
    read = flat.production._doc
    result = read(gate.OUT / "report.json", "report_sha", pins)
    model = read(gate.OUT / "2026-07-01/fit-receipt.json", "fit_sha", pins)
    design = read(gate.OUT / "registration.json", "registration_sha", pins)
    implementation = read(gate.OUT / "implementation.json", "implementation_sha", pins)
    c.require(result["report_sha"] == confirm.LATEST_SHA and model["fit_sha"] == result["fit_receipts"]["2026-07-01"]
              and model["implementation_sha"] == implementation["implementation_sha"]
              and implementation["registration_sha"] == design["registration_sha"] == result["registration_sha"],
              "DIRT_DOCUMENTED_EXPOSURE_NATIVE_JULY_EVIDENCE")
    loaded = {}
    files = model["model_files"]
    for role in runtime.MODEL_COMPONENTS:
        prefix = f"fits/2026-07-01/{confirm.CANDIDATE}/{role}"
        path, contract = (flat._checked_file(gate.OUT / f"{prefix}/{name}", files[f"{prefix}/{name}"], pins)
                          for name in ("stage-1.txt", "model-inputs.json"))
        tree, inputs = lgb.Booster(model_file=str(path)), c.read(contract)
        c.require(tree.feature_name() == inputs["numeric"] + inputs["categorical"] and tree.current_iteration() == 82,
                  "DIRT_DOCUMENTED_EXPOSURE_NATIVE_SIGNED_BOOSTER_SCOPE")
        loaded[role] = tree, inputs
    return model, design, loaded


def _originals(pins):
    publisher = runtime.publisher
    day = runtime.incumbent.TECH_DAY
    cutoff = publisher.morning_cutoff(day)
    members = runtime.incumbent.INFERENCE.collector._members(day, cutoff)
    _, posts, _ = runtime.card_source._technical_card(publisher, day, cutoff, members)
    card, _ = publisher._forecast_rows(day, members, cutoff, posts, cutoff, (1, 2))
    formal = flat.production._doc(runtime.FORMAL_RELEASE, "release_sha", pins)
    card, refs, _, form = publisher._history_with_form(formal, runtime.FORMAL_RELEASE, card, day, cutoff)
    past_end = (day-timedelta(days=runtime.turn.LAG)).isoformat()
    c.require(not set(confirm.LABELS).intersection(card) and form.race_date.max() <= past_end,
              "DIRT_DOCUMENTED_EXPOSURE_NATIVE_PAST_ONLY_FORM")
    actual = card.loc[card.track_code.eq(2), gate.COUNT].astype(float).to_numpy()
    formal_counts = form.loc[form.track_code.eq(2)].groupby("horse_id").size()
    expected = card.loc[card.track_code.eq(2), "horse_id"].map(formal_counts).astype(float).to_numpy()
    np.testing.assert_array_equal(actual, expected)
    c.require(np.any(np.isnan(actual)) and not np.any(actual == 0), "DIRT_DOCUMENTED_EXPOSURE_UNKNOWN_WITNESS_REQUIRED")
    root_path = publisher.serving.refined_release_path(ROOT)
    model = flat.production._doc(root_path, "release_sha", pins)
    txt, spec = (flat._checked_file(root_path.with_name(name), model["files"][name], pins)
                 for name in ("model.txt", "model-inputs.json"))
    sizes = flat.refinement.odds.sizes_from_ids(card.race_id.to_numpy())
    incumbent = publisher._predict(card, c.read(spec), lgb.Booster(model_file=str(txt)), sizes)
    return day, cutoff, members, card, refs, form, formal, sizes, incumbent


def _predict(context, installed, candidate, installed_weights, history_dir, install_dir, *, poison):
    day, cutoff, members, card, refs, form, formal, sizes, primary = context
    if poison:
        card = card.assign(**runtime.peer.parent.ODDS_PROBES)
    values, parent = release.predict(ROOT, installed, day, cutoff, card, form, primary,
        history_receipts=refs, ukc_member=members["UKC"], bac_member=members["BAC"], form_archive_sha=formal["release_sha"])
    dirt = card.track_code.eq(2).to_numpy(bool)
    clock_card = runtime.incumbent.INFERENCE.native._clock_rows(card, sizes, form, day).loc[dirt].reset_index(drop=True)
    ledger, _, receipt = release.v21.v20.july.history_for(day, cutoff, bundle=history_dir, history_receipts=refs)
    history = ledger, receipt
    projected, _, bac, formal_sources = runtime.projection._projection(clock_card, history, members["UKC"],
        form, members["BAC"], refs, formal["release_sha"], installed_weights)
    current, _, flags = runtime._mix(projected, install_dir, history, installed_weights)
    pd.testing.assert_frame_equal(projected[KEYS], current[runtime.CANDIDATE][KEYS], check_exact=True, check_dtype=False)
    np.testing.assert_array_equal(current[runtime.CANDIDATE][HEADS], values[dirt])
    selected = gate.applies(projected)
    c.require(selected.any() and flags.any() and not (selected & flags).any(), "DIRT_DOCUMENTED_EXPOSURE_NATIVE_MUTUALLY_EXCLUSIVE")
    fields = flat._order(projected.loc[selected])
    plan = installed_weights[1]
    for role, (_, spec) in candidate.items():
        _, regular = installed_weights[0][runtime.BASE][role]
        c.require(all(spec[k] == regular[k] for k in ("numeric", "categorical", "reference_offset")),
                  "DIRT_DOCUMENTED_EXPOSURE_NATIVE_SAME_STAGED_INPUT_PROTOCOL")
    local = runtime.incumbent.incumbent.predict(fields, install_dir, history=history, loaded=(candidate, plan))
    pd.testing.assert_frame_equal(fields[KEYS], local[KEYS], check_exact=True, check_dtype=False)
    local_mask = np.flatnonzero(dirt)[selected.to_numpy(bool)]
    output = values.copy()
    output[local_mask] = (1 - gate.MIX)*values[local_mask] + gate.MIX*local[HEADS].to_numpy(float)
    full = np.zeros(len(card), dtype=bool)
    full[local_mask] = True
    np.testing.assert_array_equal(output[~full], values[~full])
    np.testing.assert_array_equal(output[~dirt], values[~dirt])
    np.testing.assert_array_equal(output[np.flatnonzero(dirt)[flags.to_numpy(bool)]], values[np.flatnonzero(dirt)[flags.to_numpy(bool)]])
    c.require(np.any(output[full] != values[full]), "DIRT_DOCUMENTED_EXPOSURE_NATIVE_REAL_JULY_EFFECT")
    return output, values, full, flags, selected, projected, parent, bac, formal_sources, receipt


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    model, design, candidate = _weights(pins)
    path = release.routes.flat_turn_specialist_release_path(ROOT)
    installed = flat.production._doc(path, "release_sha", pins)
    c.require(installed["model"] == gate.BASELINE
              and installed["dirt_foundation"]["archive_report_sha"] == confirm.latest.ORIGIN_SHA
              and installed["dirt_foundation"]["july_fit_sha"] == confirm.baseline.JULY_SHA
              and installed["code_sha"] == release._code(), "DIRT_DOCUMENTED_EXPOSURE_NATIVE_INSTALLED_V23")
    install_dir = path.parent / "dirt"
    history = release.routes.flat_connection_history_release_path(ROOT).parent / "dirt"
    loaded = runtime.load(install_dir)
    context = _originals(pins)
    clean = _predict(context, installed, candidate, loaded, history, install_dir, poison=False)
    polluted = _predict(context, installed, candidate, loaded, history, install_dir, poison=True)
    for first, second in zip(clean[:3], polluted[:3], strict=True):
        np.testing.assert_array_equal(first, second)
    gate.assert_structural()
    result, previous, activated, direction, selected, dirt_rows, parent, bac, sources, receipt = clean
    day, cutoff, members, full, _, form, _, _, _ = context
    prior = dirt_rows[gate.COUNT]
    races = dirt_rows.groupby("race_id", sort=False)
    activation = dirt_rows.assign(forecast_scope=selected, direction_scope=direction,
        form_known_limited=prior.isin((1,2)), form_unknown=prior.isna())
    witness = activation.groupby("race_id",sort=False).agg(runners=("horse_id","size"),
        limited=("form_known_limited","sum"), unknown=("form_unknown","sum"),
        direction=("direction_scope","first"), routed_to_exposure=("forecast_scope","first"))
    tape = full[KEYS].assign(activated=activated)
    for name, matrix in (("current_v23",previous),("v23_exposure",result)):
        tape[[f"{name}_{h}" for h in HEADS]] = matrix
    payload = store.write_parquet("original-label-free-mixed-card.parquet", tape)
    evidence = {f"{race}": {"runners": int(info.runners), "limited": int(info.limited), "unknown": int(info.unknown),
        "direction": bool(info.direction), "routed_to_exposure": bool(info.routed_to_exposure)} for race, info in witness.iterrows()}
    return store.write_json("report.json", c.seal({
        "bound_archived_recipe_sha": design["registration_sha"], "bound_latest_annual_report_sha": confirm.LATEST_SHA,
        "bound_July_actual_exposure_fit_sha": model["fit_sha"], "July_tree_files_from_research_bundle": model["model_files"],
        "installed_v23_release_sha": installed["release_sha"], "installed_exact_turf_root_sha": installed["turf_foundation_sha"],
        "technical_asof_day": day.isoformat(), "technical_cutoff": cutoff.isoformat(), "D_minus_7_latest_formal": form.race_date.max(),
        "original_published_entry_members": {name: runtime.publisher.morning.reference(members[name]) for name in ("BAC","KYI","UKC")},
        "candidate_injection_turf_and_inactive_and_directional_dirt_bitwise": True, "same_day_quote_mutation_bitwise": True,
        "count_independent_formal_ledger_proof": {"matched_runners":int(prior.notna().sum()),"unknown_runners":int(prior.isna().sum()),
            "specialist_applies_to":evidence,"unknown_kept_in_denominator_and_not_counted":True},
        "actual_surface_and_route_counts": {"dirt_races":races.ngroups,"turf_races":int(full.loc[full.track_code.eq(1),"race_id"].nunique()),
            "exposure_expert_races":int(dirt_rows.loc[selected,"race_id"].nunique()), "exposure_expert_runners":int(selected.sum()),
            "direction_expert_races":int(dirt_rows.loc[direction,"race_id"].nunique())},
        "maximum_candidate_delta": float(np.abs(result-previous).max()), "candidate_really_moves_at_least_one_race": True,
        "history_sha": receipt["history_sha"], "verified_prior_formal_receipts": sources, "direction_original_BAC": bac,
        "existing_v23_prediction_sha": parent["foundation_sha"], "target_results_read": False, "public_results_written": False,
        "artifact_files": {payload.name:c.file_sha(payload)}, "source_pins": pins,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output), flush=True)
