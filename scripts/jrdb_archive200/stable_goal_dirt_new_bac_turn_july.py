"""Stage the frozen July dirt UKC/physical-turn foundation and verify native inputs."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v21_bac_turn_2022 as confirmation
from . import stable_goal_dirt_new_ukc_age_july as incumbent

turn, v20 = confirmation.turn, confirmation.v20
c, flat, peer, train = incumbent.c, incumbent.flat, incumbent.peer, incumbent.train
publisher, ROOT = incumbent.publisher, incumbent.ROOT
KEYS, HEADS = incumbent.KEYS, incumbent.HEADS
COMPONENTS, HISTORY_FILES = incumbent.COMPONENTS, incumbent.HISTORY_FILES
FIRST_FIT_OUT = incumbent.OUT.with_name(
    "stable-goal-dirt-new-bac-turn-july-20261205-v1"
)
OUT = incumbent.OUT.with_name("stable-goal-dirt-new-bac-turn-july-20261205-v2")
RECIPE = "dirt-v21-ukc-with-physical-turn-clock-v1"
GEOMETRY_FILE = "course-geometry.json"
REPRODUCTION_FILE = "v21-byte-witness.json"
HELD_PROOF = "0572c4e234fd5b5b8e599e93423e439b1a49748726d6c80186023abf3c52282b"
GEOMETRY_PROOF = "e497d04473aa47678352207bc66dccbb46d5e3313f3e3d73c5c62ea157466755"
FIRST_FIT_REGISTRATION = (
    "4a96ef58551c0b864f872c6105e7ba280da909d292f50e9de4b6972994687a74"
)


def _seal_geometry(report):
    return c.seal(
        {
            "source_2007_2015_and_native_audit_sha": report["audit_sha"],
            "venue_dirt_turn": report["fixed_pre_training_venue_turn"],
            "old_race_count_by_venue": report[
                "pre_training_venue_original_race_counts"
            ],
            "modern_original_parity": report["modern_archived_original_parity"],
            "native_initial_parity": report["actual_09_jst_bac_technical_parity"],
            "clock_history_recipe": {
                "lag_days": turn.LAG,
                "lookback_days": turn.WINDOW,
                "distance_tolerance_metres": turn.DISTANCE_BAND,
                "count_shrinkage": turn.SHRINK,
                "different_target_venue": True,
            },
        },
        "geometry_sha",
    )


def _context(store):
    read = flat.production._doc
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            confirmation,
            turn,
            incumbent,
            incumbent.ukc,
            incumbent.incumbent,
            v20,
            train,
            publisher,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    predecessor = read(incumbent.OUT / "report.json", "report_sha", pins)
    old_plan = read(incumbent.OUT / "registration.json", "registration_sha", pins)
    held = read(confirmation.OUT / "report.json", "report_sha", pins)
    held_plan = read(confirmation.OUT / "registration.json", "registration_sha", pins)
    audited = read(turn.OUT / "coverage-audit.json", "audit_sha", pins)
    base_history = read(flat.refinement.RELEASE / "manifest.json", "release_sha", pins)
    c.require(
        predecessor["report_sha"] == confirmation.JULY_SHA
        and predecessor["registration_sha"] == old_plan["registration_sha"]
        and predecessor["exact_v20_july_model_bytes"]
        and predecessor["unlabeled_real_native_proof"]["exact_native_projection"]
        and held["report_sha"] == HELD_PROOF
        and held["registration_sha"] == held_plan["registration_sha"]
        and held_plan["fixed_BAC_2023_direction_proof_sha"] == confirmation.TURN_SHA
        and held_plan["fixed_v21_july_technical_reference_sha"]
        == predecessor["report_sha"]
        and held["all_three_improved_before_and_after"]
        and held["quote_mutation_bitwise_both_raw_and_all_corrected_stages"]
        and held_plan["fixed_direction_recipe"]["exact_added_features"]
        == list(turn.FEATURES)
        and not held["saved_morning_scored"]
        and audited["audit_sha"] == GEOMETRY_PROOF
        and audited["source_pins"][str(Path(turn.__file__).resolve())]
        == pins[str(Path(turn.__file__).resolve())],
        "DIRT_TURN_V22_2022_AND_NATIVE_RELEASE_EVIDENCE",
    )
    geometry = _seal_geometry(audited)
    c.require(
        len(geometry["venue_dirt_turn"]) == 10
        and all(x in turn.DIRECTIONS for x in geometry["venue_dirt_turn"].values())
        and not geometry["native_initial_parity"]["other_dirt_races"]
        and all(
            not x["other_programs"] for x in geometry["modern_original_parity"].values()
        ),
        "DIRT_TURN_V22_GEOMETRY_SOURCE_PARITY",
    )
    history = flat._checked_file(
        flat.refinement.RELEASE / "form.parquet",
        base_history["files"]["form.parquet"],
        pins,
    )
    for root, checks in (
        (incumbent.OUT, predecessor["files"]),
        (incumbent.OUT, predecessor["history_files"]),
        (confirmation.OUT, held["files"]),
    ):
        for name, sha in checks.items():
            flat._checked_file(root / name, sha, pins)
    config = train.policy()
    period = train.period(incumbent.incumbent.STEP, config)
    base = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    current = {
        **base,
        "numeric": [
            *base["numeric"],
            *peer.FEATURES,
            *incumbent.incumbent.NEW,
            *incumbent.AGE,
        ],
        "categorical": [name for name in base["categorical"] if name not in v20.ROLES],
    }
    new = {**current, "numeric": [*current["numeric"], *turn.FEATURES]}
    c.require(
        old_plan["period"] == period
        and old_plan["predictor_order"] == current["numeric"] + current["categorical"]
        and set(turn.FEATURES).isdisjoint(old_plan["predictor_order"]),
        "DIRT_TURN_V22_PARENT_FEATURES",
    )
    registration = c.seal(
        {
            "recipe": RECIPE,
            "period": period,
            "predictor_order": new["numeric"] + new["categorical"],
            "extra_features": list(turn.FEATURES),
            "unchanged_UKC_age_features": list(incumbent.AGE),
            "unchanged_connection_features": incumbent.incumbent.NEW,
            "frozen_2022_report_sha": HELD_PROOF,
            "frozen_2023_BAC_report_sha": confirmation.TURN_SHA,
            "parent_v21_july_report_sha": predecessor["report_sha"],
            "historical_form_release_sha": base_history["release_sha"],
            "historical_form_archive_end": base_history["archive_end"],
            "historical_form_file_sha": c.file_sha(history),
            "geometry_sha": geometry["geometry_sha"],
            "histories": "Preserve v21 UKC and D−7 historical connection residuals. Use only prior complete formal clock input approved by the publisher for two turn history features. Target program direction independently corroborates the pre-2016 static geometry, and past race venue/condition is drawn from approved input.",
            "qualifying_effects": {
                stage: block["arms"][confirmation.CANDIDATE]
                for stage, block in held["scores"].items()
            },
            "qualification_limit": "All three per-stage point improvements repeated on fixed 2023 v20 and independent 2022 v21. The 2022/23 effects are small and confidence intervals cross zero. No saved morning scores were used.",
            "same_day_jra_odds_in_predictions": False,
            "training_and_calibration_bounds": old_plan[
                "training_and_calibration_bounds"
            ],
            "prior_equivalent_fit_registration_sha": FIRST_FIT_REGISTRATION,
            "receipt_validation_revision": "Read the original SED member SHA from the connection receipt's originals.SED object. Only runtime provenance validation changed after fitting; features, training inputs and hyperparameters are identical.",
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json(GEOMETRY_FILE, geometry)
    store.write_json("registration.json", registration)
    return registration, geometry, config, base, current, new, predecessor, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def history_for(day, cutoff, *, bundle=OUT, history_receipts=None):
    return incumbent.history_for(
        day, cutoff, bundle=bundle, history_receipts=history_receipts
    )


def _bac_check(rows, member, day, cutoff, directions):
    c.require(
        member is not None
        and member.kind == "BAC"
        and member.day == day
        and member.variant == "morning"
        and publisher.morning.available(member) <= cutoff,
        "DIRT_TURN_V22_NATIVE_BAC_RECEIPT",
    )
    races = {}
    for row in publisher.long_dataset._decode(member):
        identity = publisher.race_id_from_key(row.key, file_year=day.year)
        if identity and row.track_code == turn.DIRT:
            c.require(
                identity not in races and row.race_date == day,
                "DIRT_TURN_V22_NATIVE_BAC_DUPLICATE",
            )
            races[identity] = (row.distance, row.turn_code)
    for race, part in rows.groupby("race_id", sort=False):
        dist, code = races.get(race, (None, None))
        c.require(
            dist is not None
            and part.distance.eq(dist).all()
            and (race[4:6] not in directions or code == directions[race[4:6]]),
            "DIRT_TURN_V22_NATIVE_PROGRAM_GEOMETRY",
        )
    return publisher.morning.reference(member)


def _clock_ledger(form, directions, start, limit):
    required = {
        *KEYS,
        "track_code",
        "distance",
        "finish_order",
        "finish_time",
        "abnormal_code",
    }
    c.require(
        required <= set(form)
        and form.race_date.le(limit).all()
        and not form.duplicated(KEYS).any(),
        "DIRT_TURN_V22_WHOLE_PRETARGET_FORM",
    )
    flattened = form.loc[
        form.track_code.eq(turn.DIRT) & form.race_date.ge(start)
    ].copy()
    flattened["bac_turn"] = flattened.race_id.str[4:6].map(directions)
    seconds = flattened.finish_time / (flattened.distance / 1000)
    ordinary_valid = (
        seconds.between(44, 96)
        & flattened.finish_order.ge(1)
        & ~flattened.abnormal_code.isin((1, 2, 3, 4, 5, 6))
    )
    measured = flattened.loc[
        ordinary_valid & flattened.bac_turn.isin(turn.DIRECTIONS)
    ].copy()
    clock = seconds.loc[measured.index].groupby(measured.race_id, sort=False)
    count = clock.transform("size").ge(3)
    relative = clock.transform("median") - seconds.loc[measured.index]
    return flat._order(
        measured.loc[count, [*KEYS, "distance", "bac_turn"]].assign(
            clock_merit=relative.loc[count]
        )
    )


def _formal_receipt_check(
    form, form_receipts, form_archive_sha, registration, receipt, cutoff, end
):
    c.require(
        form_archive_sha == registration["historical_form_release_sha"]
        and form_receipts is not None,
        "DIRT_TURN_V22_FORM_ARCHIVE_LINEAGE",
    )
    formal = {}
    for source in form_receipts:
        if source.get("kind") != "SED" or source.get("history_role") in {
            "verified_archive_rank_only",
            "verified_recent_rank_only",
        }:
            continue
        stamp = source["data_date"]
        c.require(
            stamp <= end and datetime.fromisoformat(source["available_at"]) <= cutoff,
            "DIRT_TURN_V22_FORM_NOT_AVAILABLE_AT_CUTOFF",
        )
        c.require(
            stamp not in formal
            or source["member_sha256"] == formal[stamp]["member_sha256"],
            "DIRT_TURN_V22_FORM_SOURCE_AMBIGUOUS",
        )
        formal[stamp] = source
    recent_form = set(
        form.loc[
            form.race_date.gt(registration["historical_form_archive_end"]), "race_date"
        ]
    )
    c.require(
        recent_form <= set(formal), "DIRT_TURN_V22_LIVE_FORM_DATES_MISSING_RECEIPT"
    )
    for stamp, each in receipt["current_sources"].items():
        if stamp in recent_form:
            c.require(
                each["originals"]["SED"]["member_sha256"]
                == formal[stamp]["member_sha256"],
                "DIRT_TURN_V22_CONNECTION_AND_FORM_SOURCE_DIFFERS",
            )
    return {k: formal[k]["member_sha256"] for k in sorted(recent_form)}


def load(bundle):
    bundle, read = Path(bundle), flat.production._doc
    plan = read(bundle / "registration.json", "registration_sha", {})
    report = read(bundle / "report.json", "report_sha", {})
    geometry = read(bundle / GEOMETRY_FILE, "geometry_sha", {})
    reproduced = read(bundle / REPRODUCTION_FILE, "reproduction_sha", {})
    c.require(
        plan["recipe"] == RECIPE
        and plan["registration_sha"] == report["registration_sha"]
        and plan["geometry_sha"] == geometry["geometry_sha"] == report["geometry_sha"]
        and plan["frozen_2022_report_sha"]
        == HELD_PROOF
        == report["frozen_2022_report_sha"]
        and reproduced["reproduction_sha"] == report["v21_exact_reproduction_sha"]
        and reproduced["registration_sha"] == plan["registration_sha"]
        and set(reproduced["matched_component_files"]) == set(COMPONENTS)
        and plan["extra_features"] == list(turn.FEATURES)
        and set(report["files"]) == set(COMPONENTS)
        and set(report["history_files"]) == set(HISTORY_FILES)
        and report["unlabeled_real_native_proof"][
            "same_day_quote_and_injected_feature_mutation_bitwise"
        ]
        and not report["serving_activation"],
        "DIRT_TURN_V22_RELEASE_BINDINGS",
    )
    for name, digest in report["history_files"].items():
        flat._checked_file(bundle / name, digest, {})
    for name, digest in report["support_files"].items():
        flat._checked_file(bundle / name, digest, {})
    models = {}
    for role in incumbent.margin.COMPONENTS:
        model_file, inputs = (
            flat._checked_file(bundle / path, report["files"][path], {})
            for path in (f"{role}/model.txt", f"{role}/model-inputs.json")
        )
        model, contract = lgb.Booster(model_file=str(model_file)), c.read(inputs)
        c.require(
            model.feature_name()
            == plan["predictor_order"]
            == contract["numeric"] + contract["categorical"]
            and model.current_iteration() == 82
            and contract["reference_offset"] == 0.65,
            "DIRT_TURN_V22_MODEL_CONTRACT",
        )
        models[role] = (model, contract)
    return models, plan, geometry


def _projection(
    rows, history, ukc_member, form, bac_member, form_receipts, form_archive_sha, loaded
):
    _, plan, geometry = loaded
    _, signed_receipt = history
    receipt = c.sealed(signed_receipt, "history_sha")
    day = date.fromisoformat(receipt["date"])
    cutoff = datetime.fromisoformat(receipt["cutoff"])
    end = (day - timedelta(days=turn.LAG)).isoformat()
    start = (day - timedelta(days=turn.LAG + turn.WINDOW - 1)).isoformat()
    c.require(
        plan["period"]["anchor"] <= day.isoformat() < plan["period"]["next_anchor"],
        "DIRT_TURN_V22_VINTAGE_PERIOD",
    )
    directions = geometry["venue_dirt_turn"]
    bac = _bac_check(rows, bac_member, day, cutoff, directions)
    form_refs = _formal_receipt_check(
        form, form_receipts, form_archive_sha, plan, receipt, cutoff, end
    )
    qualified_past = _clock_ledger(form, directions, start, end)
    calibrated, _, _ = incumbent._native_age(rows, ukc_member, cutoff)
    projected = turn.project(
        calibrated.drop(columns=list(turn.FEATURES), errors="ignore"),
        qualified_past,
        directions,
    )
    return projected, qualified_past, bac, form_refs


def predict(
    rows,
    bundle,
    *,
    history,
    ukc_member,
    form,
    bac_member,
    form_receipts,
    form_archive_sha,
    loaded=None,
):
    """Predict only dirt with the publisher's original card and complete formal history."""
    models = load(bundle) if loaded is None else loaded
    projected, _, _, _ = _projection(
        rows,
        history,
        ukc_member,
        form,
        bac_member,
        form_receipts,
        form_archive_sha,
        models,
    )
    return incumbent.incumbent.predict(
        projected, bundle, history=history, loaded=models[:2]
    )


def _real_probe(store, plan, geometry, models, pins):
    day = incumbent.TECH_DAY
    cutoff = publisher.morning_cutoff(day)
    originals = incumbent.INFERENCE.collector._members(day, cutoff)
    card, _ = incumbent._native_program(day, cutoff, originals)
    path = flat.refinement.RELEASE / "manifest.json"
    signed = flat.production._doc(path, "release_sha", pins)
    rows, refs, _, form = publisher._history_with_form(signed, path, card, day, cutoff)
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    rows = incumbent.INFERENCE.native._clock_rows(rows, sizes, form, day)
    ledger, _, receipt = history_for(
        day, cutoff, bundle=store.root, history_receipts=refs
    )
    loaded = (models, plan, geometry)
    inputs = {
        "history": (ledger, receipt),
        "ukc_member": originals["UKC"],
        "form": form,
        "bac_member": originals["BAC"],
        "form_receipts": refs,
        "form_archive_sha": signed["release_sha"],
        "loaded": loaded,
    }
    projected, form_ledger, bac, sources = _projection(rows, **inputs)
    actual = predict(rows, store.root, **inputs)
    poisons = {
        **peer.parent.ODDS_PROBES,
        **dict.fromkeys((*turn.FEATURES, *incumbent.AGE), 999999.0),
        "finish_order": 999,
    }
    modified = predict(rows.assign(**poisons), store.root, **inputs)
    pd.testing.assert_frame_equal(actual, modified, check_exact=True)
    old = incumbent.predict(
        rows, incumbent.OUT, history=(ledger, receipt), ukc_member=originals["UKC"]
    )
    pd.testing.assert_frame_equal(
        actual[KEYS], old[KEYS], check_exact=True, check_dtype=False
    )
    expected = geometry["native_initial_parity"]
    c.require(
        actual.race_id.nunique() == expected["matching_dirt_races"] == 18
        and bac["member_sha256"] == expected["member_sha"]
        and not set(peer.LABELS).intersection(rows)
        and np.any(actual[HEADS].to_numpy() != old[HEADS].to_numpy()),
        "DIRT_TURN_V22_NATIVE_WHOLE_CARD_OR_CANDIDATE_MOVEMENT",
    )
    # Independently reconstruct the archive-only part of the exact same
    # operator and compare runs; genuine formal extensions are audited above.
    begin = day - timedelta(days=turn.LAG + turn.WINDOW - 1)
    end = date.fromisoformat(signed["archive_end"])
    original = turn._formal_clock(geometry["venue_dirt_turn"], begin, end, pins)
    previous = form_ledger.loc[form_ledger.race_date.le(end.isoformat())]
    common = original.merge(previous[KEYS], on=KEYS, how="inner", validate="one_to_one")
    recovered = {
        item["data_date"]
        for item in refs
        if item.get("history_role") == "recovered_formal_archive_gap"
    }
    c.require(
        len(common) == len(original)
        and len(previous.loc[~previous.race_date.isin(recovered)]) <= len(original),
        "DIRT_TURN_V22_NATIVE_FORM_ARCHIVE_FIELD_CENSUS",
    )
    pd.testing.assert_frame_equal(
        flat._order(common),
        flat._order(previous.merge(common[KEYS], on=KEYS, validate="one_to_one")),
        check_exact=True,
        check_dtype=False,
    )
    return {
        "date": day.isoformat(),
        "cutoff": cutoff.isoformat(),
        "dirt_races": int(actual.race_id.nunique()),
        "dirt_runners": len(actual),
        "direction_supported_runners": int(projected[turn.FEATURES[0]].notna().sum()),
        "formal_D_minus_7": (day - timedelta(days=turn.LAG)).isoformat(),
        "formal_last_observed": form_ledger.race_date.max(),
        "older_archive_clock_rows_exact": len(common),
        "formal_extension_date_member_hash_matches": sources,
        "BAC": bac,
        "UKC": publisher.morning.reference(originals["UKC"]),
        "history_receipt_sha": receipt["history_sha"],
        "same_day_quote_and_injected_feature_mutation_bitwise": True,
        "v21_roster_unchanged_and_candidate_probabilities_differ": True,
        "label_free_no_saved_predictions": True,
    }


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    reg, geometry, config, base, old, new, predecessor, pins = _context(store)
    source, through, _ = incumbent.incumbent.v19.incumbent._training_rows(
        reg["period"], base, pins
    )
    learn, tune = train._split(source, "flat", reg["period"], config, through)
    counts = incumbent.incumbent.v19.incumbent.evidence.lower._counts
    c.require(
        counts(learn) == reg["training_and_calibration_bounds"]["training"]
        and counts(tune) == reg["training_and_calibration_bounds"]["calibration"],
        "DIRT_TURN_V22_SAME_V21_TRAIN_CALIBRATION",
    )
    history, _ = incumbent.incumbent._fit_history(reg["period"], pins)
    learn, tune = (
        v20.project(peer._project_verified(rows), history) for rows in (learn, tune)
    )
    stamped, _, birth_stats = incumbent.ukc._attach_archival(
        flat._order(pd.concat([learn, tune], ignore_index=True)), pins
    )
    learn, tune = (
        flat._join(learn, stamped, incumbent.AGE),
        flat._join(tune, stamped, incumbent.AGE),
    )
    old_models = peer._fit_components(learn, tune, old, incumbent.incumbent.STEP, pins)
    for role, (model, spec) in old_models.items():
        old_dir = incumbent.OUT / role
        c.require(
            model.model_to_string().encode()
            == old_dir.joinpath("model.txt").read_bytes()
            and canonical_json(spec) + b"\n"
            == old_dir.joinpath("model-inputs.json").read_bytes(),
            f"DIRT_TURN_V22_V21_BYTE_PARITY_{role}",
        )
    reproduction = c.seal(
        {
            "parent_v21_sha": predecessor["report_sha"],
            "registration_sha": reg["registration_sha"],
            "matched_component_files": predecessor["files"],
            "before_candidate_training": True,
        },
        "reproduction_sha",
    )
    store.write_json(REPRODUCTION_FILE, reproduction)
    print(
        "Both signed July v21 model texts and input specifications reproduced byte-for-byte",
        flush=True,
    )
    past = turn._formal_clock(
        geometry["venue_dirt_turn"],
        date(2013, 12, 1),
        date.fromisoformat(reg["period"]["results_through"]),
        pins,
    )
    born, tuned = (
        turn.project(rows, past, geometry["venue_dirt_turn"]) for rows in (learn, tune)
    )
    candidate = peer._fit_components(born, tuned, new, incumbent.incumbent.STEP, pins)
    stored = {}
    for role, (model, spec) in candidate.items():
        files = (
            store.write_bytes(f"{role}/model.txt", model.model_to_string().encode()),
            store.write_json(f"{role}/model-inputs.json", spec),
        )
        stored.update(
            {str(path.relative_to(store.root)): c.file_sha(path) for path in files}
        )
    histories = {}
    for name, digest in predecessor["history_files"].items():
        source_path = flat._checked_file(incumbent.OUT / name, digest, pins)
        histories[name] = c.file_sha(store.write_bytes(name, source_path.read_bytes()))
    native = _real_probe(store, reg, geometry, candidate, pins)
    report = c.seal(
        {
            "registration_sha": reg["registration_sha"],
            "geometry_sha": geometry["geometry_sha"],
            "frozen_2022_report_sha": HELD_PROOF,
            "v21_exact_reproduction_sha": reproduction["reproduction_sha"],
            "model_fits": {
                "exact_parent_reproductions": len(old_models),
                "new_candidate": len(candidate),
            },
            "files": stored,
            "history_files": histories,
            "support_files": {
                name: c.file_sha(store.root / name)
                for name in (GEOMETRY_FILE, REPRODUCTION_FILE)
            },
            "unlabeled_real_native_proof": native,
            "archived_UKC_records": dict(birth_stats),
            "turn_supported_training_and_calibration": {
                "training": int(born[turn.FEATURES[0]].notna().sum()),
                "calibration": int(tuned[turn.FEATURES[0]].notna().sum()),
            },
            "serving_activation": False,
            "source_pins": dict(pins),
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    load(store.root)
    return path


def recover(output):
    """Finish the runtime receipt check using the two models already fit."""
    store = ArtifactStore(output.resolve())
    plan, geometry, _, _, _, _, parent, pins = _context(store)
    read = flat.production._doc
    first = read(FIRST_FIT_OUT / "registration.json", "registration_sha", pins)
    witness = read(FIRST_FIT_OUT / REPRODUCTION_FILE, "reproduction_sha", pins)
    fixed = (
        "recipe",
        "period",
        "predictor_order",
        "extra_features",
        "unchanged_UKC_age_features",
        "unchanged_connection_features",
        "frozen_2022_report_sha",
        "frozen_2023_BAC_report_sha",
        "parent_v21_july_report_sha",
        "historical_form_release_sha",
        "historical_form_file_sha",
        "geometry_sha",
        "training_and_calibration_bounds",
    )
    c.require(
        first["registration_sha"] == FIRST_FIT_REGISTRATION
        and all(first[key] == plan[key] for key in fixed)
        and witness["registration_sha"] == first["registration_sha"]
        and witness["parent_v21_sha"] == parent["report_sha"]
        and witness["matched_component_files"] == parent["files"]
        and witness["before_candidate_training"],
        "DIRT_TURN_V22_PRESERVE_FIRST_FIT_BYTES_AND_LINEAGE",
    )
    sealed = c.seal(
        {
            **{
                key: value
                for key, value in witness.items()
                if key != "reproduction_sha"
            },
            "registration_sha": plan["registration_sha"],
            "first_fit_registration_sha": first["registration_sha"],
            "first_fit_reproduction_sha": witness["reproduction_sha"],
            "fit_repeated_for_runtime_receipt_fix": False,
        },
        "reproduction_sha",
    )
    store.write_json(REPRODUCTION_FILE, sealed)
    stored = {}
    for name in sorted(COMPONENTS):
        source = FIRST_FIT_OUT / name
        digest = c.file_sha(source)
        checked = flat._checked_file(source, digest, pins)
        stored[name] = c.file_sha(store.write_bytes(name, checked.read_bytes()))
        c.require(stored[name] == digest, "DIRT_TURN_V22_RECOVERY_MODEL_BYTES_CHANGED")
    candidate = {}
    for role in incumbent.margin.COMPONENTS:
        model = lgb.Booster(model_file=str(store.root / role / "model.txt"))
        inputs = c.read(store.root / role / "model-inputs.json")
        c.require(
            model.feature_name()
            == inputs["numeric"] + inputs["categorical"]
            == plan["predictor_order"]
            and inputs["reference_offset"] == 0.65
            and model.current_iteration() == 82,
            "DIRT_TURN_V22_RECOVERY_MODEL_LAYOUT",
        )
        candidate[role] = (model, inputs)
    histories = {}
    for name, expected in parent["history_files"].items():
        source = flat._checked_file(FIRST_FIT_OUT / name, expected, pins)
        histories[name] = c.file_sha(store.write_bytes(name, source.read_bytes()))
    native = _real_probe(store, plan, geometry, candidate, pins)
    report = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "geometry_sha": geometry["geometry_sha"],
            "frozen_2022_report_sha": HELD_PROOF,
            "v21_exact_reproduction_sha": sealed["reproduction_sha"],
            "model_fits": {
                "exact_parent_reproductions": len(candidate),
                "new_candidate": len(candidate),
                "repeated_after_runtime_receipt_fix": 0,
            },
            "files": stored,
            "history_files": histories,
            "support_files": {
                name: c.file_sha(store.root / name)
                for name in (GEOMETRY_FILE, REPRODUCTION_FILE)
            },
            "unlabeled_real_native_proof": native,
            "source_prior_fit_registration": first["registration_sha"],
            "fitted_models_preserved_byte_for_byte": True,
            "serving_activation": False,
            "source_pins": dict(pins),
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    load(store.root)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit", "recover"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(
        {"register": register, "fit": fit, "recover": recover}[args.action](
            args.output
        ),
        flush=True,
    )
