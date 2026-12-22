"""Fit the frozen 25% gated directional expert for the current July dirt period."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_flat_rollout as card_source
from . import stable_goal_annual_dirt_v21_turn_specialist_2021 as validation
from . import stable_goal_dirt_new_bac_turn_july as projection

c, flat, turn, incumbent = (
    projection.c,
    projection.flat,
    projection.turn,
    projection.incumbent,
)
peer, train, v20 = projection.peer, projection.train, projection.v20
publisher, ROOT = projection.publisher, projection.ROOT
KEYS, HEADS = projection.KEYS, projection.HEADS
HISTORY_FILES, GEOMETRY_FILE = projection.HISTORY_FILES, projection.GEOMETRY_FILE
OUT = incumbent.OUT.with_name("stable-goal-dirt-new-turn-specialist-july-20261205-v1")
RECIPE = "dirt-v21-gated-physical-turn-specialist-25pct-v1"
BASE, CANDIDATE, DIAGNOSTIC = "reference", "direction", "omit-direction"
MODEL_COMPONENTS = incumbent.margin.COMPONENTS
COMPONENTS = frozenset(
    f"{group}/{name}" for group in (BASE, CANDIDATE) for name in incumbent.COMPONENTS
)
DIAGNOSTIC_COMPONENTS = frozenset(
    f"{DIAGNOSTIC}/{name}" for name in incumbent.COMPONENTS
)
HELD_SHA = "0078d0821cf4922804e60315901c03e611f04c49699fc3b5a96de46835362219"
FORMAL_RELEASE = flat.refinement.RELEASE / "manifest.json"


def _context(store):
    read = flat.production._doc
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            validation,
            projection,
            incumbent,
            turn,
            v20,
            train,
            incumbent.ukc,
            card_source,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    previous = read(incumbent.OUT / "report.json", "report_sha", pins)
    old = read(incumbent.OUT / "registration.json", "registration_sha", pins)
    result = read(validation.OUT / "report.json", "report_sha", pins)
    trial = read(validation.OUT / "registration.json", "registration_sha", pins)
    same = read(projection.OUT / "native-no-op-diagnostic.json", "diagnostic_sha", pins)
    geometry_report = read(turn.OUT / "coverage-audit.json", "audit_sha", pins)
    form = read(FORMAL_RELEASE, "release_sha", pins)
    c.require(
        result["report_sha"] == HELD_SHA
        and result["registration_sha"] == trial["registration_sha"]
        and result["all_three_gains_full_2021_raw_and_corrected"]
        and result["non_gate_races_v21_exact_before_and_all_after_stages"]
        and result["same_day_quote_mutation_bitwise"]
        and not result["saved_morning_scored"]
        and previous["report_sha"] == same["predecessor_report_sha"]
        and previous["registration_sha"] == old["registration_sha"]
        and same["diagnostic_sha"] == validation.NO_OP_SHA
        and same["native_exact_v21_bitwise_all_three"]
        and trial["reference_July_no_op_sha"] == same["diagnostic_sha"]
        and trial["fixed_specialist_share"] == validation.SHARE == 0.25
        and validation.GATE_DENOMINATOR == 3,
        "DIRT_JULY_TURN_EXPERT_FIXED_CONFIRMATION",
    )
    witness = read(
        projection.FIRST_FIT_OUT / projection.REPRODUCTION_FILE,
        "reproduction_sha",
        pins,
    )
    c.require(
        witness["before_candidate_training"]
        and witness["parent_v21_sha"] == previous["report_sha"]
        and witness["matched_component_files"] == previous["files"],
        "DIRT_JULY_TURN_EXPERT_KNOWN_REPRODUCED_V21",
    )
    for directory, files in (
        (incumbent.OUT, previous["files"]),
        (incumbent.OUT, previous["history_files"]),
        (validation.OUT, result["files"]),
    ):
        for name, digest in files.items():
            flat._checked_file(directory / name, digest, pins)
    geometry = projection._seal_geometry(geometry_report)
    c.require(
        geometry["geometry_sha"] == same["geometry_sha"]
        and geometry["native_initial_parity"]["matching_dirt_races"] == 18,
        "DIRT_JULY_TURN_EXPERT_GEOMETRY",
    )
    config = train.policy()
    scheduled = train.period(incumbent.incumbent.STEP, config)
    base = train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    original = {
        **base,
        "numeric": [
            *base["numeric"],
            *peer.FEATURES,
            *incumbent.incumbent.NEW,
            *incumbent.AGE,
        ],
        "categorical": [col for col in base["categorical"] if col not in v20.ROLES],
    }
    updated = {**original, "numeric": [*original["numeric"], *turn.FEATURES]}
    c.require(
        old["period"] == scheduled
        and old["predictor_order"] == original["numeric"] + original["categorical"],
        "DIRT_JULY_TURN_EXPERT_EXACT_PARENT_INPUTS",
    )
    plan = c.seal(
        {
            "recipe": RECIPE,
            "period": scheduled,
            "predictor_order": updated["numeric"] + updated["categorical"],
            "reference_predictor_order": old["predictor_order"],
            "extra_features": list(turn.FEATURES),
            "parent_v21_july_report_sha": previous["report_sha"],
            "parent_v21_independent_byte_reproduction_sha": witness["reproduction_sha"],
            "parent_v21_frozen_component_bytes": previous["files"],
            "frozen_2021_report_sha": HELD_SHA,
            "frozen_2021_registration_sha": trial["registration_sha"],
            "fixed_specialist_share": validation.SHARE,
            "gate_denominator": validation.GATE_DENOMINATOR,
            "geometry_sha": geometry["geometry_sha"],
            "historical_form_release_sha": form["release_sha"],
            "historical_form_archive_end": form["archive_end"],
            "full_v21_fit_bounds": old["training_and_calibration_bounds"],
            "training_scope": "Exact July v21 underlying inputs. Train and calibrate both specialist branches only on complete dirt fields where at least one third of runners have the frozen prior same/opposite turning-direction clock. Blend 25% of the specialist on fields meeting the same condition. Retain exact v21 on the rest.",
            "diagnostic_comparator": "The same gated training and calibration fields and 25% blend, without the two direction predictors. This comparator is never applied by predict.",
            "held_metrics": {
                stage: value["full_official"]["arms"][validation.CANDIDATE]
                for stage, value in result["scores"].items()
            },
            "same_day_jra_odds_used": False,
            "saved_morning_scores_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json(GEOMETRY_FILE, geometry)
    store.write_json("registration.json", plan)
    return plan, geometry, config, base, original, updated, previous, pins


def register(output):
    store = ArtifactStore(output.resolve())
    _context(store)
    return store.root / "registration.json"


def history_for(day, cutoff, *, bundle=OUT, history_receipts=None):
    return incumbent.history_for(
        day, cutoff, bundle=bundle, history_receipts=history_receipts
    )


def _load_weights(bundle, prefixes, plan, files):
    loaded = {}
    for group in prefixes:
        loaded[group] = {}
        order = (
            plan["predictor_order"]
            if group == CANDIDATE
            else plan["reference_predictor_order"]
        )
        for role in MODEL_COMPONENTS:
            model_path, spec_path = (
                flat._checked_file(bundle / path, files[path], {})
                for path in (
                    f"{group}/{role}/model.txt",
                    f"{group}/{role}/model-inputs.json",
                )
            )
            model, layout = lgb.Booster(model_file=str(model_path)), c.read(spec_path)
            c.require(
                model.feature_name()
                == layout["numeric"] + layout["categorical"]
                == order
                and layout["reference_offset"] == 0.65
                and model.current_iteration() == 82,
                "DIRT_JULY_TURN_EXPERT_MODEL_INPUT_SCHEMA",
            )
            loaded[group][role] = model, layout
    return loaded


def load(bundle):
    bundle, read = Path(bundle), flat.production._doc
    plan = read(bundle / "registration.json", "registration_sha", {})
    report = read(bundle / "report.json", "report_sha", {})
    geometry = read(bundle / GEOMETRY_FILE, "geometry_sha", {})
    c.require(
        plan["registration_sha"] == report["registration_sha"]
        and plan["recipe"] == RECIPE
        and plan["frozen_2021_report_sha"] == HELD_SHA
        and plan["fixed_specialist_share"] == 0.25
        and plan["geometry_sha"] == geometry["geometry_sha"]
        and plan["gate_denominator"] == 3
        and report["exact_reference_component_bytes"]
        == plan["parent_v21_frozen_component_bytes"]
        and all(
            report["files"][f"{BASE}/{name}"] == digest
            for name, digest in plan["parent_v21_frozen_component_bytes"].items()
        )
        and set(report["files"]) == COMPONENTS
        and set(report["history_files"]) == set(HISTORY_FILES)
        and report["native"]["quote_invariant"]
        and report["native"]["real_gated_candidate_predictions_changed"]
        and report["native"]["untouched_turf_and_non_gated_dirt_bitwise"]
        and not report["serving_activation"],
        "DIRT_JULY_TURN_EXPERT_FINAL_BINDING",
    )
    for name, expected in {
        **report["history_files"],
        **report["support_files"],
    }.items():
        flat._checked_file(bundle / name, expected, {})
    return (
        _load_weights(bundle, (BASE, CANDIDATE), plan, report["files"]),
        plan,
        geometry,
    )


def _mix(projected, bundle, history, loaded, *, include_diagnostic=False):
    models, plan, _ = loaded
    predict_root = incumbent.incumbent.predict
    global_ = predict_root(
        projected, bundle, history=history, loaded=(models[BASE], plan)
    )
    flag = validation._gate(projected)
    chosen = flat._order(projected.loc[flag])
    pd.testing.assert_frame_equal(
        projected[KEYS], global_[KEYS], check_exact=True, check_dtype=False
    )
    values = global_[HEADS].to_numpy(float)
    results = {}
    for name in (CANDIDATE, DIAGNOSTIC) if include_diagnostic else (CANDIDATE,):
        mixed = values.copy()
        if not chosen.empty:
            estimate = predict_root(
                chosen, bundle, history=history, loaded=(models[name], plan)
            )
            pd.testing.assert_frame_equal(
                chosen[KEYS], estimate[KEYS], check_exact=True, check_dtype=False
            )
            mask = flag.to_numpy(bool)
            mixed[mask] = (1 - validation.SHARE) * values[
                mask
            ] + validation.SHARE * estimate[HEADS].to_numpy(float)
            np.testing.assert_array_equal(values[~mask], mixed[~mask])
        results[name] = global_[KEYS].assign(**dict(zip(HEADS, mixed.T, strict=True)))
    return results, global_, flag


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
    """Return actual v21 dirt predictions with the frozen whole-field specialist gate."""
    fitted = load(bundle) if loaded is None else loaded
    projected, _, _, _ = projection._projection(
        rows,
        history,
        ukc_member,
        form,
        bac_member,
        form_receipts,
        form_archive_sha,
        fitted,
    )
    return _mix(projected, bundle, history, fitted)[0][CANDIDATE]


def inject(rows, reference, dirt_prediction):
    """Copy the baseline matrix and substitute only the matching dirt rows."""
    dirt = rows.track_code.eq(2).to_numpy(bool)
    values = np.asarray(reference, dtype=float)
    c.require(
        len(values) == len(rows)
        and values.ndim == 2
        and values.shape[1] == len(HEADS)
        and set(rows.track_code) <= {1, 2},
        "DIRT_JULY_TURN_EXPERT_NATIVE_MATRIX_SHAPE",
    )
    pd.testing.assert_frame_equal(
        rows.loc[dirt, KEYS].reset_index(drop=True),
        dirt_prediction[KEYS],
        check_exact=True,
        check_dtype=False,
    )
    output = values.copy()
    output[dirt] = dirt_prediction[HEADS].to_numpy(float)
    np.testing.assert_array_equal(output[~dirt], values[~dirt])
    return output


def _native(store, plan, geometry, models, pins):
    day = incumbent.TECH_DAY
    cutoff = publisher.morning_cutoff(day)
    originals = incumbent.INFERENCE.collector._members(day, cutoff)
    _, posts, _ = card_source._technical_card(publisher, day, cutoff, originals)
    full, _ = publisher._forecast_rows(day, originals, cutoff, posts, cutoff, (1, 2))
    original_form = flat.production._doc(FORMAL_RELEASE, "release_sha", pins)
    full, refs, _, form = publisher._history_with_form(
        original_form, FORMAL_RELEASE, full, day, cutoff
    )
    sizes = flat.refinement.odds.sizes_from_ids(full.race_id.to_numpy())
    dirt = full.track_code.eq(2)
    dirt_rows = (
        incumbent.INFERENCE.native._clock_rows(full, sizes, form, day)
        .loc[dirt]
        .reset_index(drop=True)
    )
    ledger, _, receipt = history_for(
        day, cutoff, bundle=store.root, history_receipts=refs
    )
    fitted = (models, plan, geometry)
    runtime_args = dict(
        history=(ledger, receipt),
        ukc_member=originals["UKC"],
        form=form,
        bac_member=originals["BAC"],
        form_receipts=refs,
        form_archive_sha=original_form["release_sha"],
        loaded=fitted,
    )
    selected, clock_ledger, bac, formal = projection._projection(
        dirt_rows, **runtime_args
    )
    matrices, v21, gate = _mix(
        selected, store.root, (ledger, receipt), fitted, include_diagnostic=True
    )
    clean = matrices[CANDIDATE]
    noise = {
        **peer.parent.ODDS_PROBES,
        **dict.fromkeys((*turn.FEATURES, *incumbent.AGE), 999999.0),
    }
    changed = predict(dirt_rows.assign(**noise), store.root, **runtime_args)
    pd.testing.assert_frame_equal(clean, changed, check_exact=True)
    original_v21 = incumbent.predict(
        dirt_rows, incumbent.OUT, history=(ledger, receipt), ukc_member=originals["UKC"]
    )
    pd.testing.assert_frame_equal(
        v21, original_v21, check_exact=True, check_dtype=False
    )
    mark = gate.to_numpy(bool)
    matrix, before = clean[HEADS].to_numpy(float), v21[HEADS].to_numpy(float)
    np.testing.assert_array_equal(matrix[~mark], before[~mark])
    main_model_path = publisher.serving.refined_release_path(ROOT)
    main = flat.production._doc(main_model_path, "release_sha", pins)
    source = flat._checked_file(
        main_model_path.with_name("model-inputs.json"),
        main["files"]["model-inputs.json"],
        pins,
    )
    primary = flat._checked_file(
        main_model_path.with_name("model.txt"), main["files"]["model.txt"], pins
    )
    whole_base = publisher._predict(
        full, c.read(source), lgb.Booster(model_file=str(primary)), sizes
    )
    previous = inject(full, whole_base, v21)
    proposal = inject(full, previous, clean)
    physical_turf = ~dirt.to_numpy(bool)
    np.testing.assert_array_equal(previous[physical_turf], proposal[physical_turf])
    selected_races = sorted(selected.loc[gate, "race_id"].unique())
    c.require(
        len(selected_races) > 0
        and np.any(matrix[mark] != before[mark])
        and np.any(matrix[mark] != matrices[DIAGNOSTIC][HEADS].to_numpy(float)[mark])
        and not set(peer.LABELS).intersection(dirt_rows),
        "DIRT_JULY_TURN_EXPERT_REAL_NATIVE_MOVEMENT_AND_SCOPE",
    )
    return {
        "date": day.isoformat(),
        "cutoff": cutoff.isoformat(),
        "formal_D_minus_7": (day - pd.Timedelta(days=turn.LAG)).isoformat(),
        "dirt_races": int(dirt_rows.race_id.nunique()),
        "dirt_runners": len(dirt_rows),
        "gated_races": len(selected_races),
        "gated_runners": int(gate.sum()),
        "gated_ids": selected_races,
        "direction_supported_runners": int(selected[turn.FEATURES[0]].notna().sum()),
        "turf_races": int(full.loc[~dirt, "race_id"].nunique()),
        "turf_runners": int((~dirt).sum()),
        "same_input_v21_byte_reference_prediction": True,
        "untouched_turf_and_non_gated_dirt_bitwise": True,
        "turf_identity_scope": "Genuine mixed flat card, signed refined baseline at the dirt injection input",
        "real_gated_candidate_predictions_changed": True,
        "direction_differs_from_matched_gate_only": True,
        "max_absolute_native_dirt_difference": float(np.max(np.abs(matrix - before))),
        "quote_invariant": True,
        "label_free_no_outcomes_read": True,
        "actual_BAC": bac,
        "actual_UKC": publisher.morning.reference(originals["UKC"]),
        "actual_form_extension_member_hashes": formal,
        "formal_clock_rows": len(clock_ledger),
        "formal_clock_latest_date": clock_ledger.race_date.max(),
        "history_receipt_sha": receipt["history_sha"],
    }


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    plan, geometry, config, base, original, new, previous, pins = _context(store)
    data, through, _ = incumbent.incumbent.v19.incumbent._training_rows(
        plan["period"], base, pins
    )
    learn, tune = train._split(data, "flat", plan["period"], config, through)
    counts = incumbent.incumbent.v19.incumbent.evidence.lower._counts
    c.require(
        counts(learn) == plan["full_v21_fit_bounds"]["training"]
        and counts(tune) == plan["full_v21_fit_bounds"]["calibration"],
        "DIRT_JULY_TURN_EXPERT_MATCH_V21_CENSUS",
    )
    old, _ = incumbent.incumbent._fit_history(plan["period"], pins)
    learn, tune = (
        v20.project(peer._project_verified(rows), old) for rows in (learn, tune)
    )
    age_all, _, ukc_stats = incumbent.ukc._attach_archival(
        flat._order(pd.concat([learn, tune], ignore_index=True)), pins
    )
    past = turn._formal_clock(
        geometry["venue_dirt_turn"],
        date(2013, 12, 1),
        date.fromisoformat(plan["period"]["results_through"]),
        pins,
    )
    learn, tune = (
        turn.project(
            flat._join(rows, age_all, incumbent.AGE), past, geometry["venue_dirt_turn"]
        )
        for rows in (learn, tune)
    )
    learn_gate, tune_gate = validation._gate(learn), validation._gate(tune)
    history_counts = {
        "training": validation._audit_race_counts(learn, learn_gate),
        "calibration": validation._audit_race_counts(tune, tune_gate),
    }
    gated, calibrate = (
        flat._order(learn.loc[learn_gate]),
        flat._order(tune.loc[tune_gate]),
    )
    roster_columns = ["race_date", "race_id", "horse_number", "horse_id"]
    scoped_keys = {
        name: {
            "first_date": frame.race_date.min(),
            "last_date": frame.race_date.max(),
            "runners": len(frame),
            "races": frame.race_id.nunique(),
            "sorted_runner_key_sha": c.digest(
                frame[roster_columns]
                .sort_values(roster_columns, kind="stable")
                .to_dict("records")
            ),
        }
        for name, frame in (("training", gated), ("calibration", calibrate))
    }
    c.require(
        gated.race_id.nunique() > 500 and calibrate.race_id.nunique() > 100,
        "DIRT_JULY_TURN_EXPERT_CURRENT_DATA_COVERAGE",
    )
    original_hashes = {}
    for name, digest in previous["files"].items():
        path = flat._checked_file(incumbent.OUT / name, digest, pins)
        original_hashes[f"{BASE}/{name}"] = c.file_sha(
            store.write_bytes(f"{BASE}/{name}", path.read_bytes())
        )
    frozen = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "exact_parent_v21_files": original_hashes,
            "existing_independent_byte_reproduction_sha": plan[
                "parent_v21_independent_byte_reproduction_sha"
            ],
            "before_specialist_fits": True,
            "gated_counts": history_counts,
            "ordered_roster_columns": roster_columns,
            "gated_key_receipts": scoped_keys,
        },
        "training_source_sha",
    )
    store.write_json("fit-source.json", frozen)
    print(
        "Verified and copied the exact independently reproduced July v21 control weights",
        flush=True,
    )
    models = {
        group: peer._fit_components(
            gated, calibrate, spec, incumbent.incumbent.STEP, pins
        )
        for group, spec in ((CANDIDATE, new), (DIAGNOSTIC, original))
    }
    diag = {}
    weight_files = dict(original_hashes)
    for group, branches in models.items():
        file_set = diag if group == DIAGNOSTIC else weight_files
        for role, (model, metadata) in branches.items():
            for path in (
                store.write_bytes(
                    f"{group}/{role}/model.txt", model.model_to_string().encode()
                ),
                store.write_json(f"{group}/{role}/model-inputs.json", metadata),
            ):
                file_set[str(path.relative_to(store.root))] = c.file_sha(path)
    splits = {
        role: {
            name: int(dict(zip(model.feature_name(), model.feature_importance()))[name])
            for name in turn.FEATURES
        }
        for role, (model, _) in models[CANDIDATE].items()
    }
    category_dictionary = {
        group: {
            role: c.digest(metadata["cat_maps"])
            for role, (_, metadata) in branches.items()
        }
        for group, branches in models.items()
    }
    c.require(
        all(branch[turn.FEATURES[0]] > 0 for branch in splits.values()),
        "DIRT_JULY_TURN_EXPERT_EXPECTS_LEARNED_DIRECTION_IN_BOTH",
    )
    histories = {
        name: c.file_sha(
            store.write_bytes(
                name, flat._checked_file(incumbent.OUT / name, sha, pins).read_bytes()
            )
        )
        for name, sha in previous["history_files"].items()
    }
    print("Four actual July gated specialist fits stored", splits, flush=True)
    all_weights = _load_weights(
        store.root, (BASE, CANDIDATE, DIAGNOSTIC), plan, {**weight_files, **diag}
    )
    validation_native = _native(store, plan, geometry, all_weights, pins)
    report = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "files": weight_files,
            "diagnostic_files": diag,
            "history_files": histories,
            "support_files": {
                name: c.file_sha(store.root / name)
                for name in (GEOMETRY_FILE, "fit-source.json")
            },
            "frozen_2021_report_sha": HELD_SHA,
            "exact_reference_component_bytes": previous["files"],
            "actual_new_July_specialist_fits": sum(
                len(group) for group in models.values()
            ),
            "gated_training_and_calibration_counts": history_counts,
            "direction_feature_split_counts": splits,
            "shared_gated_training_source_sha": frozen["training_source_sha"],
            "gated_training_and_calibration_key_receipts": scoped_keys,
            "specialist_category_dictionary_shas": category_dictionary,
            "native": validation_native,
            "archived_UKC_ingestion_counts": dict(ukc_stats),
            "serving_activation": False,
            "source_pins": dict(pins),
        },
        "report_sha",
    )
    path = store.write_json("report.json", report)
    load(store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print({"register": register, "fit": fit}[args.action](args.output), flush=True)
