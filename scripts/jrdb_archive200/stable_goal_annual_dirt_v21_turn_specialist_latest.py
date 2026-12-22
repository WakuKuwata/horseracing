"""Evaluate the frozen 25% dirt directional specialist on the latest archived year."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v21_body_load_latest as paired
from . import stable_goal_annual_dirt_v21_turn_specialist_2021 as frozen


reservoir, stock, july = paired.reservoir, paired.stock, paired.july
c, flat, peer, train, v20 = paired.c, paired.flat, paired.peer, paired.train, paired.v20
KEYS, LABELS, HEADS = paired.KEYS, paired.LABELS, paired.HEADS
CONTROL, GATE_ONLY, CANDIDATE = ARMS = frozen.ARMS
OUT = frozen.OUT.with_name(
    "stable-goal-annual-dirt-v21-turn-specialist-latest-20261205-v1"
)
JULY_SPECIALIST = frozen.OUT.with_name(
    "stable-goal-dirt-new-turn-specialist-july-20261205-v1"
)
JULY_ANCHOR = "2026-07-01"
ORIGIN_SHA = "0078d0821cf4922804e60315901c03e611f04c49699fc3b5a96de46835362219"
BASE_SHA = "4728fda8840604f15eb53fbd9faea82e55c8a303b47699cb18f6b87a5af32310"
SCOPE = ("2025-11-02", "2026-11-02")


def _verified_control(model, model_plan, windows, spec, pins):
    read, checked = flat.production._doc, flat._checked_file
    records = {}
    for period in windows:
        stamp = period["anchor"]
        fit = read(paired.OUT / stamp / "fit-receipt.json", "fit_sha", pins)
        c.require(
            model["fit_receipts"][stamp] == fit["fit_sha"]
            and fit["registration_sha"] == model_plan["registration_sha"]
            and fit["train_last"]
            < fit["calibration_last"]
            <= period["results_through"],
            "DIRT_TURN_LATEST_ACTUAL_PRE_ANCHOR_CONTROL",
        )
        source = fit["files"][paired.CONTROL]
        roles = {}
        for role in frozen.parent.adopted.COMPONENTS:
            files = {
                Path(name).name: checked(paired.OUT / name, digest, pins)
                for name, digest in source.items()
                if Path(name).parent.name == role
            }
            inputs = c.read(files["model-inputs.json"])
            c.require(
                all(inputs[key] == spec[key] for key in ("numeric", "categorical"))
                and inputs["reference_offset"] == 0.65,
                "DIRT_TURN_LATEST_EXACT_V21_PREDICTOR_ORDER",
            )
            if stamp == JULY_ANCHOR:
                for local, released in (
                    ("stage-1.txt", "model.txt"),
                    ("model-inputs.json", "model-inputs.json"),
                ):
                    c.require(
                        c.file_sha(files[local])
                        == c.file_sha(july.OUT / role / released),
                        "DIRT_TURN_LATEST_EXACT_RELEASED_JULY_CONTROL_BYTES",
                    )
            roles[role] = (files["stage-1.txt"], inputs)
        records[stamp] = (fit, roles)
    return records


def _register(store):
    read, table = flat.production._doc, flat.production._table
    pins = reservoir.sources.code_pins(Path(__file__))
    for mod in (
        paired,
        frozen,
        frozen.turn,
        frozen.direction.direction,
        v20,
        july,
        july.ukc,
        peer,
        train,
        reservoir,
        stock,
    ):
        path = Path(mod.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    precursor = read(frozen.OUT / "report.json", "report_sha", pins)
    origin = read(frozen.OUT / "registration.json", "registration_sha", pins)
    directions = read(frozen.turn.OUT / "coverage-audit.json", "audit_sha", pins)
    reserved = read(reservoir.OUT / "report.json", "report_sha", pins)
    certified = read(stock.OUT / "report.json", "report_sha", pins)
    model = read(paired.OUT / "report.json", "report_sha", pins)
    model_plan = read(paired.OUT / "registration.json", "registration_sha", pins)
    released = read(july.OUT / "report.json", "report_sha", pins)
    released_plan = read(july.OUT / "registration.json", "registration_sha", pins)
    gate_map = directions["fixed_pre_training_venue_turn"]
    c.require(
        precursor["report_sha"] == ORIGIN_SHA
        and precursor["registration_sha"] == origin["registration_sha"]
        and not precursor["saved_morning_scored"]
        and precursor["same_day_quote_mutation_bitwise"]
        and origin["fixed_specialist_share"] == frozen.SHARE == 0.25
        and frozen.GATE_DENOMINATOR == 3
        and origin["fixed_direction_availability_sha"] == directions["audit_sha"]
        and origin["fixed_2024_no_outcomes_gate_availability"]["gated_races"] == 763
        and reserved["report_sha"] == paired.RESERVOIR_SHA
        and tuple(reserved["locked_interval_end_exclusive"]) == SCOPE
        and reserved["matched_complete_fields"]["races"] == 1517
        and reserved["matched_complete_fields"]["days"] == 109
        and reserved["matched_complete_fields"]["runners"] == 21522
        and certified["report_sha"] == paired.STOCK_SHA
        and certified["full_bitwise_equality"]
        and certified["certified_reserved_fields"] == 1517
        and not any(
            (
                reserved["candidate_scores_calculated_or_read"],
                certified["new_candidate_scores_or_predictions"],
            )
        )
        and model["report_sha"] == BASE_SHA
        and model["registration_sha"] == model_plan["registration_sha"]
        and model["v21_july_weight_parity"]
        and not model["saved_morning_used"]
        and model_plan["frozen_cohort_sha"]
        == reserved["files"]["immutable-matched-evaluation-keys.parquet"]
        and model_plan["control_july_tree_reference_sha"] == released["report_sha"]
        and released["registration_sha"] == released_plan["registration_sha"],
        "DIRT_TURN_LATEST_FIXED_CANDIDATE_AND_INDEPENDENT_ANNUAL_ROSTER",
    )
    schedule = train.policy()
    windows = [
        train.period(date.fromisoformat(stamp), schedule)
        for stamp in sorted(reserved["semesters"])
    ]
    c.require(
        windows
        == [reserved["semesters"][period["anchor"]]["bounds"] for period in windows]
        == model_plan["configured_halfyear_folds"],
        "DIRT_TURN_LATEST_TRUE_HALF_YEAR_WINDOWS",
    )
    base = train._contracts(pins, flat_recipe=schedule["flat_recipe"])["flat"]
    spec = {
        **base,
        "numeric": [*base["numeric"], *peer.FEATURES, *v20.NEW, *july.AGE],
        "categorical": [
            key for key in base["categorical"] if key not in v20.trial.ROLES
        ],
    }
    features = spec["numeric"] + spec["categorical"]
    c.require(
        features
        == released_plan["predictor_order"]
        == model_plan["control_model_features"]
        and set([*features, *frozen.turn.FEATURES]).isdisjoint(
            frozen.parent.ODDS_PROBES
        ),
        "DIRT_TURN_LATEST_ODDS_EMBARGO",
    )
    for file, digest in released["files"].items():
        flat._checked_file(july.OUT / file, digest, pins)
    comparisons = _verified_control(model, model_plan, windows, spec, pins)
    filename = "immutable-matched-evaluation-keys.parquet"
    eligible = table(reservoir.OUT / filename, reserved["files"][filename], pins)
    plan = c.seal(
        {
            "primary": [CONTROL, CANDIDATE],
            "gate_matched_feature_diagnostic": GATE_ONLY,
            "frozen_prior_recipe_sha": origin["registration_sha"],
            "prior_2021_result_sha": precursor["report_sha"],
            "fixed_direction_map": gate_map,
            "fixed_direction_features": list(frozen.turn.FEATURES),
            "fixed_dirt_runners_per_supported_runner": frozen.GATE_DENOMINATOR,
            "fixed_mixture_share": frozen.SHARE,
            "fixed_rule": origin["fixed_gate"],
            "fixed_specialist_training": origin["fixed_training"],
            "untuned_latest_range": list(SCOPE),
            "latest_use_before_freeze": "Used for distinct body/load tests and archival stock certification; no outcome of this directional gated specialist on this range informed its 2021 design, recipe, or selection. Earlier calendar days feed later chronological anchors only within the established learning / calibration split.",
            "same_annual_rosters_and_stock_coefficients": [
                reserved["report_sha"],
                certified["report_sha"],
            ],
            "same_v21_checkpoint_each_anchor": model["fit_receipts"],
            "released_v21_july": released["report_sha"],
            "external_july_package_fixed_path": str(JULY_SPECIALIST.resolve()),
            "external_july_package_conditions": "Require independently registered unchanged 25% three-runner gate, both paired gated fits with actual July chronology, identical model arrays to a signed technical report and training/gating source equivalence. Do not substitute full-pool BAC-turn models or refit/tune from latest outcomes.",
            "frozen_cohort_sha": reserved["files"][filename],
            "field_counts": {
                key: reserved[key]
                for key in ("official_population", "matched_complete_fields")
            },
            "windows": windows,
            "same_day_market_odds": False,
            "saved_morning_used": False,
            "gate": "All three proper-loss deltas below zero, both raw and after chronological v4–v13, with results by semester and racing-day uncertainty. Diagnostic gate-matched comparison is fixed and not eligible for promotion.",
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, eligible, schedule, base, spec, comparisons, pins


def _inputs(plan, eligible, schedule, contract, pins):
    full, official, _, _ = reservoir.official_scope(pins)
    pd.testing.assert_frame_equal(
        full[KEYS], eligible, check_exact=True, check_dtype=False
    )
    c.require(
        official.race_id.nunique() == 1646 and len(full) == 21522,
        "DIRT_TURN_LATEST_OFFICIAL_SCOPE",
    )
    dates = plan["windows"]
    base, through, _ = v20.v19.incumbent._training_rows(dates[-1], contract, pins)
    train_cards = flat._order(
        pd.concat(
            [
                block
                for fold in dates
                for block in train._split(base, "flat", fold, schedule, through)
            ],
            ignore_index=True,
        ).drop_duplicates(KEYS)
    )
    read_date = date.fromisoformat
    last = read_date(full.race_date.max()) - timedelta(days=frozen.turn.LAG)
    first = read_date(train_cards.race_date.min()) - timedelta(
        days=frozen.turn.LAG + frozen.turn.WINDOW
    )
    clocks = frozen.turn._formal_clock(plan["fixed_direction_map"], first, last, pins)
    connection, role_proof = v20._fit_history(
        {"results_through": last.isoformat()}, pins
    )
    direction_map = plan["fixed_direction_map"]

    def enrich(rows):
        people = v20.trial.project(peer._project_verified(rows), connection)
        aged, _, coverage = july.ukc._attach_archival(people, pins)
        return frozen.turn.project(aged, clocks, direction_map), dict(coverage)

    learning, learning_births = enrich(train_cards)
    target, target_births = enrich(full)
    source = {
        "formal_clock_first": clocks.race_date.min(),
        "formal_clock_last": clocks.race_date.max(),
        "formal_clock_races": clocks.race_id.nunique(),
        "role_source": role_proof,
        "archival_ukc_learning": learning_births,
        "archival_ukc_target": target_births,
        "causal_shift_probe": frozen.direction.direction._prove_time_guard(
            full, clocks, direction_map
        ),
        "target_gate": frozen._audit_race_counts(target, frozen._gate(target)),
    }
    return base, through, learning, target, source


def _bands(base, through, learning, schedule, rules, stock_receipt):
    features = [*peer.FEATURES, *v20.NEW, *july.AGE, *frozen.turn.FEATURES]
    learn, tune = (
        flat._join(arm, learning, features)
        for arm in train._split(base, "flat", rules, schedule, through)
    )
    c.require(
        len(learn) == stock_receipt["train_rows"]
        and len(tune) == stock_receipt["calibration_rows"]
        and learn.race_date.max() == stock_receipt["train_last"]
        and tune.race_date.max() == stock_receipt["calibration_last"],
        "DIRT_TURN_LATEST_SAME_BASELINE_AND_SPECIALIST_TRAINING_SCOPE",
    )
    masks = tuple(frozen._gate(arm) for arm in (learn, tune))
    local_learn, local_tune = (
        flat._order(arm.loc[mask])
        for arm, mask in zip((learn, tune), masks, strict=True)
    )
    c.require(
        local_learn.race_id.nunique() > 500 and local_tune.race_id.nunique() > 100,
        "DIRT_TURN_LATEST_LACKS_SPECIALIST_TRAINING_FIELDS",
    )
    census = {
        key: {
            **frozen._audit_race_counts(full, mask),
            "selected_first": selected.race_date.min(),
            "selected_last": selected.race_date.max(),
            "selected_keys_sha": c.seal(
                {"ordered_keys": selected[KEYS].to_dict("records")},
                "keys_sha",
            )["keys_sha"],
        }
        for key, full, selected, mask in zip(
            ("learning", "calibration"),
            (learn, tune),
            (local_learn, local_tune),
            masks,
            strict=True,
        )
    }
    return local_learn, local_tune, census


def _models(roles):
    return {
        role: (lgb.Booster(model_file=str(path)), meta)
        for role, (path, meta) in roles.items()
    }


def _schema_and_splits(models, spec):
    reasons = {}
    for role, (tree, meta) in models[CANDIDATE].items():
        gate_tree, gate_meta = models[GATE_ONLY][role]
        c.require(
            tree.num_trees() == gate_tree.num_trees() == 82
            and tree.feature_name() == meta["numeric"] + meta["categorical"]
            and gate_tree.feature_name()
            == gate_meta["numeric"] + gate_meta["categorical"]
            and gate_meta["numeric"] == spec["numeric"]
            and meta["numeric"] == [*spec["numeric"], *frozen.turn.FEATURES]
            and all(
                meta[k] == gate_meta[k]
                for k in ("categorical", "cat_maps", "reference_offset")
            ),
            "DIRT_TURN_LATEST_SPECIALIST_SCHEMA_ONLY_LOCKED_DIRECTION_FEATURES",
        )
        gain = dict(zip(tree.feature_name(), tree.feature_importance(), strict=True))
        reasons[role] = {column: int(gain[column]) for column in frozen.turn.FEATURES}
    return reasons


def _predict(cards, models):
    values = frozen._predict(cards, models)
    bad = cards.assign(**frozen.parent.ODDS_PROBES)
    pd.testing.assert_frame_equal(
        values, frozen._predict(bad, models), check_exact=True
    )
    return values


@threadpool_limits.wrap(limits=1)
def early(output):
    store = ArtifactStore(output.resolve())
    plan, eligible, policy, contract, spec, comparisons, pins = _register(store)
    base, through, learning, target, source = _inputs(
        plan, eligible, policy, contract, pins
    )
    source["pins"] = dict(pins)
    store.write_json(
        "source-projection.json",
        c.seal(
            {"registration_sha": plan["registration_sha"], "source": source},
            "sources_sha",
        ),
    )
    specialist = {**spec, "numeric": [*spec["numeric"], *frozen.turn.FEATURES]}
    for fold in plan["windows"]:
        stamp = fold["anchor"]
        fit, roles = comparisons[stamp]
        local_learn, local_tune, census = _bands(
            base, through, learning, policy, fold, fit
        )
        cards = paired.fitting._rows_for_fold(target, fold)
        cohort = {
            "registration_sha": plan["registration_sha"],
            "period": fold,
            "retained_v21_control_fit": fit["fit_sha"],
            "gated_input": census,
            "target_scope": frozen._audit_race_counts(cards, frozen._gate(cards)),
        }
        if stamp == JULY_ANCHOR:
            store.write_json(f"{stamp}/split-proof.json", c.seal(cohort, "split_sha"))
            continue
        models = {
            CONTROL: _models(roles),
            GATE_ONLY: peer._fit_components(
                local_learn, local_tune, spec, date.fromisoformat(stamp), pins
            ),
            CANDIDATE: peer._fit_components(
                local_learn, local_tune, specialist, date.fromisoformat(stamp), pins
            ),
        }
        splits = _schema_and_splits(models, spec)
        files = {
            name: frozen.parent._weights_files(
                store,
                stamp,
                name,
                {role: ([model], meta) for role, (model, meta) in models[name].items()},
            )
            for name in (GATE_ONLY, CANDIDATE)
        }
        rows = _predict(cards, models)
        tape = store.write_parquet(f"{stamp}/paired-forecasts.parquet", rows)
        receipt = c.seal(
            {
                **cohort,
                "actual_specialist_booster_fits": 4,
                "directional_feature_split_counts": splits,
                "specialist_weights": files,
                "frozen_raw_tape_file_sha": c.file_sha(tape),
                "same_day_quote_mutation_bitwise_equal": True,
            },
            "fit_sha",
        )
        store.write_json(f"{stamp}/fit-receipt.json", receipt)
        print(stamp, "four actual frozen specialist fits complete", flush=True)
    return store.root / f"{JULY_ANCHOR}/split-proof.json"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit-early"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    if args.action == "register":
        root = args.output.resolve()
        _register(ArtifactStore(root))
        print(root / "registration.json", flush=True)
    else:
        print(early(args.output), flush=True)
