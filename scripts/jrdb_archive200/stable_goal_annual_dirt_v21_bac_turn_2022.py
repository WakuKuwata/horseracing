"""Confirm the fixed BAC turn features on the UKC-age dirt foundation in 2022."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v20_bac_turn_fit_2023 as direction
from . import stable_goal_annual_dirt_v20_soft_surface_2022 as archive
from . import stable_goal_annual_dirt_v20_ukc_age as age
from . import stable_goal_dirt_new_ukc_age_july as july

v20, turn, ukc = direction.v20, direction.turn, age.ukc
c, flat, parent, peer, fitting = v20.c, v20.flat, v20.parent, v20.peer, v20.fitting
KEYS, LABELS, HEADS = v20.KEYS, v20.LABELS, v20.HEADS
CONTROL, CANDIDATE = age.CHALLENGER, "ukc_age_with_physical_dirt_turn"
ARMS = (CONTROL, CANDIDATE)
OUT = archive.OUT.with_name("stable-goal-annual-dirt-v21-bac-turn-2022-20261205-v1")
AGE_SHA = "34532bf62ff6dde577fea2c17d584a81382619acd6cb4776592c6b7c6e9b35c5"
TURN_SHA = "1979a3e1a6c698ca0e6bdb609ddcfef2d5a3e0321fd4bf25472bd06f01041519"
JULY_SHA = "754c7c1d0382cfd800319a85f457fd1ea4b3e405bebf3bc4fff0cb774bf10a52"
ARCHIVE_SHA = "487e234815bdb0cd66a3fbd76107064a1837b503b0dd4afa31d3e0fad2a4d3ec"


def _check_ukc_order(spec, report, pins):
    for part in report["folds"].values():
        roles = []
        for name, digest in part["files"].items():
            if Path(name).name == "model-inputs.json":
                path = archive.protocol._file(age.OUT, name, digest, pins)
                inputs = c.read(path)
                c.require(
                    all(spec[k] == inputs[k] for k in ("numeric", "categorical"))
                    and inputs["reference_offset"] == 0.65,
                    "DIRT_V21_TURN_SAME_SIGNED_UKC_FEATURE_ORDER",
                )
                roles.append(Path(name).parent.name)
        c.require(
            set(roles) == set(parent.adopted.COMPONENTS),
            "DIRT_V21_TURN_UKC_BOTH_COMPONENTS",
        )


def _inputs(store):
    # Recreate the exact official 2022 input and correction scope in scratch;
    # this invokes the signed coverage/provenance checks only, with no fits.
    with TemporaryDirectory(prefix="jrdb-turn-v21-2022-") as scratch:
        base = archive._inputs(ArtifactStore(Path(scratch)))
    prior2022, training, held, people, graph, parity, config, base_spec, pins = base
    for module in (direction, turn, age, ukc, july):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read = flat.production._doc
    age_plan = read(age.OUT / "registration.json", "registration_sha", pins)
    age_result = read(age.OUT / "report.json", "report_sha", pins)
    turn_plan = read(direction.OUT / "registration.json", "registration_sha", pins)
    turn_result = read(direction.OUT / "report.json", "report_sha", pins)
    turn_audit = read(turn.OUT / "coverage-audit.json", "audit_sha", pins)
    ready = read(july.OUT / "report.json", "report_sha", pins)
    c.require(
        prior2022["registration_sha"] == ARCHIVE_SHA
        and age_result["report_sha"] == AGE_SHA
        and age_result["registration_sha"] == age_plan["registration_sha"]
        and turn_result["report_sha"] == TURN_SHA
        and turn_result["registration_sha"] == turn_plan["registration_sha"]
        and turn_result["all_three_before_after_improve"]
        and turn_plan["modern_coverage_audit_sha"] == turn_audit["audit_sha"]
        and turn_audit["source_pins"][str(Path(turn.__file__).resolve())]
        == pins[str(Path(turn.__file__).resolve())]
        and turn_plan["one_candidate"]["exact_added_features"] == list(turn.FEATURES)
        and turn_plan["one_candidate"]["lag_days"] == turn.LAG
        and turn_plan["one_candidate"]["window_days"] == turn.WINDOW
        and turn_plan["one_candidate"]["comparable_distance_metres"]
        == turn.DISTANCE_BAND
        and turn_plan["one_candidate"]["count_shrinkage"] == turn.SHRINK
        and ready["report_sha"] == JULY_SHA
        and ready["frozen_2023_confirmation_sha"] == AGE_SHA
        and not age_result["saved_morning_used"]
        and not turn_result["saved_morning_scores_used"],
        "DIRT_V21_TURN_EXACT_INDEPENDENT_PRIOR_RECIPES",
    )
    config_spec = {**base_spec, "numeric": [*base_spec["numeric"], *ukc.AGE]}
    _check_ukc_order(config_spec, age_result, pins)
    ukc._feature_check()
    training, _, birth_census = ukc._attach_archival(training, pins)
    target = flat._join(held, training[[*KEYS, *ukc.AGE]], ukc.AGE)
    c.require(
        all(
            target[name].notna().any() and target[name].nunique() > 1
            for name in ukc.AGE
        ),
        "DIRT_V21_TURN_2022_REAL_UKC_AGES",
    )
    directions = turn_audit["fixed_pre_training_venue_turn"]
    formal = turn._formal_clock(directions, date(2013, 12, 1), date(2022, 12, 31), pins)
    clock_guard = direction._prove_time_guard(target, formal, directions)
    plan = c.seal(
        {
            "fixed_candidate": "The identical UKC-age v21 two-component dirt recipe plus the two fixed D−7 BAC direction portability features. No change to earlier v20 connection history, training surface weights, stage or calendar settings.",
            "fixed_comparison_calendar": [archive.START, archive.STOP],
            "candidate_selection_independence": "The BAC direction feature and constants were fixed before 2023 scoring, passed the 2023 v20 comparison, and were frozen for this 2022 combination before observations. 2022 has been used for different models, including v20 diagnostics, never to choose this combination, its constants, or this measured comparison.",
            "fixed_v21_age_initial_proof_sha": AGE_SHA,
            "fixed_v21_july_technical_reference_sha": JULY_SHA,
            "fixed_BAC_2023_direction_proof_sha": TURN_SHA,
            "fixed_2022_graph_reference_sha": prior2022["signed_2022_graph"],
            "fixed_2022_v20_reference_registration_sha": ARCHIVE_SHA,
            "fixed_v20_connection_recipe": prior2022["v20_exact_connection_recipe"],
            "matching_UKC_provenance": "Same complete training card, signed UKC originals keyed to the runner's date, compatible official racing-age parity, no known future records; withhold conflicting or unavailable births. Peer means defined within the existing official-age class.",
            "v21_numeric_age_columns": list(ukc.AGE),
            "UKC_source_census": dict(birth_census),
            "UKC_target_age_availability": {
                name: int(target[name].notna().sum()) for name in ukc.AGE
            },
            "fixed_direction_recipe": turn_plan["one_candidate"],
            "fixed_2022_formal_SED_time_guards": clock_guard,
            "frozen_official_2022_fields": prior2022["frozen_2022_fields"],
            "official_2022_census": prior2022["full_paired_2022_census"],
            "fixed_halfyear_folds": prior2022["training_windows"],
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
        target,
        people,
        formal,
        directions,
        graph,
        parity,
        config,
        config_spec,
        pins,
    )


def _fit(store, plan, training, target, people, formal, directions, config, spec, pins):
    def features(rows):
        return turn.project(
            v20.project(peer._project_verified(rows), people), formal, directions
        )

    training, target = features(training), features(target)
    addition = {**spec, "numeric": [*spec["numeric"], *turn.FEATURES]}
    raw_parts, receipts = [], {}
    for bounds in plan["fixed_halfyear_folds"]:
        stamp = bounds["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            training, "flat", bounds, config, training.race_date.max()
        )
        models = {
            arm: peer._fit_components(learn, tune, schema, anchor, pins)
            for arm, schema in ((CONTROL, spec), (CANDIDATE, addition))
        }
        for role in parent.adopted.COMPONENTS:
            left, base = models[CONTROL][role]
            right, candidate = models[CANDIDATE][role]
            c.require(
                left.num_trees() == right.num_trees()
                and candidate["numeric"] == [*base["numeric"], *turn.FEATURES]
                and all(
                    base[k] == candidate[k]
                    for k in ("categorical", "cat_maps", "reference_offset")
                ),
                "DIRT_V21_TURN_ONLY_TWO_NUMERIC_FEATURES_DIFFER",
            )
        rows = fitting._rows_for_fold(target, bounds)
        values = peer._predict(rows, models)
        corrupted = rows.assign(
            **parent.ODDS_PROBES, **dict.fromkeys(v20.ROLES, "synthetic-unused-ID")
        )
        pd.testing.assert_frame_equal(
            values, peer._predict(corrupted, models), check_exact=True
        )
        all_weights = {
            arm: parent._weights_files(
                store,
                stamp,
                arm,
                {role: ([model], meta) for role, (model, meta) in blocks.items()},
            )
            for arm, blocks in models.items()
        }
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "window": bounds,
                "train_last": learn.race_date.max(),
                "calibration_last": tune.race_date.max(),
                "actual_tree_refits": sum(len(blocks) for blocks in models.values()),
                "paired_official_races": rows.race_id.nunique(),
                "direction_supported_runners": int(
                    rows[turn.FEATURES[0]].notna().sum()
                ),
                "both_age_features_available": int(
                    rows[list(ukc.AGE)].notna().all(axis=1).sum()
                ),
                "fit_files": all_weights,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        raw_parts.append(values)
        print(stamp, "four paired v21 trees refit", flush=True)
    return flat._order(pd.concat(raw_parts, ignore_index=True)), receipts


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan,
        training,
        target,
        people,
        formal,
        directions,
        graph,
        parity,
        config,
        spec,
        pins,
    ) = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw, fits = _fit(
        store, plan, training, target, people, formal, directions, config, spec, pins
    )
    with patch.object(archive, "ARMS", ARMS):
        corrected = archive._replay(raw, graph)
    tapes = {
        label: store.write_parquet(f"{label}.parquet", data)
        for label, data in (("raw", raw), ("corrected", corrected))
    }
    scores = {
        label: fitting.measure(data, reference=CONTROL, arms=ARMS)
        for label, data in (("raw", raw), ("corrected", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "frozen_2023_BAC_proof_sha": TURN_SHA,
                "all_three_improved_before_and_after": all(
                    max(x["arms"][CANDIDATE]["delta"].values()) < 0
                    for x in scores.values()
                ),
                "scores": scores,
                "actual_tree_refits": sum(
                    x["actual_tree_refits"] for x in fits.values()
                ),
                "stock_v16_dirt_corrected_reference_bitwise": parity,
                "known_v19_witness_all_corrections_bitwise": True,
                "quote_mutation_bitwise_both_raw_and_all_corrected_stages": True,
                "saved_morning_scored": False,
                "production_writes": False,
                "fit_receipts": {stamp: x["fit_sha"] for stamp, x in fits.items()},
                "direction_supported_runners": sum(
                    x["direction_supported_runners"] for x in fits.values()
                ),
                "both_age_features_available": sum(
                    x["both_age_features_available"] for x in fits.values()
                ),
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
