"""Verify a whole-field supported directional expert on the sealed 2021 dirt graph."""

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

from . import stable_goal_annual_dirt_connections_corrected as graph
from . import stable_goal_annual_dirt_v21_bac_turn_2022 as direction

turn, age, ukc, v20 = direction.turn, direction.age, direction.ukc, direction.v20
c, flat, parent, peer, fitting = v20.c, v20.flat, v20.parent, v20.peer, v20.fitting
KEYS, LABELS, HEADS = v20.KEYS, v20.LABELS, v20.HEADS
CONTROL, GATE_ONLY, CANDIDATE = (
    age.CHALLENGER,
    "v21_gated_no_direction_25pct",
    "v21_direction_specialist_25pct",
)
ARMS = (CONTROL, GATE_ONLY, CANDIDATE)
OUT = graph.OUT.with_name(
    "stable-goal-annual-dirt-v21-turn-specialist-2021-20261205-v1"
)
SHARE, GATE_DENOMINATOR = 0.25, 3
YEAR = 2021
START, STOP = "2021-01-01", "2022-01-01"
GRAPH_SHA = "7aecb7338548a97e9f5ae2db80ef5eaf63843372c289e81e477058a885d277e3"
NO_OP_SHA = "00fc7ca7a999ddaa9613982bb011f51de3f79504e475a63a51efb4240c6f200f"


def _gate(rows):
    by_race = rows[turn.FEATURES[0]].notna().groupby(rows.race_id, sort=False)
    gate = rows.track_code.eq(2) & (
        GATE_DENOMINATOR * by_race.transform("sum") >= by_race.transform("size")
    )
    c.require(
        gate.groupby(rows.race_id, sort=False).nunique().eq(1).all(),
        "DIRT_TURN_EXPERT_GATE_BREAKS_FIELD",
    )
    return gate


def _project(rows, ledger, formal, directions):
    return turn.project(
        v20.project(peer._project_verified(rows), ledger), formal, directions
    )


def _audit_race_counts(rows, mask):
    return {
        "all_races": rows.race_id.nunique(),
        "all_runners": len(rows),
        "gated_races": rows.loc[mask, "race_id"].nunique(),
        "gated_runners": int(mask.sum()),
        "of_gated_runners_direction_supported": int(
            (mask & rows[turn.FEATURES[0]].notna()).sum()
        ),
    }


def _training_source(pins, directions):
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    source_name = "training_full.parquet"
    rows = table(fitting.OUT / source_name, source["files"][source_name], pins)
    training = flat._order(rows.loc[rows.race_date.lt(STOP)])
    archive_age, _, count = ukc._attach_archival(training, pins)
    old_v20 = read(v20.OUT / "registration.json", "registration_sha", pins)
    with (
        patch.object(direction.archive, "YEAR", YEAR),
        patch.object(direction.archive, "STOP", STOP),
    ):
        people, census = direction.archive._history(old_v20, pins)
    history = turn._formal_clock(
        directions, date(2013, 12, 1), date(YEAR, 12, 31), pins
    )
    return archive_age, people, history, dict(count), census


def _graph_context(pins):
    read, table = flat.production._doc, flat.production._table
    established = read(graph.OUT / "report.json", "report_sha", pins)
    plan = read(graph.OUT / "registration.json", "registration_sha", pins)
    with TemporaryDirectory(prefix="jrdb-2021-turn-expert-") as temp:
        recreated = graph._context(ArtifactStore(Path(temp)))
    replay_plan, anchor, specialists, _, _, _, cards, ratings, incidents = recreated
    c.require(
        established["report_sha"] == GRAPH_SHA
        and established["registration_sha"]
        == plan["registration_sha"]
        == replay_plan["registration_sha"]
        and established["coefficient_fit_cutoff"] < START
        and established["same_day_odds_mutation_bitwise_all_stages"]
        and not established["fallback_fields"]
        and not established["saved_morning_used"],
        "DIRT_TURN_EXPERT_2021_SEALED_GRAPH_AND_TIME",
    )
    pins.update(replay_plan["source_pins"])
    path = "2021-corrected.parquet"
    signed = table(graph.OUT / path, established["files"][path], pins)
    coeff = {
        stage: np.asarray(value["parameters"], dtype=float)
        for stage, value in established["coefficient_fits"].items()
    }
    ledger = graph.upper.incident.prior._ledger(incidents)
    card = graph.upper._input_card(anchor, cards)
    ratings_now = graph.upper.opponent.research._project(card, ratings)
    target, references, *_ = specialists
    early = graph._v7(anchor, target, references)
    parity = {}
    for arm in graph.trial.ARMS:
        corrected, falls = graph.upper._apply(
            coeff, card, early, ratings_now, ledger, arm
        )
        c.require(
            falls == established["fallback_fields"],
            "DIRT_TURN_EXPERT_GRAPH_A_A_FALLBACK",
        )
        parity[arm] = {}
        for stage, values in corrected.items():
            expected = signed[graph.lower.columns(stage, arm)].to_numpy(float)
            np.testing.assert_array_equal(expected, values)
            parity[arm][stage] = float(np.abs(expected - values).max())
    return (
        established,
        anchor,
        target,
        references,
        card,
        ratings_now,
        ledger,
        coeff,
        parity,
    )


def _inputs(store):
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            graph,
            direction,
            age,
            ukc,
            turn,
            v20,
            fitting,
            parent.train,
            parent.margin,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    no_op = read(
        direction.july.OUT.with_name("stable-goal-dirt-new-bac-turn-july-20261205-v2")
        / "native-no-op-diagnostic.json",
        "diagnostic_sha",
        pins,
    )
    direct = read(direction.OUT / "report.json", "report_sha", pins)
    birth = read(age.OUT / "report.json", "report_sha", pins)
    age_live = read(direction.july.OUT / "registration.json", "registration_sha", pins)
    static = read(turn.OUT / "coverage-audit.json", "audit_sha", pins)
    c.require(
        no_op["diagnostic_sha"] == NO_OP_SHA
        and no_op["native_exact_v21_bitwise_all_three"]
        and direct["all_three_improved_before_and_after"]
        and birth["report_sha"] == direction.AGE_SHA
        and not direct["saved_morning_scored"]
        and not birth["saved_morning_used"],
        "DIRT_TURN_EXPERT_FROZEN_REASON_AND_ARCHIVAL_CANDIDATE",
    )
    directions = static["fixed_pre_training_venue_turn"]
    graph_state = _graph_context(pins)
    stock, anchor, *_ = graph_state
    training, league, facts, birth_census, source = _training_source(pins, directions)
    target = flat._join(
        anchor[[*KEYS, *LABELS]],
        training.loc[training.track_code.eq(2)],
        [name for name in training if name not in {*KEYS, *LABELS}],
    )
    pd.testing.assert_frame_equal(
        target[[*KEYS, *LABELS]],
        anchor[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    technical_gate = _gate(turn.project(target, facts, directions))
    cutoff_probe = direction.direction._prove_time_guard(target, facts, directions)
    control_policy = parent.train.policy()
    base = parent.train._contracts(pins, flat_recipe=control_policy["flat_recipe"])[
        "flat"
    ]
    spec = {
        **base,
        "numeric": [*base["numeric"], *peer.FEATURES, *v20.FEATURES.values(), *ukc.AGE],
        "categorical": [name for name in base["categorical"] if name not in v20.ROLES],
    }
    c.require(
        age_live["predictor_order"] == spec["numeric"] + spec["categorical"],
        "DIRT_TURN_EXPERT_REAL_V21_SCHEMA",
    )
    windows = [
        parent.train.period(date(YEAR, month, 1), control_policy) for month in (1, 7)
    ]
    file = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    name = "dirt_archive_full.parquet"
    modern = table(fitting.OUT / name, file["files"][name], pins)
    modern = flat._order(
        modern.loc[
            modern.race_date.str.startswith("2024"), [*KEYS, "distance", "track_code"]
        ]
    )
    modern_facts = turn._formal_clock(
        directions, date(2021, 12, 1), date(2024, 12, 31), pins
    )
    modern_projection = turn.project(modern, modern_facts, directions)
    coverage = _audit_race_counts(modern_projection, _gate(modern_projection))
    c.require(
        coverage["all_races"] == 1678 and coverage["gated_races"] == 763,
        "DIRT_TURN_EXPERT_DESIGN_COHORT_COUNTS",
    )
    plan = c.seal(
        {
            "fixed_hypothesis": "The pooled July fit had no directional splits. Train a separate v21 dirt expert on full fields with enough directional clock support, then mix it into the original v21 probability vector only where the same preregistered support applies.",
            "fixed_gate": "At least one third of runners with paired comparable prior right/left formal clock results, using the existing D−7 730-day 200m other-venue feature.",
            "fixed_specialist_share": SHARE,
            "primary_comparison": [CONTROL, CANDIDATE],
            "diagnostic_only_gate_control": GATE_ONLY,
            "fixed_training": "Full combined flats for the two v21 baseline branches. Both specialists use exactly the same supported complete dirt learn and calibration fields; one changes only the two BAC direction/support columns. Actual Jan/Jul folds for each of three arms. Outside gated fields use identical baseline.",
            "fixed_2024_no_outcomes_gate_availability": coverage,
            "fresh_combination_2021": "Full 2021 was used by different experiments and earlier corrective graph studies, but none of this supported-field specialist's outcomes were used to fix gate, blend or inputs. Gate and mix were fixed solely on previously audited 2024 support and a fixed 25% replacement, before checking candidate performance.",
            "fixed_2021_full_year": [START, STOP],
            "fixed_2021_fields": sorted(target.race_id.unique()),
            "fixed_2021_source_cutoff": stock["coefficient_fit_cutoff"],
            "fixed_2021_graph_sha": stock["report_sha"],
            "candidate_blind_source_graph_exact_by_stage": graph_state[-1],
            "fixed_2021_gated_fields": sorted(
                target.loc[technical_gate, "race_id"].unique()
            ),
            "fixed_2021_official_scope": stock["matched_holdout"],
            "past_clock_time_cutoff_probes": cutoff_probe,
            "UKC_archived_source_counts": birth_census,
            "connection_history_source_census": source,
            "fixed_direction_availability_sha": static["audit_sha"],
            "reference_July_no_op_sha": NO_OP_SHA,
            "evaluation": "All full official whole fields score once on the three heads, with gated scores and gate-matched omit-direction diagnostic carried separately.",
            "chronological_windows": windows,
            "same_day_odds_predictions": False,
            "saved_morning_scores": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        training,
        target,
        league,
        facts,
        directions,
        graph_state,
        control_policy,
        spec,
        pins,
    )


def _predict(rows, models):
    base = peer._predict(rows, {CONTROL: models[CONTROL]})
    selected = _gate(rows)
    local = peer._predict(
        flat._order(rows.loc[selected]),
        {arm: models[arm] for arm in (GATE_ONLY, CANDIDATE)},
    )
    pd.testing.assert_frame_equal(
        rows.loc[selected, KEYS].reset_index(drop=True),
        local[KEYS],
        check_exact=True,
        check_dtype=False,
    )
    all_values = base[[f"{CONTROL}_{h}" for h in HEADS]].to_numpy(float)
    mask = selected.to_numpy(bool)
    for arm in (GATE_ONLY, CANDIDATE):
        mixture = all_values.copy()
        mixture[mask] = (1 - SHARE) * all_values[mask] + SHARE * local[
            [f"{arm}_{h}" for h in HEADS]
        ].to_numpy(float)
        np.testing.assert_array_equal(all_values[~mask], mixture[~mask])
        base = base.assign(**{f"{arm}_{h}": mixture[:, i] for i, h in enumerate(HEADS)})
    return base


def _fit(store, plan, train, held, people, formal, directions, config, spec, pins):
    train, held = (_project(rows, people, formal, directions) for rows in (train, held))
    new = {**spec, "numeric": [*spec["numeric"], *turn.FEATURES]}
    parts, receipts = [], {}
    for bounds in plan["chronological_windows"]:
        stamp = bounds["anchor"]
        anchor = date.fromisoformat(stamp)
        learn, tune = parent.train._split(
            train, "flat", bounds, config, train.race_date.max()
        )
        selected_learn, selected_tune = _gate(learn), _gate(tune)
        local_learn, local_tune = (
            flat._order(learn.loc[selected_learn]),
            flat._order(tune.loc[selected_tune]),
        )
        c.require(
            local_learn.race_id.nunique() > 500 and local_tune.race_id.nunique() > 100,
            "DIRT_TURN_EXPERT_GATE_HAS_REAL_TRAINING",
        )
        models = {
            CONTROL: peer._fit_components(learn, tune, spec, anchor, pins),
            GATE_ONLY: peer._fit_components(
                local_learn, local_tune, spec, anchor, pins
            ),
            CANDIDATE: peer._fit_components(local_learn, local_tune, new, anchor, pins),
        }
        rows = fitting._rows_for_fold(held, bounds)
        forecast = _predict(rows, models)
        pd.testing.assert_frame_equal(
            forecast,
            _predict(rows.assign(**parent.ODDS_PROBES), models),
            check_exact=True,
        )
        files = {
            arm: parent._weights_files(
                store,
                stamp,
                arm,
                {role: ([model], meta) for role, (model, meta) in branches.items()},
            )
            for arm, branches in models.items()
        }
        splits = {
            role: {
                name: int(
                    dict(zip(model.feature_name(), model.feature_importance()))[name]
                )
                for name in turn.FEATURES
            }
            for role, (model, _) in models[CANDIDATE].items()
        }
        receipts[stamp] = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": bounds,
                "actual_tree_fits": sum(len(branches) for branches in models.values()),
                "full_and_gated_learning": _audit_race_counts(learn, selected_learn),
                "full_and_gated_calibration": _audit_race_counts(tune, selected_tune),
                "full_and_gated_evaluation": _audit_race_counts(rows, _gate(rows)),
                "direction_specialist_split_counts": splits,
                "files": files,
            },
            "fit_sha",
        )
        store.write_json(f"fits/{stamp}/receipt.json", receipts[stamp])
        parts.append(forecast)
        print(
            stamp,
            "six matched full and directional specialist models refit",
            flush=True,
        )
    return flat._order(pd.concat(parts, ignore_index=True)), receipts


def _correct(raw, plan, graph_state):
    _, anchor, target, references, card, profiles, ledger, coefficients, _ = graph_state
    pd.testing.assert_frame_equal(
        raw[[*KEYS, *LABELS]],
        anchor[[*KEYS, *LABELS]],
        check_exact=True,
        check_dtype=False,
    )
    with patch.object(graph.trial, "ARMS", ARMS):
        lower = graph._v7(raw, target, references)
    outside = ~raw.race_id.isin(plan["fixed_2021_gated_fields"]).to_numpy(bool)
    vectors, result = {}, raw[[*KEYS, *LABELS]].copy()
    for arm in ARMS:
        forecasts, falls = graph.upper._apply(
            coefficients, card, lower, profiles, ledger, arm
        )
        altered, modified_falls = graph.upper._apply(
            coefficients,
            card.assign(**parent.ODDS_PROBES),
            lower,
            profiles,
            ledger,
            arm,
        )
        c.require(
            not falls and not modified_falls, "DIRT_TURN_EXPERT_UNEXPECTED_FALLBACK"
        )
        for stage, values in forecasts.items():
            np.testing.assert_array_equal(values, altered[stage])
            if vectors:
                np.testing.assert_array_equal(
                    vectors[CONTROL][stage][outside], values[outside]
                )
        vectors[arm] = forecasts
        result = result.assign(
            **{f"{arm}_{head}": forecasts["v13"][:, i] for i, head in enumerate(HEADS)}
        )
    return result


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, train, held, people, formal, directions, graph_state, config, spec, pins = (
        _inputs(store)
    )
    if register_only:
        return store.root / "registration.json"
    raw, receipts = _fit(
        store, plan, train, held, people, formal, directions, config, spec, pins
    )
    corrected = _correct(raw, plan, graph_state)
    paired = {}
    for stage, rows in (("raw", raw), ("corrected", corrected)):
        gated = rows.loc[rows.race_id.isin(plan["fixed_2021_gated_fields"])]
        paired[stage] = {
            "full_official": fitting.measure(rows, reference=CONTROL, arms=ARMS),
            "gated_official": fitting.measure(gated, reference=CONTROL, arms=ARMS),
            "matched_gate_specialist_diagnostic": fitting.measure(
                gated, reference=GATE_ONLY, arms=(GATE_ONLY, CANDIDATE)
            ),
        }
    tapes = {
        name: store.write_parquet(f"{name}.parquet", data)
        for name, data in (("raw", raw), ("corrected", corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "all_three_gains_full_2021_raw_and_corrected": all(
                    max(block["full_official"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for block in paired.values()
                ),
                "scores": paired,
                "actual_full_and_specialist_tree_fits": sum(
                    item["actual_tree_fits"] for item in receipts.values()
                ),
                "same_day_quote_mutation_bitwise": True,
                "non_gate_races_v21_exact_before_and_all_after_stages": True,
                "sealed_graph_same_input_all_stages_max_abs_diff": graph_state[-1],
                "fit_receipts": {
                    stamp: item["fit_sha"] for stamp, item in receipts.items()
                },
                "files": {path.name: c.file_sha(path) for path in tapes.values()},
                "source_pins": dict(pins),
                "saved_morning_scored": False,
                "production_changed": False,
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
