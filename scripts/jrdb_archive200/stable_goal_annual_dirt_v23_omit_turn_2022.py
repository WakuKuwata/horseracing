"""Confirm one fixed omission from the gated v23 dirt expert on calendar 2022."""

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

from . import stable_goal_annual_dirt_v21_turn_specialist_latest_roundoff as roundoff
from . import stable_goal_dirt_new_own_reference_form as reference


latest, frozen, signed = roundoff.latest, roundoff.frozen, reference.signed
c, flat, peer, fitting, graph = (
    latest.c,
    latest.flat,
    latest.peer,
    signed.fitting,
    roundoff.graph,
)
KEYS, LABELS, HEADS = latest.KEYS, latest.LABELS, latest.HEADS
V21, CANDIDATE, V23 = ALL = frozen.ARMS
PRIMARY = (V23, CANDIDATE)
OUT = frozen.OUT.with_name("stable-goal-annual-dirt-v23-omit-turn-2022-20261205-v1")
MODERN_SHA = "6e5a12d6b789f9572817c313dfdf6060fca9e7630d5c16cf93235fe6d5d17838"
JULY_SHA = "5e20bc407d597311228e2e1f11ffd3576440b9bfde346e97aa5be6ea4a946166"
POOLED_2022_SHA = "0572c4e234fd5b5b8e599e93423e439b1a49748726d6c80186023abf3c52282b"


def _register(store):
    read = flat.production._doc
    with TemporaryDirectory(prefix="v23-omit-turn-2022-source-") as scratch:
        (
            pooled,
            learn,
            films,
            people,
            history,
            directions,
            corrections,
            parity,
            config,
            spec,
            pins,
        ) = signed._inputs(ArtifactStore(Path(scratch)))
    for module in (latest, frozen, signed, roundoff, reference):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    older_design = read(frozen.OUT / "registration.json", "registration_sha", pins)
    older_evidence = read(frozen.OUT / "report.json", "report_sha", pins)
    modern_design = read(latest.OUT / "registration.json", "registration_sha", pins)
    modern_evidence = read(latest.OUT / "report.json", "report_sha", pins)
    july = read(latest.JULY_SPECIALIST / "report.json", "report_sha", pins)
    witness_plan = {
        "frozen_2022_fields": pooled["frozen_official_2022_fields"],
        "training_windows": pooled["fixed_halfyear_folds"],
        "signed_2022_graph": pooled["fixed_2022_graph_reference_sha"],
    }
    control, witness, witness_sha = reference._reference(witness_plan, spec, pins)
    c.require(
        witness_sha == POOLED_2022_SHA
        and pooled["registration_sha"]
        == read(signed.OUT / "registration.json", "registration_sha", pins)[
            "registration_sha"
        ]
        and set(witness["raw.parquet"])
        == {
            *KEYS,
            *LABELS,
            *(f"{model}_{head}" for model in signed.ARMS for head in HEADS),
        }
        and signed.ARMS == (V21, "ukc_age_with_physical_dirt_turn")
        and not set(PRIMARY).intersection(signed.ARMS)
        and older_evidence["report_sha"] == latest.ORIGIN_SHA
        and older_evidence["registration_sha"] == older_design["registration_sha"]
        and modern_evidence["report_sha"] == MODERN_SHA
        and modern_evidence["registration_sha"] == modern_design["registration_sha"]
        and modern_design["frozen_prior_recipe_sha"] == older_design["registration_sha"]
        and directions == modern_design["fixed_direction_map"]
        and modern_design["fixed_dirt_runners_per_supported_runner"]
        == frozen.GATE_DENOMINATOR
        == 3
        and modern_design["fixed_mixture_share"] == frozen.SHARE == 0.25
        and modern_evidence["july_fit_receipt"] == july["report_sha"] == JULY_SHA
        and set(pooled["fixed_comparison_calendar"]) == {"2022-01-01", "2023-01-01"}
        and films.race_id.nunique() == 1612
        and len(films) == 22650,
        "DIRT_V23_OMIT_TURN_FIXED_PAIR_AND_FRESH_2022_COMPARISON",
    )
    for prior in witness.values():
        pd.testing.assert_frame_equal(
            films[[*KEYS, *LABELS]],
            prior[[*KEYS, *LABELS]],
            check_dtype=False,
            check_exact=True,
        )
    gated = frozen.turn.project(films, history, directions)
    mask = frozen._gate(gated)
    plan = c.seal(
        {
            "fixed_control": V23,
            "fixed_candidate": CANDIDATE,
            "only_change": "Remove exactly these two directional predictors from both gated specialist components. Use the same directional history to gate training, calibration, and predictions, on complete dirt fields with support for at least 1/3 of runners. Keep same 25% mixture and v21 foundation.",
            "removed_from_specialist_predictors": list(frozen.turn.FEATURES),
            "gate_definition": older_design["fixed_gate"],
            "fixed_share": frozen.SHARE,
            "diagnostic_development_excluded_from_adoption": {
                "2021": latest.ORIGIN_SHA,
                "latest_2025_2026": MODERN_SHA,
            },
            "adoption_comparison_period": pooled["fixed_comparison_calendar"],
            "prior_use_of_2022": "Pooled direction vs pooled v21 previously used 2022 and signed the same dated v21 witnesses. It trained both arms on the entire paired flat partition and had no specialist blending or supported-field learn/calibrate subset. The newly fixed gate-trained removal vs direction was never selected on 2022.",
            "full_calendar_roster_census": pooled["official_2022_census"],
            "frozen_whole_field_keys": sorted(films.race_id.unique()),
            "frozen_gate_field_keys": sorted(gated.loc[mask, "race_id"].unique()),
            "actual_halfyear_refits": pooled["fixed_halfyear_folds"],
            "frozen_v21_signed_raw_and_corrected_witness": witness_sha,
            "frozen_annual_graph_sha_and_vintage_parity": [
                pooled["fixed_2022_graph_reference_sha"],
                parity,
            ],
            "current_July_pair_sha": JULY_SHA,
            "history_cutoff_mutation": pooled["fixed_2022_formal_SED_time_guards"],
            "same_day_odds_used": False,
            "saved_morning_used": False,
            "locked_metric_gate": "Omission must reduce all three proper losses vs direction on the full 2022 fields, raw and after corrections. 2021 and latest must not enter the decision metrics. Report paired day 95% intervals.",
            "non_gated_tolerance": "Raw, untouched v7 input, quote changes and isolated field graph must be bitwise. Whole archive ungated correction may differ by <= 1e-14 only after verifying every differing field in exact isolation and recording affected graph stages (previous signed vectorization issue). No live tolerance.",
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        learn,
        films,
        people,
        history,
        directions,
        config,
        spec,
        corrections,
        control,
        witness,
        pins,
    )


def _correct(raw, sources, non_gate):
    panel, cards, old, opponent, form, weights = sources
    result = raw[[*KEYS, *LABELS]].copy()
    pd.testing.assert_frame_equal(
        result, panel.rows[[*KEYS, *LABELS]], check_exact=True, check_dtype=False
    )
    stages_by_arm, models = {}, {}
    for arm in ALL:
        base = graph.sources.align(panel, raw, [f"{arm}_{head}" for head in HEADS])
        model = graph.replace_global(panel, cards, old, base)
        stages = graph.apply(model, cards, opponent, form, weights)
        bad = graph.apply(
            model, cards.assign(**frozen.parent.ODDS_PROBES), opponent, form, weights
        )
        for stage in graph.STAGES:
            np.testing.assert_array_equal(stages[stage], bad[stage])
        stages_by_arm[arm], models[arm] = stages, model
        result[[f"{arm}_{head}" for head in HEADS]] = stages["v13"]
    audit = {}
    for arm in PRIMARY:
        np.testing.assert_array_equal(models[V21].p[non_gate], models[arm].p[non_gate])
        mismatches, stats = set(), {}
        for stage in graph.STAGES:
            first, second = (
                stages_by_arm[name][stage][non_gate] for name in (V21, arm)
            )
            stats[stage] = roundoff._deviation(first, second)
            np.testing.assert_allclose(
                first, second, atol=roundoff.ABSOLUTE_TOLERANCE, rtol=0
            )
            mismatches.update(
                result.loc[non_gate, "race_id"].to_numpy()[
                    np.any(first != second, axis=1)
                ]
            )
        with patch.object(graph.dirt.parents, "_panel", roundoff.stock._panel):
            isolated = roundoff._stage_locality(
                panel.rows,
                cards,
                opponent,
                form,
                models[V21],
                models[arm],
                mismatches,
                weights,
            )
        audit[arm] = {
            "full_tape_difference_by_stage": stats,
            "same_input_and_isolated_exact": isolated,
        }
    return result, audit


@threadpool_limits.wrap(limits=1)
def run(output, register_only):
    store = ArtifactStore(output.resolve())
    (
        plan,
        learn,
        target,
        roles,
        history,
        directions,
        config,
        spec,
        graph_sources,
        control,
        witness,
        pins,
    ) = _register(store)
    if register_only:
        return store.root / "registration.json"
    training, held = (
        frozen._project(rows, roles, history, directions) for rows in (learn, target)
    )
    candidates = {
        V23: {**spec, "numeric": [*spec["numeric"], *frozen.turn.FEATURES]},
        CANDIDATE: spec,
    }
    blocks, receipts = [], {}
    for fold in plan["actual_halfyear_refits"]:
        stamp = fold["anchor"]
        learning, calibrate = frozen.parent.train._split(
            training, "flat", fold, config, training.race_date.max()
        )
        gated_learn, gated_tune = tuple(
            flat._order(rows.loc[frozen._gate(rows)]) for rows in (learning, calibrate)
        )
        c.require(
            gated_learn.race_id.nunique() > 500 and gated_tune.race_id.nunique() > 100,
            "DIRT_V23_OMIT_TURN_SUFFICIENT_GATED_TRAINING",
        )
        models = {
            V21: latest._models(control[stamp]),
            **{
                arm: peer._fit_components(
                    gated_learn, gated_tune, schema, date.fromisoformat(stamp), pins
                )
                for arm, schema in candidates.items()
            },
        }
        splits = latest._schema_and_splits(models, spec)
        cards = fitting._rows_for_fold(held, fold)
        raw = latest._predict(cards, models)
        reference._parity(raw, fitting._rows_for_fold(witness["raw.parquet"], fold))
        blocks.append(raw)
        files = {
            name: frozen.parent._weights_files(
                store,
                stamp,
                name,
                {
                    component: ([tree], metadata)
                    for component, (tree, metadata) in models[name].items()
                },
            )
            for name in PRIMARY
        }
        receipt = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": fold,
                "gated_learning_through": gated_learn.race_date.max(),
                "gated_calibration_through": gated_tune.race_date.max(),
                "gated_learning_races": gated_learn.race_id.nunique(),
                "gated_calibration_races": gated_tune.race_id.nunique(),
                "raw_v21_bitwise_witness": True,
                "actual_new_specialist_models": 4,
                "direction_splits": splits,
                "files": files,
            },
            "fit_sha",
        )
        store.write_json(f"{stamp}/fit-receipt.json", receipt)
        receipts[stamp] = receipt["fit_sha"]
        print(stamp, "four same-gate specialist refits complete", flush=True)
    raw = flat._order(pd.concat(blocks, ignore_index=True))
    non_gate = ~raw.race_id.isin(plan["frozen_gate_field_keys"]).to_numpy()
    np.testing.assert_array_equal(non_gate, ~frozen._gate(held).to_numpy())
    for arm in PRIMARY:
        np.testing.assert_array_equal(
            raw.loc[non_gate, [f"{arm}_{h}" for h in HEADS]],
            raw.loc[non_gate, [f"{V21}_{h}" for h in HEADS]],
        )
    corrected, roundoff_proof = _correct(raw, graph_sources, non_gate)
    reference._parity(corrected, witness["corrected.parquet"])
    score, files = {}, {}
    for stage, data in (("raw", raw), ("corrected", corrected)):
        score[stage] = {
            "full": fitting.measure(data, reference=V23, arms=PRIMARY),
            "gated": fitting.measure(data.loc[~non_gate], reference=V23, arms=PRIMARY),
            "semesters": {
                fold["anchor"]: fitting.measure(
                    fitting._rows_for_fold(data, fold), reference=V23, arms=PRIMARY
                )
                for fold in plan["actual_halfyear_refits"]
            },
            "v21_ancillary_comparison": fitting.measure(data, reference=V21, arms=ALL),
        }
        path = store.write_parquet(f"{stage}.parquet", data)
        files[path.name] = c.file_sha(path)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "all_three_improve_raw_and_corrected_vs_v23": all(
                    max(layer["full"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for layer in score.values()
                ),
                "decision_uses_only_2022": True,
                "actual_new_specialist_model_fits": 4 * len(receipts),
                "signed_v21_witness_bitwise_raw_and_corrected": True,
                "ungated_raw_identical_and_corrected_locality": roundoff_proof,
                "same_day_quote_mutation_bitwise_all": True,
                "saved_morning_scores_used": False,
                "scores": score,
                "fit_receipts": receipts,
                "files": files,
                "source_pins": pins,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "fit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(run(args.output, args.action == "register"), flush=True)
