"""Compare a strictly supported dirt SED crowding expert with the archived v24."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v23_crowding_latest as crowd
from . import stable_goal_annual_dirt_v23_documented_exposure_2022 as exposure


latest, c, flat, frozen = crowd.latest, crowd.c, crowd.flat, crowd.frozen
peer, fit, distance = crowd.peer, crowd.fit, crowd.distance
graph, roundoff = crowd.common.graph, crowd.common.previous
KEYS, LABELS, HEADS = crowd.KEYS, crowd.LABELS, crowd.HEADS
V23 = exposure.CONTROL
CONTROL, OMIT, CANDIDATE = ALL = (
    exposure.CANDIDATE,
    "v24_same_gate_crowding_feature_omitted",
    "v24_gated_crowding_expert",
)
PRIMARY = (CONTROL, CANDIDATE)
OUT = crowd.OUT.with_name(
    "stable-goal-annual-dirt-v24-crowding-expert-2022-20261205-v1"
)
V24_ARCHIVE_SHA = "87bb12a4638708fde1a92da646ee4d809905f9d7ad9661dc0f8418a26651208c"
POOLED_NO_OP_SHA = "4d2fa2c6ff42402af82c25695e76d390c9745ceb3bec7d0e280d0e4f62edc28d"
SHARE = 0.25


def _archive(control, spec, pins):
    read, table = flat.production._doc, flat.production._table
    signed = read(exposure.OUT / "report.json", "report_sha", pins)
    binding = read(exposure.OUT / "registration.json", "registration_sha", pins)
    c.require(
        signed["report_sha"] == V24_ARCHIVE_SHA
        and control["registration_sha"]
        == binding["registration_sha"]
        == signed["registration_sha"]
        and signed["v23_bitwise_raw_and_corrected"]
        and signed["same_day_quotes_mutation_unchanged"]
        and signed["total_2022_races"] == 1612
        and not signed["saved_morning_used"],
        "DIRT_CROWDING_EXPERT_EXACT_DATED_V24_WITNESS",
    )
    exposure_curves = {}
    for bounds in control["actual_halfyear_fits"]:
        anchor = bounds["anchor"]
        receipt = read(exposure.OUT / anchor / "fit-receipt.json", "fit_sha", pins)
        c.require(
            signed["fit_receipts"][anchor] == receipt["fit_sha"]
            and receipt["registration_sha"] == binding["registration_sha"]
            and receipt["learn_latest"]
            < receipt["calibration_latest"]
            <= bounds["results_through"]
            and receipt["two_real_candidate_fits"],
            "DIRT_CROWDING_EXPERT_LOCKED_V24_NOVICE_COMPONENTS_BY_ANCHOR",
        )
        curve = {}
        for role in frozen.parent.adopted.COMPONENTS:
            files = {
                Path(name).name: flat._checked_file(exposure.OUT / name, sha, pins)
                for name, sha in receipt["model_files"].items()
                if Path(name).parent.name == role
            }
            layout = c.read(files["model-inputs.json"])
            c.require(
                all(layout[k] == spec[k] for k in ("numeric", "categorical")),
                "DIRT_CROWDING_EXPERT_V24_NOVICE_SCHEMA_UNCHANGED",
            )
            curve[role] = files["stage-1.txt"], layout
        exposure_curves[anchor] = curve
    proof = {
        file: table(exposure.OUT / file, signed["files"][file], pins)
        for file in ("raw.parquet", "corrected.parquet", "activated-field-keys.parquet")
    }
    return exposure_curves, proof


def _count(rows):
    selected = rows.loc[crowd._support(rows)]
    return {
        "races": selected.race_id.nunique(),
        "runners": len(selected),
        "nonzero_feature_rows": int(selected[crowd.FIELD].ne(0).sum()),
        "small_fields": selected.loc[
            selected.field_size.le(crowd.SMALL), "race_id"
        ].nunique(),
        "large_fields": selected.loc[
            selected.field_size.ge(crowd.LARGE), "race_id"
        ].nunique(),
        "first": selected.race_date.min(),
        "last": selected.race_date.max(),
    }


def _register(store):
    with TemporaryDirectory(prefix="v24-crowding-2022-") as scratch:
        control, context, directional, _ = exposure._register(
            ArtifactStore(Path(scratch))
        )
    (
        original,
        training,
        evaluated,
        people,
        clocks,
        geometry,
        rules,
        spec,
        correction,
        pooled,
        _,
        pins,
    ) = context
    for mod in (crowd, distance, exposure, exposure.gate, exposure.witness, frozen):
        pins[str(Path(mod.__file__).resolve())] = c.file_sha(mod.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read = flat.production._doc
    old_research = read(crowd.OUT / "registration.json", "registration_sha", pins)
    old_result = read(crowd.OUT / "report.json", "report_sha", pins)
    c.require(
        old_result["report_sha"] == POOLED_NO_OP_SHA
        and old_research["registration_sha"] == old_result["registration_sha"]
        and old_research["single_feature"] == crowd.FIELD
        and not old_result["full_cohort_1517_all_three_improved_raw_and_corrected"]
        and not old_result["current_July_archive_delta"]["raw"]["races"],
        "DIRT_CROWDING_EXPERT_POOLED_RECIPE_IS_EXACT_NO_OP",
    )
    novice, witness = _archive(control, spec, pins)
    for file in ("raw.parquet", "corrected.parquet"):
        pd.testing.assert_frame_equal(
            witness[file][[*KEYS, *LABELS]],
            evaluated[[*KEYS, *LABELS]],
            check_exact=True,
            check_dtype=False,
        )
    raw_columns = [*KEYS, "track_code", "distance", "field_size"]
    first = date.fromisoformat(training.race_date.min()) - timedelta(
        days=crowd.LAG + crowd.WINDOW
    )
    last = date.fromisoformat(evaluated.race_date.max())
    program = crowd._program(first, last, pins)
    history, source = crowd._settled_history(
        program, distance._form(first, last - timedelta(days=crowd.LAG), pins)
    )
    train_cov = crowd.project(training[raw_columns], program, history)
    target_cov = crowd.project(evaluated[raw_columns], program, history, census=True)
    rendered = crowd._observe(target_cov)
    c.require(
        rendered["supported_fields"] == 552
        and rendered["size_and_class_exact_declared_fields"]
        == rendered["fields"]
        == 1612,
        "DIRT_CROWDING_EXPERT_PRE_DECLARED_2022_PRIMARY_SCOPE",
    )
    directional_cards = frozen.turn.project(evaluated, clocks, geometry)
    pd.testing.assert_frame_equal(
        target_cov[KEYS], directional_cards[KEYS], check_exact=True
    )
    overlap = crowd._support(target_cov)
    has_direction = frozen._gate(directional_cards).to_numpy()
    has_novice = exposure.gate.applies(directional_cards).to_numpy()
    np.testing.assert_array_equal(
        has_novice & has_direction, np.zeros(len(overlap), dtype=bool)
    )
    c.require(
        set(directional_cards.loc[has_novice, "race_id"])
        == set(witness["activated-field-keys.parquet"].race_id),
        "DIRT_CROWDING_EXPERT_KNOWN_V24_ORIGINAL_ROUTES",
    )
    scopes = {}
    for period in control["actual_halfyear_fits"]:
        learn, tune = frozen.parent.train._split(
            training, "flat", period, rules, training.race_date.max()
        )
        learn, tune = (
            flat._join(rows, train_cov, [crowd.FIELD]) for rows in (learn, tune)
        )
        evidence = {"learning": _count(learn), "calibration": _count(tune)}
        c.require(
            evidence["learning"]["races"] >= 2000
            and evidence["calibration"]["races"] >= 500,
            "DIRT_CROWDING_EXPERT_ENOUGH_USABLE_DATA_FOR_FIXED_SPEC",
        )
        scopes[period["anchor"]] = evidence
    plan = c.seal(
        {
            "primary_comparison": PRIMARY,
            "matched_training_only_diagnostic": OMIT,
            "fixed_before_any_current_scores": True,
            "fixed_evaluation_period": control["calendar"],
            "use_of_prior_periods": "2024 was input feasibility, the newest crowding test was pooled v23 and a certified no-op, not a basis to choose constants. The 2022 window was used for different earlier methods including v24 control qualification, never to select this crowding specialist or its rule. Only the frozen 2022 paired outcomes decide this experiment.",
            "exact_v24_archived_model_basis": V24_ARCHIVE_SHA,
            "original_feature_specification": old_research["registration_sha"],
            "previous_different_pooled_recipe": POOLED_NO_OP_SHA,
            "fixed_sources": [
                old_research["frozen_class_and_trip_rule"],
                old_research["frozen_formula"],
                old_research["full_past_actual_starter_condition"],
                old_research["current_size_and_class"],
            ],
            "fixed_scope": "Train and calibrate both new specialist arms on identical complete dirt races where at least one runner has a nonzero frozen feature. In evaluation apply exactly the same predicate; fixed specialist share 25% of final v24 root on eligible fields. Untouched v24 root remains the other 75%, both directional and exposure experts stay exactly composed within it. Outside gate copy v24.",
            "scope_duplicate_diagnostics": {
                "direction_overlap": target_cov.loc[
                    overlap & has_direction, "race_id"
                ].nunique(),
                "documented_exposure_overlap": target_cov.loc[
                    overlap & has_novice, "race_id"
                ].nunique(),
                "neither_existing_specialist": target_cov.loc[
                    overlap & ~(has_direction | has_novice), "race_id"
                ].nunique(),
            },
            "frozen_gated_races": sorted(target_cov.loc[overlap, "race_id"].unique()),
            "source_counts": rendered,
            "frozen_official_whole_field_keys": control["whole_fields"],
            "frozen_official_census": control["official_census"],
            "annual_correction_graph": control["current_v23_2022_legacy_graph"],
            "chronological_anchors": control["actual_halfyear_fits"],
            "predeclared_actual_learn_calibration_support": scopes,
            "formal_source_proof": source,
            "later_history_and_target_only_poison_probe": crowd._cutoff(
                evaluated, program, history
            ),
            "frozen_metrics_gate": "All three full 2022 proper losses must improve in the paired raw root and after common corrections, candidate vs exact v24. Omit arm is purely diagnostic, not a substitute. Active fields and paired day 95% intervals reported.",
            "no_same_day_odds_features": True,
            "no_saved_morning_scores": True,
            "pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return plan, context, directional, novice, witness, train_cov, target_cov, pins


def _parity(records, witness):
    columns = [*KEYS, *LABELS, *(f"{CONTROL}_{head}" for head in HEADS)]
    pd.testing.assert_frame_equal(
        records[columns], witness[columns], check_exact=True, check_dtype=False
    )


def _predict(rows, immutable, specialist):
    core, directional, exposure_model = immutable
    with patch.object(distance, "ARMS", (V23,)):
        current = distance._predict(rows, {V23: core}, directional)
    v24 = current[[f"{V23}_{head}" for head in HEADS]].to_numpy(float, copy=True)
    applies = exposure.gate.applies(rows).to_numpy()
    selected = flat._order(rows.loc[applies])
    original = peer._predict(selected, {CONTROL: exposure_model})
    pd.testing.assert_frame_equal(
        selected[KEYS], original[KEYS], check_dtype=False, check_exact=True
    )
    v24[applies] = (1 - exposure.gate.MIX) * v24[
        applies
    ] + exposure.gate.MIX * original[[f"{CONTROL}_{head}" for head in HEADS]].to_numpy(
        float
    )
    support = crowd._support(rows).to_numpy()
    active = flat._order(rows.loc[support])
    change = peer._predict(active, specialist)
    pd.testing.assert_frame_equal(
        active[KEYS], change[KEYS], check_dtype=False, check_exact=True
    )
    forecast = {CONTROL: v24}
    for axis in (OMIT, CANDIDATE):
        values = v24.copy()
        values[support] = (1 - SHARE) * v24[support] + SHARE * change[
            [f"{axis}_{head}" for head in HEADS]
        ].to_numpy(float)
        np.testing.assert_array_equal(values[~support], v24[~support])
        forecast[axis] = values
    return current[[*KEYS, *LABELS]].assign(
        **{
            f"{axis}_{head}": values[:, i]
            for axis, values in forecast.items()
            for i, head in enumerate(HEADS)
        }
    )


def _stage_replay(raw, sources, unsupported):
    panel, cards, global_, opponent, form, weights = sources
    pred = raw[[*KEYS, *LABELS]].copy()
    pd.testing.assert_frame_equal(
        pred, panel.rows[[*KEYS, *LABELS]], check_exact=True, check_dtype=False
    )
    odds = cards.assign(**frozen.parent.ODDS_PROBES)
    outcomes, roots, checks = {}, {}, {}
    for arm in ALL:
        replaced = graph.sources.align(panel, raw, [f"{arm}_{head}" for head in HEADS])
        roots[arm] = graph.replace_global(panel, cards, global_, replaced)
        computed = graph.apply(roots[arm], cards, opponent, form, weights)
        noisy = graph.apply(roots[arm], odds, opponent, form, weights)
        for step in graph.STAGES:
            np.testing.assert_array_equal(computed[step], noisy[step])
        outcomes[arm] = computed
        pred[[f"{arm}_{head}" for head in HEADS]] = computed["v13"]
    for arm in (OMIT, CANDIDATE):
        np.testing.assert_array_equal(
            roots[CONTROL].p[unsupported], roots[arm].p[unsupported]
        )
        possible = set()
        stats = {}
        for step in graph.STAGES:
            first, second = (
                outcomes[CONTROL][step][unsupported],
                outcomes[arm][step][unsupported],
            )
            stats[step] = roundoff._deviation(first, second)
            np.testing.assert_allclose(
                first, second, atol=roundoff.ABSOLUTE_TOLERANCE, rtol=0
            )
            possible.update(
                pred.loc[unsupported, "race_id"].to_numpy()[
                    np.any(first != second, axis=1)
                ]
            )
        with patch.object(graph.dirt.parents, "_panel", roundoff.stock._panel):
            isolated = roundoff._stage_locality(
                panel.rows,
                cards,
                opponent,
                form,
                roots[CONTROL],
                roots[arm],
                possible,
                weights,
            )
        checks[arm] = {
            "stage_differences": stats,
            "isolated_each_field_exact": isolated,
        }
    return pred, checks


@threadpool_limits.wrap(limits=1)
def run(output, register_only):
    store = ArtifactStore(output.resolve())
    (
        plan,
        context,
        directional,
        exposure_models,
        witness,
        train_features,
        target_features,
        pins,
    ) = _register(store)
    if register_only:
        return store.root / "registration.json"
    _, train, held, roles, clocks, geometry, config, spec, corrections, pooled, _, _ = (
        context
    )
    source_frames = (
        flat._join(
            frozen._project(data, roles, clocks, geometry), history, [crowd.FIELD]
        )
        for data, history in ((train, train_features), (held, target_features))
    )
    train, held = source_frames
    templates = {
        OMIT: spec,
        CANDIDATE: {**spec, "numeric": [*spec["numeric"], crowd.FIELD]},
    }
    all_predictions, receipts = [], {}
    for period in plan["chronological_anchors"]:
        stamp = period["anchor"]
        learn, tune = frozen.parent.train._split(
            train, "flat", period, config, train.race_date.max()
        )
        scope = {"learning": _count(learn), "calibration": _count(tune)}
        c.require(
            scope == plan["predeclared_actual_learn_calibration_support"][stamp],
            "DIRT_CROWDING_EXPERT_FROZEN_SAME_GATED_TRAIN_AND_CALIBRATE",
        )
        gated_learn, gated_tune = (
            flat._order(data.loc[crowd._support(data)]) for data in (learn, tune)
        )
        c.require(
            gated_learn.race_date.max()
            < gated_tune.race_date.max()
            <= period["results_through"],
            "DIRT_CROWDING_EXPERT_NO_POST_ANCHOR_FITS",
        )
        admitted = {
            name: peer._fit_components(
                gated_learn, gated_tune, schema, date.fromisoformat(stamp), pins
            )
            for name, schema in templates.items()
        }
        splits = {}
        for role, (model, metadata) in admitted[CANDIDATE].items():
            comparator, other = admitted[OMIT][role]
            c.require(
                model.num_trees() == comparator.num_trees()
                and metadata["numeric"] == [*other["numeric"], crowd.FIELD]
                and all(
                    metadata[key] == other[key]
                    for key in ("categorical", "cat_maps", "reference_offset")
                ),
                "DIRT_CROWDING_EXPERT_DIAGNOSTIC_ONLY_ONE_FEATURE_DIFFERENCE",
            )
            splits[role] = int(
                dict(
                    zip(model.feature_name(), model.feature_importance(), strict=True)
                )[crowd.FIELD]
            )
        base = tuple(
            latest._models(weights[stamp])
            for weights in (pooled, directional, exposure_models)
        )
        cards = fit._rows_for_fold(held, period)
        predictions = _predict(cards, base, admitted)
        _parity(predictions, fit._rows_for_fold(witness["raw.parquet"], period))
        pd.testing.assert_frame_equal(
            predictions,
            _predict(cards.assign(**frozen.parent.ODDS_PROBES), base, admitted),
            check_exact=True,
        )
        all_predictions.append(predictions)
        files = {
            name: frozen.parent._weights_files(
                store,
                stamp,
                name,
                {role: ([tree], metadata) for role, (tree, metadata) in arm.items()},
            )
            for name, arm in admitted.items()
        }
        fit_receipt = c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "period": period,
                "gated_learn_calibrate_match": scope,
                "real_direction_v23_and_novice_v24_trees_held_fixed": True,
                "exact_v24_whole_field_raw": True,
                "new_fits": 4,
                "crowding_predictor_tree_splits": splits,
                "files": files,
            },
            "fit_sha",
        )
        store.write_json(f"{stamp}/fit-receipt.json", fit_receipt)
        receipts[stamp] = fit_receipt["fit_sha"]
        print(
            stamp,
            "four gated candidate and diagnostic fits complete, exact v24 raw reference",
            flush=True,
        )
    raw = flat._order(pd.concat(all_predictions, ignore_index=True))
    inside = raw.race_id.isin(plan["frozen_gated_races"]).to_numpy()
    np.testing.assert_array_equal(inside, crowd._support(held).to_numpy())
    after, isolation = _stage_replay(raw, corrections, ~inside)
    _parity(after, witness["corrected.parquet"])
    metrics, files = {}, {}
    for name, rows in (("raw", raw), ("corrected", after)):
        active = rows.loc[inside]
        metrics[name] = {
            "full_decision": fit.measure(rows, reference=CONTROL, arms=PRIMARY),
            "active_secondary": fit.measure(active, reference=CONTROL, arms=PRIMARY),
            "gated_specialist_feature_only_diagnostic": fit.measure(
                active, reference=OMIT, arms=(OMIT, CANDIDATE)
            ),
            "all_v24_and_omit_comparison_diagnostic": fit.measure(
                rows, reference=CONTROL, arms=ALL
            ),
            "semesters": {
                p["anchor"]: fit.measure(
                    fit._rows_for_fold(rows, p), reference=CONTROL, arms=PRIMARY
                )
                for p in plan["chronological_anchors"]
            },
        }
        file = f"{name}.parquet"
        files[file] = c.file_sha(store.write_parquet(file, rows))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "all_three_full_year_raw_and_corrected_vs_v24": all(
                    max(block["full_decision"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for block in metrics.values()
                ),
                "both_v24_incumbent_specialists_reproduced_raw_and_corrected_bitwise": True,
                "unchanged_scope_raw_exact_all_corrections_audit": isolation,
                "same_day_quote_mutation_bitwise": True,
                "new_tree_count": 4 * len(receipts),
                "three_stage_results": metrics,
                "fit_receipts": receipts,
                "files": files,
                "source_pins": pins,
                "saved_morning_used": False,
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
