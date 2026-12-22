"""Isolate full-batch correction roundoff on the sealed 2022 v24 expert test."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v24_crowding_expert_2022 as original


latest, c, flat, fit = original.latest, original.c, original.flat, original.fit
frozen, graph, roundoff = original.frozen, original.graph, original.roundoff
KEYS, LABELS, HEADS = original.KEYS, original.LABELS, original.HEADS
CONTROL, OMIT, CANDIDATE = ALL = original.ALL
ARCHIVED_TOLERANCE = 1e-12
PLAN_SHA = "67f0c8fe1137540a80288d2ed9e2b3413481ec1fb2bf89644aea140c8cedf5d0"
FITS = {
    "2022-01-01": "9f2be012698fc3ac49546da0611da688ec26f810310238a19b011fbd4dd0fa64",
    "2022-07-01": "445e2b25f2803232b13917e2d7442115242f3ec9957c4a77aaa6bf27db901c2d",
}


def _verified_roots(
    store, plan, context, expert, exposure, witness, target_features, pins
):
    _, _, target, relations, formal, direction, _, _, _, ordinary, _, _ = context
    prepared = flat._join(
        frozen._project(target, relations, formal, direction),
        target_features,
        [original.crowd.FIELD],
    )
    forecasts = []
    for window in plan["chronological_anchors"]:
        stamp = window["anchor"]
        path = store.root / stamp / "fit-receipt.json"
        record = flat.production._doc(path, "fit_sha", pins)
        c.require(
            record["fit_sha"] == FITS[stamp]
            and record["registration_sha"] == plan["registration_sha"]
            and record["period"] == window
            and record["exact_v24_whole_field_raw"],
            "DIRT_CROWDING_EXPERT_REUSE_UNCHANGED_ACTUAL_FITS",
        )
        models = {}
        for arm in (OMIT, CANDIDATE):
            role_map = {}
            for role in frozen.parent.adopted.COMPONENTS:
                tree = {
                    Path(name).name: flat._checked_file(store.root / name, sha, pins)
                    for name, sha in record["files"][arm].items()
                    if Path(name).parent.name == role
                }
                role_map[role] = tree["stage-1.txt"], c.read(tree["model-inputs.json"])
            models[arm] = latest._models(role_map)
        cards = fit._rows_for_fold(prepared, window)
        baseline = tuple(latest._models(m[stamp]) for m in (ordinary, expert, exposure))
        pred = original._predict(cards, baseline, models)
        original._parity(pred, fit._rows_for_fold(witness["raw.parquet"], window))
        pd.testing.assert_frame_equal(
            pred,
            original._predict(
                cards.assign(**frozen.parent.ODDS_PROBES), baseline, models
            ),
            check_exact=True,
        )
        forecasts.append(pred)
    return flat._order(pd.concat(forecasts, ignore_index=True))


def _convergence_trace(panel, cards, opponent, form, weights):
    """Observe the existing per-field-size batch stop without changing values."""
    panel_type = type(panel)
    production = panel_type._balanced
    calls = []

    def trace(instance, shifts):
        output = np.empty_like(instance.p)
        counts = {}
        for size, keys in instance.rows_by_size.items():
            n = 3 if size == 3 else 4
            wanted = np.array([1, 1, 1, size - 3])[:n]
            mass = np.maximum(instance.mass[keys, :n], 1e-14) * np.exp(shifts[keys, :n])
            for iteration in range(1, 201):
                mass /= mass.sum(axis=2, keepdims=True)
                mass *= wanted[None, None, :] / mass.sum(axis=1, keepdims=True)
                if np.max(np.abs(mass.sum(axis=2) - 1)) < 1e-12:
                    break
            counts[str(size)] = iteration
            output[keys] = np.cumsum(mass, axis=2)[:, :, :3].clip(0, 1)
        exact = production(instance, shifts)
        np.testing.assert_array_equal(output, exact)
        calls.append(counts)
        return exact

    with patch.object(panel_type, "_balanced", trace):
        result = graph.apply(panel, cards, opponent, form, weights)
    return result, calls


def _analyze(raw, sources, inside):
    panel, card, global_, opponent, form, weights = sources
    table = raw[[*KEYS, *LABELS]].copy()
    pd.testing.assert_frame_equal(
        table, panel.rows[[*KEYS, *LABELS]], check_exact=True, check_dtype=False
    )
    outside = ~inside
    root, output, trace = {}, {}, {}
    for lane in ALL:
        updated = graph.sources.align(panel, raw, [f"{lane}_{head}" for head in HEADS])
        root[lane] = graph.replace_global(panel, card, global_, updated)
        output[lane], trace[lane] = _convergence_trace(
            root[lane], card, opponent, form, weights
        )
        altered = graph.apply(
            root[lane],
            card.assign(**frozen.parent.ODDS_PROBES),
            opponent,
            form,
            weights,
        )
        for name in output[lane]:
            np.testing.assert_array_equal(output[lane][name], altered[name])
        table[[f"{lane}_{head}" for head in HEADS]] = output[lane]["v13"]
    examined = {}
    for lane in (OMIT, CANDIDATE):
        np.testing.assert_array_equal(root[lane].p[outside], root[CONTROL].p[outside])
        steps, impacted = {}, set()
        for name in graph.STAGES:
            b, p = output[CONTROL][name][outside], output[lane][name][outside]
            stage = roundoff._deviation(b, p)
            races = set(
                table.loc[outside, "race_id"].to_numpy()[np.any(b != p, axis=1)]
            )
            steps[name] = {**stage, "races": sorted(races)}
            impacted.update(races)
            np.testing.assert_allclose(b, p, atol=ARCHIVED_TOLERANCE, rtol=0)
        with patch.object(graph.dirt.parents, "_panel", roundoff.stock._panel):
            same = roundoff._stage_locality(
                panel.rows,
                card,
                opponent,
                form,
                root[CONTROL],
                root[lane],
                impacted,
                weights,
            )
        examined[lane] = {
            "first_differing_stage": next(
                (name for name, record in steps.items() if record["changed_entries"]),
                None,
            ),
            "outside_v7_input_identical": True,
            "stage_stats": steps,
            "all_races_in_isolation": same,
            "batch_size_convergence_iterations_for_affected_sizes": {
                str(n): [
                    (before.get(str(n)), after.get(str(n)))
                    for before, after in zip(trace[CONTROL], trace[lane], strict=True)
                ]
                for n in sorted({detail["runners"] for detail in same.values()})
            },
        }
    return table, examined


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    plan, context, directional, exposure, witness, _, target_features, pins = (
        original._register(store)
    )
    c.require(
        plan["registration_sha"] == PLAN_SHA,
        "DIRT_CROWDING_EXPERT_SECOND_PROTOCOL_BOUND_TO_SAME_PLAN",
    )
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    traceback = flat._checked_file(
        store.root / "first-correction-failure.txt",
        "9396170889ee413a245c0a458fcea38966e63c85c96eb474884f59879dce21c3",
        pins,
    )
    failure = c.seal(
        {
            "original_registration_sha": PLAN_SHA,
            "original_fit_shas": FITS,
            "captured_traceback_sha": c.file_sha(traceback),
            "original_exit_code": 1,
            "original_absolute_tolerance": roundoff.ABSOLUTE_TOLERANCE,
            "max_old_difference": 9.969802761133906e-14,
            "compared_elements": 44031,
            "outside_elements_over_old_guard": 19,
            "original_guard_trace": "AssertionError: Not equal to tolerance rtol=0, atol=1e-14; Mismatched elements: 19 / 44031 (0.0432%); indexes start [11213,1],[11213,2],[11214,1],[11214,2],[11215,0].",
            "initial_result_or_scores_written": False,
        },
        "failure_sha",
    )
    store.write_json("first-correction-failure.json", failure)
    protocol = c.seal(
        {
            "failure_sha": failure["failure_sha"],
            "original_candidates_and_model_weights": FITS,
            "fixed_archived_annual_numeric_tolerance": ARCHIVED_TOLERANCE,
            "existing_v24_2022_numeric_scope_sha": original.V24_ARCHIVE_SHA,
            "only_allow_roundoff_after_each_implicated_whole_field_exact_at_all_isolated_stages_and_unchanged_input": True,
            "unchanged_raw_actual_v24_comparator_and_daily_odds_remain_bitwise": True,
            "metrics_blocked_until_stage_audit_passes": True,
            "source_pins": dict(pins),
        },
        "protocol_sha",
    )
    store.write_json("archived-numeric-protocol.json", protocol)
    raw = _verified_roots(
        store, plan, context, directional, exposure, witness, target_features, pins
    )
    inside = raw.race_id.isin(plan["frozen_gated_races"]).to_numpy()
    corrected, audit = _analyze(raw, context[8], inside)
    original._parity(corrected, witness["corrected.parquet"])
    store.write_json(
        "archived-numeric-audit.json",
        c.seal(
            {
                "protocol_sha": protocol["protocol_sha"],
                "outside_field_correction_audit": audit,
                "exact_existing_v24_after_graph": True,
            },
            "audit_sha",
        ),
    )
    print(
        "Same v24 correction, source keys, and all affected isolated whole fields verified",
        flush=True,
    )
    scores, data = {}, {}
    for stage, rows in (("raw", raw), ("corrected", corrected)):
        active = rows.loc[inside]
        scores[stage] = {
            "full_decision": fit.measure(
                rows, reference=CONTROL, arms=original.PRIMARY
            ),
            "active_secondary": fit.measure(
                active, reference=CONTROL, arms=original.PRIMARY
            ),
            "gated_specialist_feature_only_diagnostic": fit.measure(
                active, reference=OMIT, arms=(OMIT, CANDIDATE)
            ),
            "all_v24_and_omit_comparison_diagnostic": fit.measure(
                rows, reference=CONTROL, arms=ALL
            ),
            "semesters": {
                window["anchor"]: fit.measure(
                    fit._rows_for_fold(rows, window),
                    reference=CONTROL,
                    arms=original.PRIMARY,
                )
                for window in plan["chronological_anchors"]
            },
        }
        name = f"{stage}.parquet"
        data[name] = c.file_sha(store.write_parquet(name, rows))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": PLAN_SHA,
                "archived_numeric_protocol_sha": protocol["protocol_sha"],
                "all_three_full_year_raw_and_corrected_vs_v24": all(
                    max(block["full_decision"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for block in scores.values()
                ),
                "both_v24_incumbent_specialists_reproduced_raw_and_corrected_bitwise": True,
                "same_day_quote_mutation_bitwise": True,
                "historical_batch_roundoff": audit,
                "existing_eight_tree_fits_reused_without_refitting": FITS,
                "scores": scores,
                "files": data,
                "source_pins": pins,
                "saved_morning_used": False,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=original.OUT)
    args = parser.parse_args()
    print(run(args.output), flush=True)
