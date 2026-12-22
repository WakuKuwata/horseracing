"""Run a separately frozen numerical-budget sensitivity of the archive v7 graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_v7_algebra as previous


c, study, prior, v7 = previous.c, previous.study, previous.prior, previous.v7
KEYS, CONTROL = prior.KEYS, prior.CONTROL
OUT = previous.OUT.with_name("stable-goal-hurdle-v7-algebra-20261205-v2")
LOCAL = 1e-12
PROPAGATED = {stage: (int(stage[1:]) - 1) * LOCAL for stage in previous.STAGES}


def _delta(actual, expected, limit):
    widened = np.abs(actual - expected)
    return {
        "max_absolute_difference": float(widened.max()),
        "absolute_tolerance": limit,
        "runners_over_tolerance": int(np.any(widened > limit, axis=1).sum()),
        "passes": bool((widened <= limit).all()),
    }


def _old_roots(store, plan, profile, rows, base, evidence):
    receipt = store.path("annual-v1-root-receipt.json")
    path = store.path("annual-v1-roots.parquet")
    if receipt.is_file():
        source = c.sealed(c.read(receipt), "root_receipt_sha")
        c.require(
            source["registration_sha"] == plan["registration_sha"],
            "HURDLE_V7_SENSITIVITY_ROOT_BINDING",
        )
        tape = prior._table(path, source["prediction_sha"], {})
        study.prior.baseline._align(rows, tape, [*KEYS, *prior.LABELS])
        return prior.replay.old._array(tape, "annual"), 0, source
    annual = previous._annual_reference(profile, rows, base, evidence)
    saved = store.write_parquet(path.name, study._frame(rows, {"annual": annual}))
    source = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "prediction_sha": c.file_sha(saved),
            "reproduced_legacy_roots": len(previous.PERIODS),
        },
        "root_receipt_sha",
    )
    store.write_json(receipt.name, source)
    return annual, len(previous.PERIODS), source


def _direct_stages(rows, propagated, stages, history, witness):
    _, _, _, form, support, shift, collateral = stages
    v4, v5, v6 = previous.v4, previous.v5, previous.v6
    card = rows.assign(venue_code=rows.venue, track_code=3)
    bridge = history["bridge"].bridge_gate(previous.ref._panel(rows, witness["v4"]))
    tests = {
        # A stored v2 archival tape is unavailable; v3 instead checks the exact
        # annual-v1 reproduction and fixed v2 path against the published v3 tape.
        "v3": (propagated["v3"], {}),
        "v4": v4._apply(card, witness["v3"], form, form=history["form"])[:2],
        "v5": v5._apply(rows, witness["v4"], support, projected=history["support"])[:2],
        "v6": v6._apply(rows, witness["v5"], witness["v4"], shift, bridged=bridge)[:2],
        "v7": v7._apply(card, witness["v6"], collateral, history["collateral"])[:2],
    }
    return {
        name: {**_delta(applied, witness[name], LOCAL), "fallback_races": len(fallback)}
        for name, (applied, fallback) in tests.items()
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            previous,
            previous.native,
            previous.v1,
            previous.v2,
            previous.v3,
            previous.v4,
            previous.v5,
            previous.v6,
            previous.v7,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    original_plan = previous._read(
        previous.OUT / "registration.json", "registration_sha", pins
    )
    original_stop = previous._read(previous.OUT / "report.json", "report_sha", pins)
    c.require(
        original_stop["registration_sha"] == original_plan["registration_sha"]
        and original_stop["parity"]["v6"]["passed"] is False
        and "stage_comparisons" not in original_stop,
        "HURDLE_V7_SENSITIVITY_V1_STOP_PRESERVED",
    )
    roster, anchors = previous._expected(pins)
    installed, base, stages, clocks = previous._frozen(pins)
    profile, rows, controls, evidence, canonical = previous._inputs(
        clocks, roster, base, pins
    )
    c.require(
        sorted(set(rows.race_id)) == original_plan["race_ids"]
        and installed["release_sha"] == original_plan["frozen_correction_recipe_sha"],
        "HURDLE_V7_SENSITIVITY_SCOPE_CHANGED",
    )
    plan = c.seal(
        {
            "role": "Sensitivity-only numerical-budget revision, without independent adoption eligibility, pre-event source readiness, or exact historical production meaning.",
            "previous_immutable_failure": original_stop["report_sha"],
            "frozen_stage_recipe": installed["release_sha"],
            "vintage_roots": ["Original chronological annual v1 recipe", prior.CONTROL],
            "races": list(original_plan["race_ids"]),
            "excluded_races": list(original_plan["excluded_race_ids"]),
            "local_stored_anchor_absolute_tolerance": LOCAL,
            "propagated_budget": PROPAGATED,
            "budget_rationale": "Allow one 1e−12 numerical budget unit per nonlinear correction following exact annual v1 probabilities. In v1 closed parity, v4/v5 passed individually and as a chain; v6 from stored v4/v5 was 5.0004e−13 and v7 from stored v6 1.3989e−13. The full chained v6 comparison was 1.26954e−12; no outcome was evaluated in v1.",
            "first_comparison_anchor": "v3 archive tape checks reproducible annual root plus fixed v2 and v3, since no separate archived v2 tape is stored.",
            "archive_limitations": original_plan["prior_time_method"],
            "validation_reuse": original_plan["future_selection_overlap"],
            "all_sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    annual, regenerated, receipt = _old_roots(
        store, plan, profile, rows, base, evidence
    )
    old_steps, _ = previous._apply(rows, annual, stages, controls)
    local = _direct_stages(rows, old_steps, stages, controls, anchors)
    global_parity = {
        name: _delta(old_steps[name], anchors[name], limit)
        for name, limit in PROPAGATED.items()
    }
    print("stored immediate anchors", local, flush=True)
    print("propagated annual graph", global_parity, flush=True)
    passed = all(
        item["passes"] for group in (local, global_parity) for item in group.values()
    )
    base_result = {
        "registration_sha": plan["registration_sha"],
        "annual_vintage_receipt_sha": receipt["root_receipt_sha"],
        "regenerated_annual_roots": regenerated,
        "stored_immediate_anchor_checks": local,
        "propagated_old_graph_checks": global_parity,
        "both_numeric_gates_pass": passed,
        "independent_or_exact_live_archived_races": 0,
        "production_changed": False,
    }
    if not passed:
        return store.write_json(
            "report.json",
            c.seal(
                {
                    **base_result,
                    "result": "Stopped before scoring: numerical parity exceeded its budget.",
                },
                "report_sha",
            ),
        )
    candidate, _ = previous._apply(rows, canonical, stages, controls)
    changed, _ = previous._apply(
        rows.assign(**v7.PRICE_MUTATION), canonical, stages, controls
    )
    for key, values in candidate.items():
        np.testing.assert_array_equal(values, changed[key])
    years = rows.race_date.str[:4]
    panels = {
        "pooled_331": rows.race_date.notna(),
        **{y: years.eq(y) for y in previous.PERIODS},
    }
    results = {
        name: {
            stage: study._score(
                rows.loc[mask], candidate[stage][mask], old_steps[stage][mask]
            )
            for stage in ("v1", *previous.STAGES)
        }
        for name, mask in panels.items()
    }
    tape = study._frame(
        rows,
        {
            **{f"annual_{key}": p for key, p in old_steps.items()},
            **{f"canonical_{key}": p for key, p in candidate.items()},
        },
    )
    p = store.write_parquet("fixed-algebra-predictions.parquet", tape)
    return store.write_json(
        "report.json",
        c.seal(
            {
                **base_result,
                "comparisons": results,
                "same_day_price_mutation_bitwise": True,
                "tape_sha": c.file_sha(p),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    print(run(cli.parse_args().output), flush=True)
