"""Read fixed v19/v20 development vintages through the signed dirt correction graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_peer_recent as replay
from . import stable_goal_dirt_new_connection_history as v20

c, flat, graph, sources, fitting = (
    replay.c,
    replay.flat,
    replay.graph,
    replay.sources,
    v20.fitting,
)
KEYS, LABELS, HEADS = replay.KEYS, replay.LABELS, replay.HEADS
OUT = v20.OUT.with_name("stable-goal-annual-dirt-v20-diagnostic-recent-20261205-v1")
YEARS = ("2024", "2025")
CEILING = "2025-11-30"
ANCESTOR = "354258a578ab5b1a6d3052113cd3fae52ea4306bd4616d3fb0ff5041d9f5a1fb"
ARMS = v20.ARMS


def _inputs(store):
    pins = sources.code_pins(Path(__file__))
    for module in (replay, graph, v20, fitting):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    read = flat.production._doc
    reg20 = read(v20.OUT / "registration.json", "registration_sha", pins)
    report20 = read(v20.OUT / "report.json", "report_sha", pins)
    graph_reg = read(graph.OUT / "registration.json", "registration_sha", pins)
    graph_report = read(graph.OUT / "report.json", "report_sha", pins)
    reference = read(replay.OUT / "report.json", "report_sha", pins)
    reference_reg = read(replay.OUT / "registration.json", "registration_sha", pins)
    c.require(
        report20["report_sha"] == ANCESTOR
        and report20["registration_sha"] == reg20["registration_sha"]
        and reg20["diagnostic_periods"] == [int(year) for year in YEARS]
        and report20["quote_and_direct_id_mutation_bitwise"]
        and not report20["saved_morning_evidence_used"]
        and graph_report["registration_sha"] == graph_reg["registration_sha"]
        and reference["registration_sha"] == reference_reg["registration_sha"]
        and not reference["adoption_confirmation_period"]
        and not reference["saved_morning_used"],
        "DIRT_V20_RECENT_DIAGNOSTIC_SOURCE_GRAPH",
    )
    raw_name = "development-raw.parquet"
    raw_file = flat._checked_file(v20.OUT / raw_name, report20["files"][raw_name], pins)
    official = pd.read_parquet(
        raw_file, columns=[*KEYS, *LABELS], filters=[("race_date", "<=", CEILING)]
    )
    anchors, cards, anchor_sources = sources.anchors(pins, replay.YEARS, CEILING)
    stock_refs, reference_sources = sources.references(pins, CEILING)
    globals_ = sources.globals_(anchors, pins, YEARS)
    opponent, form, correction_sources = sources.corrections(pins)
    c.require(
        correction_sources == graph_reg["correction_sources"],
        "DIRT_V20_RECENT_DIAGNOSTIC_CORRECTION_ORIGIN",
    )
    panels = {year: graph._scope(anchors[year], official) for year in YEARS}
    for year, panel in panels.items():
        paired = flat._join(panel.rows[KEYS], official, LABELS)
        pd.testing.assert_frame_equal(
            panel.rows[[*KEYS, *LABELS]], paired, check_exact=True, check_dtype=False
        )
        c.require(
            len(panel.sizes)
            == len(anchors[year].sizes)
            == graph_report["coverage"][year]["races"]
            and set(panel.rows.race_id)
            == set(reference_reg["exact_comparison_races"][year])
            and panel.days.max() <= CEILING
            and panel.rows.place_training_eligible.all(),
            "DIRT_V20_RECENT_DIAGNOSTIC_CERTIFIED_WHOLE_MODERN_FIELDS",
        )
    coeff_path = graph.OUT / "coefficients.json"
    signed_coeff = c.read(
        flat._checked_file(coeff_path, graph_report["files"][coeff_path.name], pins)
    )
    plan = c.seal(
        {
            "purpose": "Supplemental v19-vs-v20 model comparison on archived development years using the modern dirt correction graph. No change to the separately frozen 2023 adoption gate, no new candidate selection or training.",
            "scope": {
                "2024": ["2024-01-01", "2024-12-31"],
                "2025": ["2025-01-01", CEILING],
            },
            "exact_matched_official_races": {
                year: sorted(panel.rows.race_id.unique())
                for year, panel in panels.items()
            },
            "exact_runner_count": {
                year: len(panel.rows) for year, panel in panels.items()
            },
            "correction_training_chronology": {
                year: graph_report["chronology"][year] for year in YEARS
            },
            "frozen_v20_qualification_report_sha": ANCESTOR,
            "signed_stock_graph_report_sha": graph_report["report_sha"],
            "signed_peer_recent_parity_report_sha": reference["report_sha"],
            "anchor_sources": anchor_sources,
            "vintage_reference_sources": reference_sources,
            "same_day_jra_odds_used": False,
            "saved_morning_used": False,
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        raw_file,
        panels,
        cards,
        stock_refs,
        globals_,
        opponent,
        form,
        signed_coeff,
        reference,
        pins,
    )


def _run_graph(
    year, panel, raw, cards, stock, old_global, opponent, form, coefficients
):
    incident = tuple(
        graph.incident.EXPECTED_RULE[k] for k in ("family", "penalty", "mode")
    )
    fixed = graph.Correction(
        np.asarray(coefficients["draw"]),
        np.asarray(coefficients["pace"]),
        np.asarray(coefficients["opponent"]),
        {incident: np.asarray(coefficients["incident"])},
    )
    stock_parity = graph._check_parity(
        panel, graph.apply(panel, cards, opponent, form, fixed), stock
    )
    c.require(
        all(item["bitwise_equal"] for item in stock_parity.values()),
        f"DIRT_V20_RECENT_STOCK_{year}",
    )
    before = panel.rows[[*KEYS, *LABELS]].copy()
    after = before.copy()
    reference = sources.align(panel, old_global, HEADS)
    mutant = cards.assign(**v20.parent.ODDS_PROBES)
    for arm in ARMS:
        forecasts = sources.align(panel, raw, [f"{arm}_{head}" for head in HEADS])
        substituted = graph.replace_global(panel, cards, reference, forecasts)
        fixed_stage = graph.apply(substituted, cards, opponent, form, fixed)
        perturbed = graph.apply(substituted, mutant, opponent, form, fixed)
        for stage, value in fixed_stage.items():
            np.testing.assert_array_equal(value, perturbed[stage])
        graph._append(before, arm, forecasts)
        graph._append(after, arm, fixed_stage["v13"])
    return before, after, stock_parity


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    (
        plan,
        file,
        panels,
        cards,
        stock,
        old_globals,
        opponent,
        form,
        weights,
        reference,
        pins,
    ) = _inputs(store)
    if register_only:
        return store.root / "registration.json"
    raw_all = pd.read_parquet(file, filters=[("race_date", "<=", CEILING)])
    years, all_raw, all_corrected, parity = {}, [], [], {}
    for year, panel in panels.items():
        raw, corrected, parity[year] = _run_graph(
            year,
            panel,
            raw_all,
            cards,
            stock,
            old_globals[year],
            opponent,
            form,
            weights[year],
        )
        c.require(
            parity[year] == reference["production_style_stock_parity"][year],
            "DIRT_V20_RECENT_SAME_GRAPH_ENGINE",
        )
        years[year] = {
            label: fitting.measure(data, reference=v20.CONTROL, arms=ARMS)
            for label, data in (("raw", raw), ("corrected", corrected))
        }
        all_raw.append(raw)
        all_corrected.append(corrected)
    all_raw, all_corrected = (
        flat._order(pd.concat(all_raw, ignore_index=True)),
        flat._order(pd.concat(all_corrected, ignore_index=True)),
    )
    pooled = {
        label: fitting.measure(data, reference=v20.CONTROL, arms=ARMS)
        for label, data in (("raw", all_raw), ("corrected", all_corrected))
    }
    tapes = {
        label: store.write_parquet(f"{label}.parquet", data)
        for label, data in (("raw", all_raw), ("corrected", all_corrected))
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "diagnostic_only": True,
                "unchanged_v20_qualification_only_2023_sha": ANCESTOR,
                "yearly_scores": years,
                "pooled_scores": pooled,
                "stock_parity": parity,
                "same_day_odds_mutation_bitwise_at_all_stages": True,
                "actual_model_fits": 0,
                "saved_morning_used": False,
                "production_changed": False,
                "files": {p.name: c.file_sha(p) for p in tapes.values()},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, register_only=args.action == "register"), flush=True)
