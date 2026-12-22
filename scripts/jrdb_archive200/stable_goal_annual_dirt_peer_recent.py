"""Replay fixed peer composition through the signed modern dirt correction graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_graph as graph
from . import stable_goal_dirt_new_peer_composition as peer

c, flat, sources = peer.c, peer.flat, graph.sources
KEYS, LABELS, HEADS = peer.KEYS, peer.LABELS, peer.HEADS
OUT = peer.OUT.with_name("stable-goal-annual-dirt-peer-recent-20261205-v1")
YEARS = ("2022", "2023", "2024", "2025")
REPORT_YEARS = ("2024", "2025")


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = sources.code_pins(Path(__file__))
    read, table = flat.production._doc, flat.production._table
    setup = read(peer.OUT / "registration.json", "registration_sha", pins)
    report = read(peer.OUT / "report.json", "report_sha", pins)
    source = read(graph.OUT / "report.json", "report_sha", pins)
    c.require(
        report["registration_sha"] == setup["registration_sha"]
        and report["saved_morning_used"] is False
        and source["same_day_quote_mutation_bitwise"] is True
        and source["saved_morning_used"] is False,
        "DIRT_PEER_RECENT_STUDY_BINDING",
    )
    tape = table(
        peer.OUT / "development.parquet", report["files"]["development.parquet"], pins
    )
    graphite = table(graph.OUT / "predictions.parquet", source["files"]["predictions.parquet"], pins)
    anchors, cards, anchor_sources = sources.anchors(pins, YEARS, graph.CUTOFF)
    old_global = sources.globals_(anchors, pins, REPORT_YEARS)
    stock_refs, reference = sources.references(pins, graph.CUTOFF)
    opponent, formal, corrections = sources.corrections(pins)
    contexts = {}
    for year in REPORT_YEARS:
        panel = graph._scope(anchors[year], tape)
        official = flat._join(panel.rows[KEYS], tape, LABELS)
        pd.testing.assert_frame_equal(panel.rows[[*KEYS, *LABELS]], official, check_exact=True, check_dtype=False)
        contexts[year] = panel
    registration = c.seal(
        {
            "purpose": "Supplemental correction-graph parity and performance on peer candidate development years.",
            "used_for_adoption_judgment": False,
            "date_ceiling_inclusive": graph.CUTOFF,
            "peer_reference": peer.CONTROL,
            "fixed_candidate": peer.CANDIDATE,
            "exact_comparison_races": {
                year: sorted(set(panel.rows.race_id)) for year, panel in contexts.items()
            },
            "exact_comparison_days": {
                year: sorted(set(panel.rows.race_date)) for year, panel in contexts.items()
            },
            "correction_fit_days": {
                year: sorted(set(anchors[str(int(year) - 1)].rows.race_date))
                for year in REPORT_YEARS
            },
            "anchor_sources": anchor_sources,
            "correction_sources": corrections,
            "vintage_references": reference,
            "pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    samples, parity, predictions = [], {}, []
    for year, panel in contexts.items():
        untouched = anchors[year]
        weights = graph._fit(anchors[str(int(year) - 1)], cards, opponent, formal)
        parity[year] = graph._check_parity(
            untouched, graph.apply(untouched, cards, opponent, formal, weights), stock_refs,
        )
        estimates = {}
        stock_global = sources.align(panel, old_global[year], HEADS)
        for arm in peer.ARMS:
            raw = sources.align(panel, tape, [f"{arm}_{head}" for head in HEADS])
            changed = graph.replace_global(panel, cards, stock_global, raw)
            after = graph.apply(changed, cards, opponent, formal, weights)
            mutated = graph.apply(
                changed, cards.assign(**peer.parent.ODDS_PROBES), opponent, formal, weights,
            )
            for stage, value in after.items():
                np.testing.assert_array_equal(value, mutated[stage])
            estimates[arm] = after["v13"]
            if arm == peer.CONTROL:
                expected_raw = sources.align(panel, graphite, [f"raw_{graph.CANDIDATE}_{head}" for head in HEADS])
                expected_corrected = sources.align(panel, graphite, [f"v13_{graph.CANDIDATE}_{head}" for head in HEADS])
                np.testing.assert_array_equal(raw, expected_raw)
                np.testing.assert_allclose(estimates[arm], expected_corrected, rtol=0, atol=1e-12)
        samples.append(graph._compare(panel, estimates[peer.CONTROL], estimates[peer.CANDIDATE], year))
        output_rows = panel.rows[[*KEYS, *LABELS]].copy()
        for arm, values in estimates.items():
            graph._append(output_rows, arm, values)
        predictions.append(output_rows)
    metrics = graph._scores({"corrected_peer_vs_margin50": pd.concat(samples, ignore_index=True)})
    tape_path = store.write_parquet("corrected.parquet", pd.concat(predictions, ignore_index=True))
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "production_style_stock_parity": parity,
                "same_day_odds_mutation_bitwise": True,
                "scores": metrics,
                "files": {tape_path.name: c.file_sha(tape_path)},
                "adoption_confirmation_period": False,
                "saved_morning_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    print(run(p.parse_args().output), flush=True)
