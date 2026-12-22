"""Complete frozen replay after auditing a full-year vectorization roundoff."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v21_turn_specialist_latest_replay as replay


latest, paired, frozen = replay.latest, replay.paired, replay.frozen
c, flat, reservoir, stock = replay.c, replay.flat, replay.reservoir, replay.stock
graph = paired.graph
KEYS, LABELS, HEADS, ARMS = replay.KEYS, replay.LABELS, replay.HEADS, replay.ARMS
CONTROL, GATE_ONLY, CANDIDATE = ARMS
PREVIOUS = "7a220f3957a780a4bac7964f2264cef218f351fbdf8812314c8e3bdd934fb202"
RAW_SHA = "2701310d92d6994ca9777f684f70d1ad7dcfccea38f883edc24439ee27d984b5"
ABSOLUTE_TOLERANCE = 1e-14


def _deviation(a, b):
    values = np.abs(a - b)
    return {
        "changed_entries": int(np.count_nonzero(values)),
        "max_absolute": float(np.max(values, initial=0.0)),
        "max_ulps_from_control": float(
            np.max(
                values / np.spacing(np.maximum(a, np.finfo(float).tiny)), initial=0.0
            )
        ),
    }


def _stage_locality(
    roots, cards, opponent, formal, baseline, alternative, tests, weights
):
    """Retest each implicated field independently, with identical full field inputs."""
    summaries = {}
    for field in sorted(tests):
        mask = roots.race_id.eq(field).to_numpy()
        roster = roots.loc[mask].reset_index(drop=True)
        a, b = baseline.p[mask], alternative.p[mask]
        np.testing.assert_array_equal(a, b)
        first, second = (
            graph.apply(
                reservoir.StockPanel(roster, value), cards, opponent, formal, weights
            )
            for value in (a, b)
        )
        for stage in graph.STAGES:
            np.testing.assert_array_equal(first[stage], second[stage])
        summaries[field] = {
            "runners": len(roster),
            "raw_v7_input_bitwise": True,
            "isolated_all_stages_bitwise": True,
        }
    return summaries


def _annual(raw, supported, pins):
    roots, cards, archived, _ = reservoir.archived_stock(pins)
    roots_before, _ = reservoir.archived_global(roots, pins)
    opponent, formal, _ = reservoir._prior_inputs(pins)
    forecasts, proofs = [], {}
    for year, initial in roots.items():
        reference = archived.loc[archived.race_date.str.startswith(year)].reset_index(
            drop=True
        )
        sample = raw.loc[raw.race_date.str.startswith(year)]
        witness = reference.merge(
            sample[[*KEYS, *LABELS]], on=[*KEYS, *LABELS], validate="one_to_one"
        )
        pd.testing.assert_frame_equal(
            witness[[*KEYS, *LABELS]],
            sample[[*KEYS, *LABELS]].reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
        old = roots_before[year]["data"][HEADS].to_numpy(float)
        panel = reservoir.StockPanel(initial, initial[HEADS].to_numpy(float))
        weights = stock.load_coefficients(int(year), pins=pins)
        with patch.object(graph.dirt.parents, "_panel", stock._panel):
            stock_parity = graph.apply(panel, cards, opponent, formal, weights)
            for column, stage in (("baseline", "v12"), ("candidate", "v13")):
                np.testing.assert_array_equal(
                    stock_parity[stage],
                    reference[[f"{column}_{head}" for head in HEADS]],
                )
            full = initial[KEYS].merge(
                sample, on=KEYS, how="left", validate="one_to_one"
            )
            scored = full[f"{CONTROL}_{HEADS[0]}"].notna().to_numpy()
            untouched = scored & ~full.race_id.isin(supported).to_numpy()
            table = full.loc[scored, [*KEYS, *LABELS]].copy()
            inputs, outputs = {}, {}
            for arm in ARMS:
                switch = old.copy()
                switch[scored] = full.loc[
                    scored, [f"{arm}_{head}" for head in HEADS]
                ].to_numpy(float)
                alternative = graph.replace_global(panel, cards, old, switch)
                stages = graph.apply(alternative, cards, opponent, formal, weights)
                odds = graph.apply(
                    alternative,
                    cards.assign(**frozen.parent.ODDS_PROBES),
                    opponent,
                    formal,
                    weights,
                )
                for stage in stages:
                    np.testing.assert_array_equal(stages[stage], odds[stage])
                inputs[arm], outputs[arm] = alternative, stages
                table[[f"{arm}_{head}" for head in HEADS]] = stages["v13"][scored]
            proofs[year] = {}
            untouched_race_ids = full.loc[untouched, "race_id"].to_numpy()
            for arm in (GATE_ONLY, CANDIDATE):
                np.testing.assert_array_equal(
                    inputs[arm].p[untouched], inputs[CONTROL].p[untouched]
                )
                stats, tests = {}, set()
                for stage in graph.STAGES:
                    a, b = (
                        outputs[CONTROL][stage][untouched],
                        outputs[arm][stage][untouched],
                    )
                    stats[stage] = _deviation(a, b)
                    np.testing.assert_allclose(a, b, atol=ABSOLUTE_TOLERANCE, rtol=0)
                    tests.update(untouched_race_ids[np.any(a != b, axis=1)])
                checked = _stage_locality(
                    initial,
                    cards,
                    opponent,
                    formal,
                    inputs[CONTROL],
                    inputs[arm],
                    tests,
                    weights,
                )
                proofs[year][arm] = {
                    "unchanged_v7_untouched_input_bitwise": True,
                    "stages": stats,
                    "first_nonzero_stage": next(
                        (
                            stage
                            for stage, item in stats.items()
                            if item["changed_entries"]
                        ),
                        None,
                    ),
                    "isolated_batch_roundoff_fields": checked,
                }
        forecasts.append(table)
    return flat._order(pd.concat(forecasts, ignore_index=True)), proofs


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    plan, eligible, policy, contract, _, _, pins = latest._register(store)
    for module in (replay, replay.released):
        pins[str(Path(module.__file__).resolve())] = c.file_sha(module.__file__)
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    earlier = read(store.root / "replay-protocol.json", "protocol_sha", pins)
    c.require(
        earlier["protocol_sha"] == PREVIOUS, "DIRT_TURN_ROUNDOFF_PIN_FIRST_REPLAY"
    )
    raw = table(store.root / "raw.parquet", RAW_SHA, pins)
    recorded_failure = c.seal(
        {
            "original_replay_protocol_sha": PREVIOUS,
            "same_frozen_candidate_raw_parquet": RAW_SHA,
            "original_exit_code": 1,
            "failed_bitwise_guard": "first annual corrected ungated comparison",
            "affected_values_in_failed_comparison": 18,
            "compared_values_in_failed_comparison": 33429,
            "maximum_absolute_difference": 4.440892098500626e-16,
            "candidate_metric_report_written": False,
        },
        "failure_sha",
    )
    store.write_json("first-replay-roundoff-failure.json", recorded_failure)
    protocol = c.seal(
        {
            "original_failure_sha": recorded_failure["failure_sha"],
            "original_registration_sha": plan["registration_sha"],
            "known_stock_stage_12_and_13_tolerance": 0,
            "raw_and_quote_mutation_tolerance": 0,
            "nontarget_reconstructed_full_year_graph_absolute_tolerance": ABSOLUTE_TOLERANCE,
            "single_field_roundoff_locus_requires_all_stages_bitwise": True,
            "explanation": "The archive uses simultaneous full-year numpy matrix operations. Its absolute roundoff criterion applies only to ungated comparisons whose identical root and isolated field outputs are proven. No probability vector, metric gate, candidate rule or live tolerance changes.",
            "sealed_before_corrections_and_metrics": True,
            "sources": dict(pins),
        },
        "protocol_sha",
    )
    store.write_json("roundoff-protocol.json", protocol)
    _, _, _, target, source = latest._inputs(plan, eligible, policy, contract, pins)
    supported = set(target.loc[frozen._gate(target), "race_id"])
    outsider = raw.loc[~raw.race_id.isin(supported)]
    for arm in (GATE_ONLY, CANDIDATE):
        np.testing.assert_array_equal(
            outsider[[f"{CONTROL}_{head}" for head in HEADS]],
            outsider[[f"{arm}_{head}" for head in HEADS]],
        )
    corrected, audit = _annual(raw, supported, pins)
    print(
        "Historical replay stock equality and isolated field roundoff checked",
        flush=True,
    )
    scores, current = {}, {}
    for stage, rows in (("raw", raw), ("corrected", corrected)):
        pd.testing.assert_frame_equal(
            rows[KEYS], eligible, check_exact=True, check_dtype=False
        )
        latest_window = paired.fitting._rows_for_fold(rows, plan["windows"][-1])
        gated = latest_window.loc[latest_window.race_id.isin(supported)]
        delta = np.abs(
            gated[[f"{CANDIDATE}_{head}" for head in HEADS]].to_numpy()
            - gated[[f"{CONTROL}_{head}" for head in HEADS]].to_numpy()
        )
        changed = np.any(delta != 0, axis=1)
        current[stage] = {
            "races": gated.loc[changed, "race_id"].nunique(),
            "runners": int(changed.sum()),
            "max_absolute": float(np.max(delta)),
        }
        scores[stage] = replay._report_slices(
            rows, plan["windows"], supported, source["target_gate"]
        )
    tape = store.write_parquet("corrected.parquet", corrected)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "original_replay_protocol_sha": PREVIOUS,
                "roundoff_protocol_sha": protocol["protocol_sha"],
                "evaluation_inputs": "signed_dated_JRDB_archive_reconstruction",
                "official_archive_coverage": plan["field_counts"],
                "saved_morning_scores_used": False,
                "same_day_quote_mutation_bitwise_raw_and_all_corrected_stages": True,
                "outside_gated_raw_bitwise": True,
                "outside_gated_historical_correction_roundoff_by_stage": audit,
                "stock_v12_v13_bitwise": True,
                "july_fit_receipt": earlier["july_fit_sha"],
                "earlier_fit_receipts": earlier["earlier_fit_shas"],
                "july_independent_gated_keys_match": earlier[
                    "independent_july_split_sha"
                ],
                "july_gated_nonzero_deltas": current,
                "passes_both_pooled_3_head_point_gates": all(
                    max(value["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0
                    for value in scores.values()
                ),
                "scores": scores,
                "files": {"raw.parquet": RAW_SHA, tape.name: c.file_sha(tape)},
                "production_changed": False,
                "source_pins": pins,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=latest.OUT)
    args = cli.parse_args()
    print(run(args.output), flush=True)
