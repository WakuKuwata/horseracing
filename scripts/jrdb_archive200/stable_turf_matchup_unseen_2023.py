"""Replay one frozen JRDB turf matchup recipe on its previously unscored 2023 cohort."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_matchup_graph as graph
from . import stable_turf_matchup_graph_vintages as vintage
from . import stable_v12_v4_depth_calibration as baseline

p, c, audit = graph.p, graph.c, graph.audit
KEYS, HEADS = p.KEYS, p.HEADS
RECIPE = {"family": "all_mean", "penalty": 0.025, "share": 0.8}
RULE = "6966e969854b002f7ff25cc11d523d3465c6ca420fad1052757540e917b790ed"
COEFFICIENT_KEY = ("all_mean", 0.025)
PERIODS = ("2022", "2023")
CONTROL = "2022_rolling_refit_2023"
SENSITIVITY = "2024_coefficients_2023"


def _field_keys(panel):
    return set(panel.rows[KEYS[:2]].itertuples(index=False, name=None))


def _rule_sources(pins):
    directory = vintage.ROOT
    previous = audit._sealed(directory / "report.json", "report_sha", pins)
    selection = audit._sealed(directory / "selection.json", "selection_sha", pins)
    original = audit._sealed(directory / "registration.json", "registration_sha", pins)
    past_dir = p.ROOT / "stable-turf-matchup-graph-vintages-20261202-v1"
    old = audit._sealed(past_dir / "report.json", "report_sha", pins)
    c.require(
        previous["registration_sha"]
        == selection["registration_sha"]
        == original["registration_sha"]
        and previous["selection_sha"] == selection["selection_sha"]
        and previous["frozen"][RULE]
        == selection["frozen"][RULE]
        == original["book"][RULE]
        == old["fixed_recipes"][RULE]
        == RECIPE
        and old["parent_report_sha"] == previous["report_sha"]
        and c.digest(RECIPE) == RULE
        and not any(x["same_day_odds_used"] for x in (previous, original, old)),
        "TURF_MATCHUP_UNSEEN_RULE_CHANGED",
    )
    c.require(
        c.file_sha(Path(graph.__file__))
        == original["source_sha"][str(Path(graph.__file__))],
        "TURF_MATCHUP_UNSEEN_GRAPH_CHANGED",
    )
    coefs = np.asarray(selection["coefficients"]["all_mean:0.025"], dtype=float)
    c.require(
        coefs.shape == (3, 4) and np.isfinite(coefs).all(),
        "TURF_MATCHUP_UNSEEN_COEFFICIENTS",
    )
    return previous, selection, old, coefs


def _archived(pins):
    clock = vintage.turf.v10
    clock_release = audit._sealed(
        clock.release_path(vintage.turf.ROOT), "release_sha", pins
    )
    frozen_clock, metadata, raw_manifest = clock.verify_release(
        vintage.turf.ROOT, clock_release
    )
    raw = vintage.turf.serving.artifact_root(vintage.turf.ROOT) / "release/form.parquet"
    c.require(
        c.file_sha(raw) == raw_manifest["files"][raw.name],
        "TURF_MATCHUP_UNSEEN_FORM_HASH",
    )
    pins[str(raw)] = raw_manifest["files"][raw.name]
    clock_rows = pd.read_parquet(
        raw,
        columns=[*KEYS, *clock.research.RAW],
        filters=[("track_code", "==", 1), ("race_date", "<", "2024-01-01")],
    )
    clocks = clock.research._clock_facts(clock_rows, metadata)
    raw_graph = pd.read_parquet(
        raw,
        columns=list(graph.FORM_COLUMNS),
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2021-01-01"),
            ("race_date", "<", "2024-01-01"),
        ],
    )
    ledger = graph._history(raw_graph)
    report22 = audit._sealed(vintage.old22.VINTAGE / "report.json", "report_sha", pins)
    path22 = "turf/forecasts.parquet"
    train = p.Panel(
        audit._table(vintage.old22.VINTAGE / path22, report22["outputs"][path22], pins)
    )
    cache = audit._sealed(p.INPUT / "report.json", "report_sha", pins)
    cached_registration = audit._sealed(
        p.INPUT / "registration.json", "registration_sha", pins
    )
    c.require(
        cache["registration_sha"] == cached_registration["registration_sha"]
        and cached_registration["market_prices_at_target_used"] is False,
        "TURF_MATCHUP_UNSEEN_2023_ANCHOR_POLICY",
    )
    path23 = "2023/forecasts.parquet"
    native = p.forecast.dirt.t.HISTORY
    c.require(
        c.file_sha(native) == cache["sources"][str(native)],
        "TURF_MATCHUP_UNSEEN_NATIVE_HASH",
    )
    pins[str(native)] = cache["sources"][str(native)]
    cards = pd.read_parquet(
        native,
        columns=list(dict.fromkeys([*KEYS, *clock.research.CARD])),
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2022-01-01"),
            ("race_date", "<", "2024-01-01"),
        ],
    )
    test = p.Panel(
        audit._table(p.INPUT / path23, cache["outputs"][path23], pins).merge(
            cards[KEYS], on=KEYS, validate="one_to_one"
        )
    )
    c.require(
        test.days.min().startswith("2023")
        and test.days.max().startswith("2023")
        and len(test.sizes) == cache["periods"]["2023"]["turf_races"]
        and train.days.min().startswith("2022")
        and date.fromisoformat(test.days.min()) - date.fromisoformat(train.days.max())
        >= timedelta(days=graph.LAG),
        "TURF_MATCHUP_UNSEEN_CHRONOLOGY",
    )
    pairs = []
    for panel in (train, test):
        target = panel.rows[KEYS].merge(
            cards, on=KEYS, validate="one_to_one", how="left"
        )
        c.require(
            target.track_code.eq(1).all() and target.distance.gt(0).all(),
            "TURF_MATCHUP_UNSEEN_CARD",
        )
        design = clock.research._design(panel, target, clocks)[0][
            clock.RECIPE["family"]
        ]
        pairs.append((target, design))
    return train, test, pairs, ledger, frozen_clock


def _predict(panel, design, weights):
    ((_, values),) = graph._forecast(
        panel, design, {RULE: RECIPE}, {COEFFICIENT_KEY: weights}
    )
    panel.check(values)
    return values


def _score(panel, values):
    all_races = np.ones(len(panel.sizes), bool)
    changed = np.logical_or.reduceat(
        np.abs(values - panel.p).max(axis=1) > 1e-12, panel.starts
    )
    whole = graph.scores._score(panel, values, all_races, detail=True)
    return {
        "all_3_improve": max(whole["delta"].values()) < 0,
        "whole": whole,
        "changed_only": graph.scores._score(panel, values, changed, detail=True),
        "fields_changed": int(changed.sum()),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): c.file_sha(Path(path))
        for path in (__file__, graph.__file__, vintage.__file__)
    }
    prior, selected, old, frozen = _rule_sources(pins)
    base_route, already_scored, _, _ = graph._inputs(pins)
    c.require(
        prior["flat_release_sha"] == base_route["release_sha"],
        "TURF_MATCHUP_UNSEEN_ROUTE",
    )
    morning, morning_x, _ = already_scored["morning"]
    morning_values = _predict(morning, morning_x, frozen)
    saved = audit._table(
        vintage.ROOT / "morning-vectors.parquet", prior["morning_vectors_sha"], pins
    )
    evidence = saved.loc[saved.candidate.eq(RULE)].reset_index(drop=True)
    pd.testing.assert_frame_equal(morning.rows[KEYS], evidence[KEYS], check_dtype=False)
    np.testing.assert_array_equal(morning.p, baseline._p(evidence, "v12"))
    np.testing.assert_array_equal(morning_values, baseline._p(evidence, "candidate"))
    early, recent, pairs, ledger, frozen_clock = _archived(pins)
    test_keys = _field_keys(recent)
    overlap = {
        name: len(test_keys & _field_keys(panel))
        for name, (panel, _, _) in already_scored.items()
    }
    for season in sorted(old["results"]):
        overlap[f"previous_vintage_{season}"] = int(
            sum(day.startswith(season) for day, _ in test_keys)
        )
    c.require(not any(overlap.values()), "TURF_MATCHUP_UNSEEN_OVERLAP")
    registration = c.seal(
        {
            "rule_sha": RULE,
            "rule": RECIPE,
            "flat_release_sha": base_route["release_sha"],
            "previous_report_sha": prior["report_sha"],
            "previous_selection_sha": selected["selection_sha"],
            "older_replay_sha": old["report_sha"],
            "frozen_h1_2024_coefficients_sha": c.digest(frozen.tolist()),
            "frozen_h1_2024_coefficients": frozen.tolist(),
            "saved_morning_exact": True,
            "prior_cohort_overlap": overlap,
            "same_day_odds_used": False,
            "source_sha": pins,
            "test": "Full 2023 turf cohort, JRDB original archive and seven day result lag. No candidate retuning.",
            "dated_comparisons": {
                CONTROL: "Fixed recipe. Lower references used rolling archived v7 and the upper incumbent and candidate layers were separately fit in 2022.",
                SENSITIVITY: "Use exact frozen H1-2024 candidate coefficients and production clock coefficients on 2023. Descriptive because parameters come from later periods.",
            },
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    (train_card, train_clock), (test_card, test_clock) = pairs
    rolling_clock = graph.residual._fit(
        early, train_clock, vintage.turf.v10.RECIPE["penalty"]
    )
    train = vintage.turf.replay._incumbent(early, train_clock, rolling_clock)
    own_design, _ = graph._window_features(train, train_card, ledger)
    rolling = graph.residual._fit(
        train, own_design[RECIPE["family"]], RECIPE["penalty"]
    )
    result, vectors = {}, {}
    for tag, weights, clock_weights in (
        (CONTROL, rolling, rolling_clock),
        (SENSITIVITY, frozen, frozen_clock),
    ):
        panel = vintage.turf.replay._incumbent(recent, test_clock, clock_weights)
        design, counts = graph._window_features(panel, test_card, ledger)
        candidate = _predict(panel, design, weights)
        displaced = test_card.assign(win_odds=1.01, place_odds=998.0, market_rank=1)
        changed, _ = graph._window_features(panel, displaced, ledger)
        np.testing.assert_array_equal(candidate, _predict(panel, changed, weights))
        frame = panel.rows[[*KEYS, *p.forecast.LABELS, *HEADS]].copy()
        for i, name in enumerate(HEADS):
            frame[f"candidate_{name}"] = candidate[:, i]
        path = store.write_parquet(f"{tag}.parquet", frame)
        vectors[tag] = c.file_sha(path)
        result[tag] = _score(panel, candidate) | {
            "coverage": graph._coverage(panel, counts, np.ones(len(panel.sizes), bool)),
            "eval_first": str(panel.days.min()),
            "eval_last": str(panel.days.max()),
        }
        print(tag, result[tag]["whole"], flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "rule_sha": RULE,
                "rule": RECIPE,
                "flat_release_sha": base_route["release_sha"],
                "same_day_odds_used": False,
                "synthetic_quote_mutation_invariant": True,
                "source_sha": pins,
                "registration_sha": registration["registration_sha"],
                "predictions": vectors,
                "results": result,
                "prior_cohort_overlap": overlap,
                "saved_morning_exact": True,
                "limits": [
                    "The 2023 fields are unscored by this matchup recipe. They have appeared in unrelated work.",
                    "Historical source content is reconstructed as of the result-history lag. Original morning receipt times are unproven.",
                    "Only the 2022-refit route is chronologically ordered. Fixed 2024 coefficients applied backward are descriptive.",
                ],
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
