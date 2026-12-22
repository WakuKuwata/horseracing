"""Replay the two fixed turf matchup mechanisms in earlier date-ordered cohorts."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_matchup_graph as graph
from . import stable_v12_turf_juvenile_lineage as turf
from . import stable_v7_dirt_transfer_replay as old22
from . import stable_v7_probability_candidates_older as old

p, c, audit = graph.p, graph.c, graph.audit
ROOT = p.ROOT / "stable-turf-matchup-graph-20261202-v1"
KEYS = graph.KEYS
TWO = ("all_mean", "all_graph")


def _anchors(pins):
    incumbent = audit._sealed(turf.v10.release_path(turf.ROOT), "release_sha", pins)
    _, metadata, raw_manifest = turf.v10.verify_release(turf.ROOT, incumbent)
    raw = turf.serving.artifact_root(turf.ROOT) / "release/form.parquet"
    c.require(
        c.file_sha(raw) == raw_manifest["files"][raw.name], "TURF_MATCHUP_VINTAGE_FORM"
    )
    pins[str(raw)] = raw_manifest["files"][raw.name]
    columns = list(dict.fromkeys([*graph.FORM_COLUMNS, *turf.H.RAW]))
    form = pd.read_parquet(
        raw,
        columns=columns,
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2019-01-01"),
            ("race_date", "<", "2023-01-01"),
        ],
    )
    # Reconstruct the archived baseline's rolling pars from the full prior form.
    clocks = turf.H._clock_facts(
        pd.read_parquet(
            raw,
            columns=[*KEYS, *turf.H.RAW],
            filters=[("track_code", "==", 1), ("race_date", "<", "2023-01-01")],
        ),
        metadata,
    )
    old_panels, sources, cards_sha = old._older_panels()
    expected = {"2020": old_panels["turf", "2020"], "2021": old_panels["turf", "2021"]}
    report = audit._sealed(old22.VINTAGE / "report.json", "report_sha", pins)
    name = "turf/forecasts.parquet"
    expected["2022"] = p.Panel(
        audit._table(old22.VINTAGE / name, report["outputs"][name], pins)
    )
    native = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(native) == cards_sha, "TURF_MATCHUP_VINTAGE_NATIVE")
    pins[str(native)] = cards_sha
    needs = list(dict.fromkeys([*KEYS, *turf.H.CARD]))
    card = pd.read_parquet(
        native,
        columns=needs,
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", "2020-01-01"),
            ("race_date", "<", "2023-01-01"),
        ],
    )
    forecasts = {}
    for year, panel in expected.items():
        cards = panel.rows[KEYS].merge(card, on=KEYS, how="left", validate="one_to_one")
        c.require(
            cards.track_code.eq(1).all() and cards.distance.gt(0).all(),
            "TURF_MATCHUP_VINTAGE_CARD",
        )
        values = turf.H._design(panel, cards, clocks)[0][turf.v10.RECIPE["family"]]
        forecasts[year] = panel, cards, values
    return forecasts, graph._history(form), sources


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): c.file_sha(Path(__file__))}
    parent = audit._sealed(ROOT / "report.json", "report_sha", pins)
    selected = audit._sealed(ROOT / "selection.json", "selection_sha", pins)
    c.require(
        selected["selection_sha"] == parent["selection_sha"],
        "TURF_MATCHUP_VINTAGE_SETTINGS",
    )
    fixed = {k: v for k, v in selected["frozen"].items() if v["family"] in TWO}
    pre, ledger, vintage = _anchors(pins)
    registration = c.seal(
        {
            "release_sha": parent["flat_release_sha"],
            "source_sha": pins,
            "fixed_parent_report_sha": parent["report_sha"],
            "fixed_recipes": fixed,
            "baseline_source_reports": vintage,
            "same_day_odds_used": False,
            "notes": "2024-selected mechanisms are applied retrospectively. Matchup and reconstructed v12-turf-style baseline coefficients are separately re-estimated on the preceding year. These are vintage analogues, not forecasts published in real time.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    results = {}
    for learn, check in (("2020", "2021"), ("2021", "2022")):
        first, training_card, x = pre[learn]
        later, test_card, y = pre[check]
        c.require(
            (
                date.fromisoformat(later.days.min())
                - date.fromisoformat(first.days.max())
            ).days
            > graph.LAG,
            "TURF_MATCHUP_VINTAGE_CHRONOLOGY",
        )
        params = turf.prior.residual._fit(first, x, turf.v10.RECIPE["penalty"])
        train = turf.replay._incumbent(first, x, params)
        test = turf.replay._incumbent(later, y, params)
        train_design, _ = graph._window_features(train, training_card, ledger)
        test_design, coverage = graph._window_features(test, test_card, ledger)
        models = {
            (rule["family"], rule["penalty"]): graph.residual._fit(
                train, train_design[rule["family"]], rule["penalty"]
            )
            for rule in fixed.values()
        }
        mask = np.ones(len(test.sizes), bool)
        for key, q in graph._forecast(test, test_design, fixed, models):
            test.check(q)
            results.setdefault(check, {})[key] = graph.scores._score(
                test, q, mask, detail=True
            )
        print(check, graph._coverage(test, coverage, mask), flush=True)
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "parent_report_sha": parent["report_sha"],
            "flat_release_sha": parent["flat_release_sha"],
            "same_day_odds_used": False,
            "results": results,
            "fixed_recipes": fixed,
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
