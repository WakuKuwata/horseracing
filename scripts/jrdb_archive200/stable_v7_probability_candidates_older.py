"""Check the promoted research candidates in an earlier chronological replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_v6_weight_grid as dirt
from . import stable_v7_feature_residual as residual
from . import stable_v7_probability_probe as probe
from . import stable_v7_roi_older as older

common, roi, forecast, KEYS = probe.common, probe.roi, probe.forecast, probe.KEYS
STUDY = probe.ROOT / "stable-v7-feature-residual-20261202-v1"
FAMILIES = {"turf": "all", "dirt": "draw_and_weight"}
EARLY = ("2020", "2021")


def _older_panels():
    history = forecast.dirt.t.HISTORY
    reg = roi._sealed(history.with_name("registration.json"), "registration_sha")
    common.require(common.file_sha(history) == reg["sources"][str(history)], "V7_OLD_HISTORY_CHANGED")
    columns = [*KEYS, *forecast.LABELS, "track_code", "distance", "joken_code", *residual.GROUPS["all"]]
    rows = pd.read_parquet(history, columns=columns)
    rows = rows.loc[rows.race_date.str[:4].isin(EARLY)].reset_index(drop=True)
    result = {}
    reports = {}
    for surface, (folder, prefix) in older.SOURCES.items():
        reports[surface] = roi._sealed(folder / "report.json", "report_sha")
        for period in EARLY:
            selected = rows.loc[rows.track_code.eq(probe.SURFACES[surface]) & rows.race_date.str.startswith(period)]
            cols = {f"{prefix}_{k}": h for k, h in zip(forecast.NATIVE, probe.HEADS, strict=True)}
            read = pd.read_parquet(
                roi._pinned(folder, reports[surface], f"{period}/predictions.parquet"), columns=[*KEYS, *cols]
            ).rename(columns=cols)
            full = selected.merge(read, on=KEYS, how="left", validate="one_to_one")
            common.require(len(read) == len(full) and full[probe.HEADS].notna().all().all(), "V7_OLD_KEYS_CHANGED")
            result[surface, period] = probe.Panel(full)
    return result, {s: p["report_sha"] for s, p in reports.items()}, reg["sources"][str(history)]


def _dirt_weight(panel, period, rule, report):
    # Recover the two specialist contributions from the saved v5 and v6 blends.
    frame = panel.rows
    base, anchors, _ = dirt._archival_extra(period, frame, report, {})
    v5, v6 = (anchors[k] for k in (dirt.V5, dirt.V6))
    common.require(
        np.array_equal(v6, panel.p) and frame.joken_code.notna().all(), "V7_OLD_DIRT_ANCHOR_CHANGED"
    )
    weight = np.where(dirt.d._fields(frame, panel.sizes)["short"], 0.25, 0.5)[panel.races, None]
    specialist = base + (v5 - base) / weight
    preceding = specialist + (v6 - v5) / (weight * 0.125)
    panel.check(specialist)
    panel.check(preceding)
    joken = frame.joken_code.astype(str).to_numpy()
    common.require(
        np.array_equal(joken, joken[panel.starts][panel.races]), "V7_OLD_DIRT_ROUTE_CHANGED"
    )
    other = np.isin(joken[panel.starts], ("A1", "05", "10", "16", "OP"))
    active = other[panel.races, None]
    values = base + (weight + rule["outer"] * active) * (
        specialist + (0.125 + rule["preceding"] * active) * (preceding - specialist) - base
    )
    panel.check(values)
    return values


def run(output, dirt_study):
    store = ArtifactStore(output.resolve())
    inputs = roi._sealed(STUDY / "report.json", "report_sha")
    selection = roi._sealed(roi._pinned(STUDY, inputs, "selection.json"), "selection_sha")
    rules = {r["id"]: r for r in json.loads(roi._pinned(STUDY, inputs, "rules.json").read_bytes())}
    blend_report = roi._sealed(dirt_study / "report.json", "report_sha")
    blend_selection = roi._sealed(roi._pinned(dirt_study, blend_report, "selection.json"), "selection_sha")
    blend_id, = blend_report["passes_every_period"]
    blend = next(rule for rule in blend_selection["rules"] if rule["id"] == blend_id)
    common.require(blend["factor"] == "maiden" and blend["branch"] == "low", "V7_OLD_DIRT_RULE_CHANGED")
    panels, source_reports, historical_sha = _older_panels()
    report = {}
    for surface, family in FAMILIES.items():
        training, test = (panels[surface, period] for period in EARLY)
        selected = rules[selection["selected"][surface][family]]
        train_design = residual._design(training, training.rows)[family]
        test_design = residual._design(test, test.rows)[family]
        fit = residual._fit(training, train_design, selected["penalty"])
        values = test.p + selected["share"] * (test._balanced(test_design @ fit) - test.p)
        test.check(values)
        report[surface] = {
            "baseline": probe.accuracy._summarize(test.base),
            "races": len(test.sizes),
            "feature_residual_2020_fit_2021_test": probe._score_values(test, selected, values, detail=True),
        }
    older_results = []
    archive = roi._sealed(dirt.ARCHIVE / "report.json", "report_sha")
    common.require(archive["report_sha"] == source_reports["dirt"], "V7_OLD_DIRT_REPORT_CHANGED")
    for period in EARLY:
        panel = panels["dirt", period]
        values = _dirt_weight(panel, period, blend, archive)
        older_results.append({
            "year": period, "races": len(panel.sizes),
            "result": probe._score_values(
                panel, {**blend, "family": "dirt_specialist_blend"}, values, detail=True,
            ),
        })
    return store.write_json("report.json", common.seal({
        "archived_sources": source_reports, "historical_features_sha": historical_sha,
        "later_research": {"feature_residual": inputs["report_sha"], "dirt_mix": blend_report["report_sha"]},
        "scope": "Families and hyperparameters selected in later research. Linear coefficients refit on 2020 alone for 2021, without look-ahead. Dirt blend uses already frozen weights and old component snapshots.",
        "code_sha": {Path(p).name: common.file_sha(Path(p)) for p in (__file__, residual.__file__, probe.__file__, dirt.__file__)},
        "observed_morning": False, "true_future_holdout": False,
        "feature_results": report, "dirt_blend": older_results,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dirt", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output, args.dirt))
