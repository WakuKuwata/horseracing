"""Verify that reliability candidate features replay from pre-race JRDB originals."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_v7_probability_reliability as experiment
from . import stable_v7_residual_morning_parity as parity

common, roi, KEYS = experiment.common, experiment.roi, experiment.KEYS


def run(study, output):
    store = ArtifactStore(output.resolve())
    report = roi._sealed(study / "report.json", "report_sha")
    chosen = roi._sealed(roi._pinned(study, report, "selection.json"), "selection_sha")
    panels = {key[0]: panel for key, panel in experiment.probe._prepared() if key[1] == "morning"}
    data, pins, _ = experiment._source()
    original = data[1]
    production = parity.production
    serving = production.serving
    archive = serving.artifact_root(production.ROOT) / "release/manifest.json"
    release = roi._sealed(archive, "release_sha")
    surface = serving.surface_release_path(production.ROOT)
    table = roi._sealed(surface, "release_sha")
    rates_file = roi._pinned(surface.parent, {"outputs": table["files"]}, "context-rates.parquet")
    rates = pd.read_parquet(rates_file)
    for p in (archive, surface, rates_file, parity.c.MORNING):
        pins[str(p)] = common.file_sha(p)
    manifest = production.rank._manifest(parity.c.MORNING, "jrdb-morning-dataset-v1")
    morning_receipt = roi._sealed(parity.c.REPLAY, "morning_sha")
    common.require(pins[str(parity.c.MORNING)] == morning_receipt["morning_manifest"], "V7_CONTEXT_MORNING_CHANGED")
    days = sorted(set().union(*(set(panel.rows.race_date) for panel in panels.values())))
    members = parity._morning_raw(manifest, days)
    race_ids = set().union(*(set(panel.rows.race_id) for panel in panels.values()))
    records, counts = [], {}
    for stamp in days:
        now = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        day = date.fromisoformat(stamp)
        raw = members[stamp]
        common.require(
            all(production.morning.available(member) <= now for member in raw.values()), "V7_CONTEXT_MEMBER_TOO_LATE"
        )
        rows = production.morning.build_features(day, raw, now)
        rows = rows.loc[rows.race_id.isin(race_ids) & rows.entry_status.eq("started")].reset_index(drop=True)
        rows, history, _, form = production._history_with_form(release, archive, rows, day, now)
        common.require(history == morning_receipt["recent_formal_sources"][stamp], "V7_CONTEXT_SED_VERSIONS_CHANGED")
        rebuilt = parity.shared._hydrate(rows, form, rows[parity.shared.CARD_COLS].iloc[:0], rates)
        records.append(rebuilt[KEYS + list(experiment.FEATURES)])
        counts[stamp] = len(history)
        print("reliability source", stamp, len(rows), flush=True)
    all_rows = pd.concat(records, ignore_index=True)
    column_audit = {}
    for name, panel in panels.items():
        keys = panel.rows[KEYS]
        left = keys.merge(original, on=KEYS, how="left", validate="one_to_one")
        right = keys.merge(all_rows.assign(found=True), on=KEYS, how="left", validate="one_to_one")
        common.require(right.found.notna().all(), "V7_CONTEXT_REBUILD_MISSING")
        stats = parity._diff(left, right, experiment.FEATURES)
        existing = experiment._features(panel, left)[0]
        rebuilt = experiment._features(panel, right)[0]
        column_audit[name] = {
            "races": len(panel.sizes), "runners": len(panel.rows), "raw_columns": stats,
            "design_max_abs_diff": {key: float(np.abs(arr - rebuilt[key]).max()) for key, arr in existing.items()},
        }
    return store.write_json("report.json", common.seal({
        "study_report_sha": report["report_sha"], "candidate_selection_sha": chosen["selection_sha"],
        "source_pins": pins, "recent_formal_receipt_counts": counts,
        "scope": "Original JRDB source parity on historical morning replay; no service activation or new outcomes.",
        "results": column_audit,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.study, args.output))
