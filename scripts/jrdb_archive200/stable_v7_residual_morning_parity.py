"""Rehearse candidate inputs from original JRDB morning members without publishing."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_release as shared
from . import stable_forecast as production
from . import stable_v7_feature_residual as residual
from . import stable_v7_probability_probe as probe
from . import stable_v7_residual_adoption_review as adoption

common, roi, KEYS = probe.common, probe.roi, probe.KEYS
c = residual.forecast.c


def _morning_raw(manifest, days):
    selected = defaultdict(dict)
    required = production.KINDS
    by_id = {
        ref["source_id"]: (day, kind, ref)
        for day in days
        for kind, ref in manifest["days"][day]["morning_sources"].items()
        if kind in required
    }
    for member in production.candidate_sources.morning_members(production.ROOT, required, lambda _: False):
        entry = by_id.get(member.source_id)
        if entry is None:
            continue
        day, kind, ref = entry
        common.require(
            day == member.day.isoformat() and kind == member.kind
            and production.morning.reference(member) == ref,
            "V7_PARITY_MORNING_RECEIPT_CHANGED",
        )
        selected[day][kind] = member
    common.require(all(set(selected[d]) == required for d in days), "V7_PARITY_MORNING_MEMBERS_MISSING")
    return selected


def _diff(left, right, columns):
    stats = {}
    for name in columns:
        one = left[name].to_numpy(dtype=float, na_value=np.nan)
        other = right[name].to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(one) & np.isfinite(other)
        stats[name] = {
            "original_present": int(np.isfinite(one).sum()),
            "rebuilt_present": int(np.isfinite(other).sum()),
            "missingness_mismatches": int((np.isfinite(one) != np.isfinite(other)).sum()),
            "changed": int((~np.isclose(one, other, atol=1e-10, rtol=1e-10, equal_nan=True)).sum()),
            "max_abs_difference_joint": float(np.abs(one[finite] - other[finite]).max(initial=0.0)),
        }
    return stats


def run(output):
    store = ArtifactStore(output.resolve())
    rules, coeff, study = adoption._frozen_rules()
    matrices, pins = residual._feature_inputs()
    expected = matrices["morning"]
    sessions = {k[0]: p for k, p in probe._prepared() if k[1] == "morning"}
    days = sorted(set(expected.race_date) & set().union(*(set(p.rows.race_date) for p in sessions.values())))
    manifest = production.rank._manifest(c.MORNING, "jrdb-morning-dataset-v1")
    saved = roi._sealed(c.REPLAY, "morning_sha")
    common.require(common.file_sha(c.MORNING) == saved["morning_manifest"], "V7_PARITY_MANIFEST_CHANGED")
    members = _morning_raw(manifest, days)
    serving = production.serving
    historical_path = serving.artifact_root(production.ROOT) / "release/manifest.json"
    historical = roi._sealed(historical_path, "release_sha")
    surface_path = serving.surface_release_path(production.ROOT)
    surface = roi._sealed(surface_path, "release_sha")
    for path in (historical_path, surface_path, c.MORNING):
        pins[str(path)] = common.file_sha(path)
    rates_path = roi._pinned(surface_path.parent, {"outputs": surface["files"]}, "context-rates.parquet")
    rates = pd.read_parquet(rates_path)
    pins[str(rates_path)] = common.file_sha(rates_path)
    rebuilt = defaultdict(list)
    formal = {}
    targets = {
        surface: set(panel.rows.race_id)
        for surface, panel in sessions.items()
    }
    for stamp in days:
        day = date.fromisoformat(stamp)
        as_of = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        inputs = members[stamp]
        common.require(
            all(production.morning.available(item) <= as_of for item in inputs.values()),
            "V7_PARITY_BAD_CUTOFF",
        )
        morning = production.morning.build_features(day, inputs, as_of)
        for name, races in targets.items():
            rows = morning.loc[
                morning.race_id.isin(races) & morning.entry_status.eq("started")
            ].reset_index(drop=True)
            if rows.empty:
                continue
            if name == "turf":
                rows, history, _, form = production._history_with_form(
                    historical, historical_path, rows, day, as_of
                )
                common.require(history == saved["recent_formal_sources"][stamp], "V7_PARITY_RECENT_RESULTS_CHANGED")
                # The extra card features from the dirt helper are outside the residual allowlist.
                rows = shared._hydrate(rows, form, rows[shared.CARD_COLS].iloc[:0], rates)
                formal[stamp] = len(history)
            rebuilt[name].append(rows[KEYS + list(residual.GROUPS[rules[name]["family"]])])
        print("original inputs replayed", stamp, flush=True)
    result = {}
    for name, panel in sessions.items():
        columns = list(residual.GROUPS[rules[name]["family"]])
        reconstructed = pd.concat(rebuilt[name], ignore_index=True)
        wanted = panel.rows[KEYS]
        stored = wanted.merge(expected[KEYS + columns], on=KEYS, how="left", validate="one_to_one")
        actual = wanted.merge(reconstructed.assign(found=True), on=KEYS, how="left", validate="one_to_one")
        common.require(actual.found.notna().all() and len(actual) == len(reconstructed), "V7_PARITY_REPLAY_ROSTER_CHANGED")
        one = residual._design(panel, wanted.merge(expected, on=KEYS, validate="one_to_one"))[rules[name]["family"]]
        complete = wanted.merge(expected, on=KEYS, validate="one_to_one")
        complete[columns] = actual[columns]
        other = residual._design(panel, complete)[rules[name]["family"]]
        before = adoption._probabilities(panel, one, rules[name], coeff[name])
        after = adoption._probabilities(panel, other, rules[name], coeff[name])
        result[name] = {
            "races": len(panel.sizes), "runners": len(panel.rows),
            "feature_parity": _diff(stored, actual, columns),
            "max_probability_difference": float(np.abs(before - after).max()),
            "runner_probability_mismatches": int(np.any(np.abs(before - after) > 1e-10, axis=1).sum()),
            "quality_with_rebuilt_features": adoption._quality(panel, rules[name], after),
        }
    return store.write_json("report.json", common.seal({
        "scope": "Offline parity rehearsal of candidate feature inputs, not service activation or future results.",
        "research_report_sha": study["report_sha"], "source_pins": pins,
        "code_sha": {Path(path).name: common.file_sha(Path(path)) for path in
                     (__file__, shared.__file__, production.__file__, adoption.__file__, residual.__file__)},
        "formal_result_receipt_counts": formal, "results": result,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
