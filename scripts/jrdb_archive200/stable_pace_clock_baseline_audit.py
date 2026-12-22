"""Bind follow-up research to the registered flat v9 and hurdle v3 baselines."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_pace_release as pace
from . import stable_obstacle_clock_release as clock
from . import stable_obstacle_reliability_morning_replay as hurdle_labels
from . import stable_v7_probability_probe as probe

ROOT, common, serving = pace.ROOT, pace.common, pace.serving
DEPLOYMENT = "artifacts/source-exclusive180/stable-forecast/deployment/pace-clock-20261202-v1/receipt.json"
DIRT_PARITY = probe.ROOT / "stable-v9-dirt-pace-production-parity-20261202-v1"


def _sealed(path, key, pins):
    value = common.sealed(common.read(path), key)
    pins[str(path)] = common.file_sha(path)
    return value


def _table(path, expected, pins):
    found = common.file_sha(path)
    common.require(found == expected, "PACE_CLOCK_AUDIT_TABLE_CHANGED")
    pins[str(path)] = found
    return pd.read_parquet(path)


def _coverage(panel):
    sizes, _, _, _, paid_indices, slots = panel.labels
    return {
        "first_day": str(panel.days.min()), "last_day": str(panel.days.max()),
        "days": len(set(panel.days)), "races": len(sizes), "runners": len(panel.rows),
        "jra_paid_place_runners": len(paid_indices),
        "two_place_runners": int((slots == 1).sum()),
    }


def _metrics(panel):
    return {k: float(panel.base[k][0].sum() / panel.base[k][1].sum()) for k in probe.METRICS}


def _morning_panels(flat, dirt, hurdle, source, pins):
    dirt_values = _table(DIRT_PARITY / "morning-vectors.parquet", dirt["morning_vectors_parquet_sha"], pins)
    pd.testing.assert_frame_equal(flat["dirt"].rows[probe.KEYS], dirt_values[probe.KEYS], check_exact=True)
    before, after = (dirt_values[[f"{version}_{k}" for k in probe.HEADS]].to_numpy() for version in ("v8", "v9"))
    eligible = dirt_values.eligible.to_numpy(bool)
    common.require(np.array_equal(before[~eligible], after[~eligible]) and eligible.any()
                   and dirt["current_jra_price_column_invariance"] is True, "PACE_CLOCK_AUDIT_DIRT_SCOPE")
    dirt_panel = probe.Panel(flat["dirt"].rows.assign(**dict(zip(probe.HEADS, after.T, strict=True))))

    settled, proof = hurdle_labels._outcomes(source, pins)
    hurdle_values = _table(clock.release_path(ROOT).with_name("morning-predictions.parquet"),
                           hurdle["files"]["morning-predictions.parquet"], pins)
    truth = hurdle_values.merge(settled, on=probe.KEYS, how="left", validate="one_to_one", sort=False)
    common.require(len(truth) == len(settled) and truth.training_eligible.fillna(False).all()
                   and proof["manifest_sha"], "PACE_CLOCK_AUDIT_HURDLE_LABELS")
    hurdle_panel = probe.Panel(truth.rename(columns={f"candidate_{k}": k for k in probe.HEADS}))
    return {"turf": flat["turf"], "dirt": dirt_panel, "obstacle": hurdle_panel}


def _hurdle_coverage(source, quality, morning, pins):
    rows, _ = hurdle_labels.baseline._dataset_rows(hurdle_labels.frozen.DATA, source)
    common.require(not set(rows.race_id).intersection(morning.rows.race_id)
                   and rows.race_date.max() < morning.days.min(), "PACE_CLOCK_AUDIT_HURDLE_SPLIT_OVERLAP")
    for name in ("features.parquet", "labels.parquet"):
        path = hurdle_labels.frozen.DATA / name
        pins[str(path)] = common.file_sha(path)
    coverage = {}
    for year in ("2024", "2025", "2026"):
        period = rows.loc[rows.race_date.str.startswith(year)]
        sizes, _, _, _, paid, slots = probe.scores._fast_layout(period)
        counts = {"races": len(sizes), "days": period.race_date.nunique(), "runners": len(period),
                  "paid_place_runners": len(paid)}
        common.require(all(quality["holdouts"][year][k] == v for k, v in counts.items()),
                       "PACE_CLOCK_AUDIT_HURDLE_ARCHIVE_COVERAGE")
        coverage[year] = counts | {"first_day": period.race_date.min(), "last_day": period.race_date.max(),
                                   "two_place_runners": int((slots == 1).sum())}
    return coverage


def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    deployment = _sealed(ROOT / DEPLOYMENT, "receipt_sha", pins)
    now, effective = datetime.now(UTC), date.fromisoformat(deployment["effective_date"])
    flat, hurdles = serving.release_for(ROOT, effective, now=now), serving.obstacle_release_for(ROOT, effective, now=now)
    identity = serving.turf_identity_activation(ROOT, now=now)
    common.require(flat == deployment["dirt"] and hurdles == deployment["obstacle"], "PACE_CLOCK_AUDIT_ROUTES")
    pace.load(ROOT, flat, serving.dirt_draw_activation(ROOT, now=now))
    hurdle = _sealed(clock.release_path(ROOT), "release_sha", pins)
    clock.verify_release(ROOT, hurdle)
    common.require(hurdle["release_sha"] == hurdles["release_sha"], "PACE_CLOCK_AUDIT_HURDLE_BASELINE")
    evidence = _sealed(probe.INPUT / "report.json", "report_sha", pins)
    common.require(evidence["release_sha"] == identity["release_sha"], "PACE_CLOCK_AUDIT_TURF_BASELINE")
    dirt = _sealed(DIRT_PARITY / "report.json", "report_sha", pins)
    common.require(dirt["release_sha"] == flat["release_sha"] and dirt["current_jra_prices_used"] is False,
                   "PACE_CLOCK_AUDIT_DIRT_BASELINE")
    dirs = {}
    morning_flat = {}
    archives = {}
    for (surface, split), panel in probe._prepared():
        if split == "morning":
            morning_flat[surface] = panel
        else:
            dirs.setdefault(surface, {})[split] = _coverage(panel)
            archives.setdefault(surface, set()).update(panel.rows.race_id)
    source = _sealed(hurdle_labels.frozen.DATA / "manifest.json", "manifest_sha", pins)
    morning = _morning_panels(morning_flat, dirt, hurdle, source, pins)
    quality = _sealed(clock.release_path(ROOT).with_name("evaluation.json"), "evaluation_sha", pins)
    expected = quality["holdouts"]["morning"]["metrics"]["candidate"]
    common.require(all(abs(v - expected[k]) <= 1e-12 for k, v in _metrics(morning["obstacle"]).items()),
                   "PACE_CLOCK_AUDIT_HURDLE_MORNING_SCORE")
    for surface, panel in morning.items():
        history = dirs.get(surface, {})
        if surface == "obstacle":
            history = _hurdle_coverage(source, quality, panel, pins)
        else:
            common.require(not archives[surface].intersection(panel.rows.race_id)
                           and history["2026"]["last_day"] < panel.days.min(), "PACE_CLOCK_AUDIT_SPLIT_OVERLAP")
        dirs[surface] = {"archive_coverage": history,
                         "saved_morning": _coverage(panel) | {"scores": _metrics(panel)}}
    return ArtifactStore(output.resolve()).write_json("baseline-audit.json", common.seal({
        "production_deployment_sha": deployment["receipt_sha"], "effective_date": effective.isoformat(),
        "turf_component_release_sha": identity["release_sha"], "flat_release_sha": flat["release_sha"],
        "obstacle_release_sha": hurdle["release_sha"], "surfaces": dirs, "source_sha": pins,
        "flat_historical_snapshot_point_in_time_proven": evidence["archived_features_point_in_time_proven"],
    }, "audit_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
