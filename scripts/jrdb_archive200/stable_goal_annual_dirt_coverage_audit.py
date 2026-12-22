"""Reconcile excluded dirt races against official starts, labels, and projection keys."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_dirt_new_peer_composition as reference

c, flat, fitting = reference.c, reference.flat, reference.fitting
KEYS = reference.KEYS
YEARS = (2021, 2022, 2023)
MATCHED = {2021: 1626, 2022: 1612, 2023: 1561}
OUT = fitting.OUT.with_name("stable-goal-annual-dirt-coverage-audit-20261205-v1")


def _review(year, train, specs, pins):
    signed = reference._file
    archive = reference.LONG
    labels = pd.read_parquet(
        signed(archive, specs, "labels", pins),
        columns=[*KEYS, "training_eligible", "place_training_eligible", "reason", "place_label_status"],
    )
    features = pd.read_parquet(
        signed(archive, specs, "features", pins),
        columns=[*KEYS, "track_code", "entry_status", "distance", "grade_code"],
    )
    declared = features.loc[features.track_code.eq(2)].copy()
    started = declared.loc[declared.entry_status.eq("started")].merge(
        labels, on=KEYS, validate="one_to_one",
    )
    c.require(
        len(started) == declared.entry_status.eq("started").sum(),
        "ANNUAL_DIRT_AUDIT_OFFICIAL_LABEL_JOIN",
    )
    projected = train.loc[train.track_code.eq(2) & train.race_date.str.startswith(str(year)), KEYS]
    candidates = started.merge(projected.assign(projected=True), on=KEYS, how="left", validate="one_to_one")
    counts = projected.groupby("race_id").size()
    included, excluded = [], {}
    for race, rows in candidates.groupby("race_id", sort=True):
        missing_rank = ~rows.training_eligible
        missing_payout = ~rows.place_training_eligible
        matched = int(rows.projected.notna().sum())
        present = int(counts.get(race, 0))
        if len(rows) == matched == present and not missing_rank.any() and not missing_payout.any():
            included.append(race)
            continue
        reasons = []
        if missing_rank.any():
            reasons.append("ranking_label_ineligible")
        if missing_payout.any():
            reasons.append("official_payout_label_ineligible")
        if present == 0:
            reasons.append("no_compatible_prediction_rows")
        elif not len(rows) == matched == present:
            reasons.append("prediction_roster_differs")
        excluded[race] = {
            "race_date": rows.race_date.iloc[0],
            "field_size": len(rows),
            "official_ranking_reasons": sorted(set(rows.loc[missing_rank, "reason"].dropna())),
            "official_place_reasons": sorted(set(rows.loc[missing_payout, "place_label_status"].dropna())),
            "projected_runners": present,
            "matching_runners": matched,
            "reasons": reasons,
        }
    c.require(len(included) == MATCHED[year], "ANNUAL_DIRT_AUDIT_MATCHED_REPORT_RACES")
    distinct = sorted({reason for record in excluded.values() for reason in record["reasons"]})
    return {
        "official_started_races": len(included) + len(excluded),
        "matched_races": len(included),
        "nonexclusive_reason_counts": {
            reason: sum(reason in value["reasons"] for value in excluded.values()) for reason in distinct
        },
        "individual_exclusions": excluded,
    }


def run(output):
    pin = {}
    read = flat.production._doc
    manifest = read(reference.LONG / "manifest.json", "manifest_sha", pin)
    features = read(fitting.OUT / "inputs.json", "inputs_sha", pin)
    projected = pd.read_parquet(
        flat._checked_file(
            fitting.OUT / "training_full.parquet", features["files"]["training_full.parquet"], pin,
        ),
        columns=[*KEYS, "track_code"],
    )
    results = {str(year): _review(year, projected, manifest["years"][str(year)]["files"], pin) for year in YEARS}
    return ArtifactStore(output.resolve()).write_json(
        "report.json",
        c.seal(
            {
                "analysis": "Official field-level eligibility and source-key reconciliation without performance scoring.",
                "years": results,
                "long_manifest_sha": manifest["manifest_sha"],
                "projection_sha": features["inputs_sha"],
                "verified_files": pin,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
