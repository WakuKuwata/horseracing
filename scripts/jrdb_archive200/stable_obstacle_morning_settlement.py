"""Reconcile an unscored saved obstacle card against a verified JRA result page."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_scrape.jra.fetch import _decode
from horseracing_scrape.jra.parse.results import parse_results_day
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.source_exclusive180.history import verify_official_file

from . import stable_obstacle_features as obstacle

common, morning, keys = obstacle.common, obstacle.morning, obstacle.KEYS


def build(output, dataset, raw, race_id):
    store = ArtifactStore(output.resolve())
    manifest = common.sealed(common.read(dataset / "manifest.json"), "manifest_sha")
    morning.require(
        manifest["schema_version"] == "jrdb-obstacle-dataset-v1",
        "OBSTACLE_MORNING_SOURCE_SCHEMA",
    )
    labels = obstacle._read(dataset, manifest["files"]["morning-labels.parquet"])
    old = labels.loc[labels.race_id.eq(race_id)]
    morning.require(
        old.race_date.nunique() == 1
        and old.result_status.eq("unknown").all()
        and old.place.isna().all()
        and not old.training_eligible.any(),
        "OBSTACLE_MORNING_ALREADY_RESOLVED",
    )
    (stamp,) = old.race_date.unique()
    day = dt.date.fromisoformat(stamp)
    verified = verify_official_file(raw, day)
    page = parse_results_day(_decode(raw.read_bytes(), None), expected_date=day)
    candidates = [
        b for b in page.races if b.race_id == race_id and b.state == "published"
    ]
    morning.require(len(candidates) == 1, "OBSTACLE_OFFICIAL_FINISH_NOT_UNIQUE")
    payload = candidates[0].payload
    cutoff = dt.datetime.fromisoformat(manifest["morning_form"][stamp]["cutoff"])
    morning.require(
        payload is not None
        and "障害" in payload.race.race_name
        and cutoff < payload.race.post_time < verified.fetched_at,
        "OBSTACLE_OFFICIAL_NOT_THE_RECORDED_RACE",
    )
    result = {
        (race_id, r.horse_id, r.horse_number): (r.result_status, r.finish_order)
        for r in payload.rows
    }
    morning.require(
        len(result) == len(payload.rows), "OBSTACLE_OFFICIAL_DUPLICATE_RUNNER"
    )
    entries = old[keys].assign(entry_status="started")
    result_rows = morning.build_labels(entries, result)
    block = payload.payouts.by_bet_type.get("place")
    morning.require(
        block is not None
        and block.state == "complete"
        and not block.refunds
        and all(len(r.numbers) == 1 and r.payout_yen >= 100 for r in block.lines),
        "OBSTACLE_OFFICIAL_PLACE_UNCONFIRMED",
    )
    paid = {r.numbers[0] for r in block.lines}
    winners = {r.horse_number for r in payload.rows if r.finish_order == 1}
    win = payload.payouts.by_bet_type.get("win")
    morning.require(
        win is not None
        and win.state == "complete"
        and not win.refunds
        and all(len(r.numbers) == 1 and r.payout_yen >= 100 for r in win.lines)
        and {r.numbers[0] for r in win.lines} == winners
        and len(win.lines) == len(winners) == 1
        and len(entries) >= 5
        and len(paid) == len(block.lines)
        and len(paid) == (3 if len(entries) >= 8 else 2)
        and paid
        == set(result_rows.loc[result_rows.finish_order.le(len(paid)), "horse_number"]),
        "OBSTACLE_OFFICIAL_PAYOUT_RESULT_DIFFERS",
    )
    result_rows["place"] = pd.array(
        result_rows.horse_number.isin(paid), dtype="boolean"
    )
    result_rows["place_label_status"] = "OFFICIAL_PLACE_CONFIRMED"
    revised = obstacle._labels(entries, result_rows, set())
    morning.require(
        revised.training_eligible.all() and revised.place_training_eligible.all(),
        "OBSTACLE_OFFICIAL_ROSTER_UNCONFIRMED",
    )
    full = pd.concat(
        [labels.loc[~labels.race_id.eq(race_id)], revised], ignore_index=True
    )
    full = labels[keys].merge(full, on=keys, validate="one_to_one", sort=False)
    morning.require(
        len(full) == len(labels) and full[keys].equals(labels[keys]),
        "OBSTACLE_SUPPLEMENT_KEYS_CHANGED",
    )
    target = store.write_parquet("morning-labels.parquet", full)
    return store.write_json(
        "manifest.json",
        common.seal(
            {
                "schema_version": "jrdb-obstacle-morning-settlement-v1",
                "parent_manifest_sha": manifest["manifest_sha"],
                "parent_morning_input": manifest["files"]["morning-features.parquet"],
                "race_id": race_id,
                "race_date": stamp,
                "official_evidence": {
                    "path": str(verified.path),
                    "sha256": verified.sha256,
                    "source_anchor_sha": verified.source_anchor_sha,
                    "fetched_at": verified.fetched_at.isoformat(),
                    "place_numbers": sorted(paid),
                },
                "code_sha": common.file_sha(Path(__file__)),
                "files": {
                    target.name: {
                        "path": target.name,
                        "sha256": common.file_sha(target),
                    }
                },
                "morning": obstacle._coverage(full),
            },
            "manifest_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--race-id", required=True)
    args = parser.parse_args()
    print(build(args.output, args.dataset, args.raw.resolve(), args.race_id))
