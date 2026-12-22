"""Stage the obstacle release and verify its original-morning inference before activation."""

from __future__ import annotations

import argparse
from datetime import date, datetime
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

from . import stable_forecast as publisher
from . import stable_obstacle_model as model
from .stable_v7_residual_morning_parity import _morning_raw

ROOT = common.ROOT
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"
CHANGED_PINS = (
    "eval/src/horseracing_eval/stable_forecast.py",
    "scripts/jrdb_archive200/stable_forecast.py",
    "scripts/jrdb_morning184/scheduler.py",
)
NEW_PINS = (
    "scripts/jrdb_archive200/stable_obstacle_model.py",
    "scripts/jrdb_archive200/stable_obstacle_features.py",
)


def stage(trained, dataset, output):
    store = ArtifactStore(output.resolve())
    manifest = model._read(trained / "manifest.json", "release_sha")
    quality = model._read(model._manifest_file(trained, manifest, "evaluation.json"), "evaluation_sha")
    source = model._read(dataset / "manifest.json", "manifest_sha")
    common.require(
        quality["approved"]
        and manifest["data_sha"] == source["manifest_sha"]
        and manifest["evaluation_sha"] == quality["evaluation_sha"],
        "OBSTACLE_STAGE_RELEASE_NOT_APPROVED",
    )
    target = ArtifactStore(serving.obstacle_release_path(ROOT).parent)
    for name in model.ARTIFACTS:
        original = model._manifest_file(trained, manifest, name)
        target.write_bytes(name, original.read_bytes())
    target.write_json("manifest.json", manifest)
    model._verified_release(ROOT, manifest)

    pin = source["original_morning_manifest"]
    captures = Path(pin["path"])
    common.require(common.file_sha(captures) == pin["sha256"], "OBSTACLE_REPLAY_MORNING_MANIFEST_CHANGED")
    morning = publisher.rank._manifest(captures, "jrdb-morning-dataset-v1")
    fixtures = pd.read_parquet(model._manifest_file(dataset, source, "morning-features.parquet"))
    days = sorted(fixtures.race_date.unique())
    members = _morning_raw(morning, days)
    snapshots, evidence = [], {}
    for stamp in days:
        today = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(morning["days"][stamp]["cutoff"])
        all_rows = publisher.morning.build_features(today, members[stamp], cutoff)
        expected = fixtures.loc[fixtures.race_date.eq(stamp)].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable",
        ).reset_index(drop=True)
        rows = all_rows.loc[
            all_rows.track_code.eq(serving.OBSTACLE_TRACK_CODE) & all_rows.entry_status.eq("started")
        ].sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
        common.require(rows[model.KEYS].equals(expected[model.KEYS]), "OBSTACLE_REPLAY_ORIGINAL_ROSTER_CHANGED")
        probabilities, proof = model.predict(ROOT, manifest, rows, today, cutoff)
        common.require(proof["recent_formal_sed"] == source["morning_form"][stamp]["formal_sed"],
                       "OBSTACLE_REPLAY_FORMAL_SOURCES_CHANGED")
        snapshots.append(probabilities)
        evidence[stamp] = {
            "races": rows.race_id.nunique(), "runners": len(rows),
            "source_cutoff": cutoff.isoformat(), "formal_sed_receipts": len(proof["recent_formal_sed"]),
        }
    digest = hashlib.sha256(np.concatenate(snapshots).tobytes()).hexdigest()
    common.require(
        digest == quality["morning"]["original_morning"]["output_sha256"],
        "OBSTACLE_REPLAY_PROBABILITY_DIGEST_CHANGED",
    )
    return store.write_json("original-morning-replay.json", common.seal({
        "release_sha": manifest["release_sha"], "races": int(fixtures.race_id.nunique()),
        "runners": len(fixtures), "day_inputs": evidence, "predictions_sha256": digest,
        "actual_future_forecast": False,
        "code_sha": common.file_sha(Path(__file__)),
    }, "replay_sha"))


def repin(output):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        before = model._read(SETTINGS, "settings_sha")
        expected = {str(ROOT / name) for name in CHANGED_PINS}
        mismatch = {path for path, sha in before["code_hashes"].items() if common.file_sha(path) != sha}
        common.require(mismatch <= expected, "OBSTACLE_SCHEDULER_UNRELATED_CODE_CHANGED")
        prior_file_sha = common.file_sha(SETTINGS)
        store.write_bytes("scheduler-settings-before.json", SETTINGS.read_bytes())
        pins = {str(ROOT / k): common.file_sha(ROOT / k) for k in (*CHANGED_PINS, *NEW_PINS)}
        resealed = common.seal({
            **before, "code_hashes": {**before["code_hashes"], **pins},
        }, "settings_sha")
        staged = store.write_json("scheduler-settings-verified.json", resealed)
        common.load_settings(staged)
        common.require(common.file_sha(SETTINGS) == prior_file_sha, "OBSTACLE_SCHEDULER_SETTINGS_MOVED")
        common.write(SETTINGS, resealed)
        common.load_settings(SETTINGS)
        return store.write_json("scheduler-settings-receipt.json", common.seal({
            "settings_path": str(SETTINGS), "previous_file_sha": prior_file_sha,
            "current_file_sha": common.file_sha(SETTINGS), "code_pins": pins,
        }, "receipt_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("stage")
    for arg in ("trained", "dataset", "output"):
        prepare.add_argument(f"--{arg}", type=Path, required=True)
    pin = actions.add_parser("repin")
    pin.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(stage(args.trained, args.dataset, args.output) if args.action == "stage" else repin(args.output))
