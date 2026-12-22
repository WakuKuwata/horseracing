"""Activate the verified 95% dirt opponent blend or restore v11."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_opponent_weight_release as dirt
from . import stable_draw_idm_deploy as deployment
from .stable_pace_clock_deploy import _commit

ROOT, common, sealed = deployment.ROOT, deployment.common, deployment.sealed


def _stage(folder, preflight, parent):
    release = sealed(folder / "manifest.json", "release_sha")
    proof = sealed(preflight, "preflight_sha")
    common.require(
        release["model"] == serving.DIRT_OPPONENT_WEIGHT_MODEL and release["release_sha"] == proof["release_sha"]
        and release["evaluation_sha"] == proof["source_evaluation_sha"] and release["recipe"] == proof["candidate"]
        and release["parent_release_sha"] == proof["parent_release_sha"] == parent["release_sha"]
        and release["base_release_sha"] == parent["base_release_sha"]
        and proof["saved_morning_races"] == 49 and proof["saved_morning_runners"] == 697
        and proof["dirt_fallback_exact_v11"] is True and proof["turf_exact_v11"] is True
        and proof["same_day_odds_invariant"] is True,
        "DIRT_OPPONENT_WEIGHT_DEPLOY_RELEASE_BINDING",
    )
    dirt.verify_release(ROOT, release, directory=folder)
    target = ArtifactStore(serving.dirt_opponent_weight_release_path(ROOT).parent)
    for name, expected in release["files"].items():
        path = folder / name
        common.require(common.file_sha(path) == expected, "DIRT_OPPONENT_WEIGHT_DEPLOY_STAGE_CHANGED")
        target.write_bytes(name, path.read_bytes())
    target.write_json("manifest.json", release)
    dirt.verify_release(ROOT, release)
    return release, {"path": str(preflight.resolve()), "file_sha": common.file_sha(preflight),
                     "preflight_sha": proof["preflight_sha"]}


def activate(output, effective, stage, preflight, *, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        parent = serving.dirt_opponent_activation(ROOT, now=now)
        common.require(effective > today and parent is not None
                       and effective >= date.fromisoformat(parent["effective_date"]), "DIRT_OPPONENT_WEIGHT_DEPLOY_EFFECTIVE_DATE")
        current = serving.release_for(ROOT, today, now=now)
        obstacle = serving.obstacle_release_for(ROOT, effective, now=now)
        release, proof = _stage(stage, preflight, parent)
        settings_sha = deployment.repin(store, added=tuple(release["code_sha"]))
        path = serving.dirt_opponent_weight_activation_path(ROOT)
        active, created = _commit(path, {
            "model_version": serving.DIRT_OPPONENT_WEIGHT_MODEL, "release_sha": release["release_sha"],
            "base_release_sha": parent["base_release_sha"], "dirt_opponent_release_sha": parent["release_sha"],
            "activated_at": now.isoformat(), "effective_date": effective.isoformat(),
        }, store)
        try:
            common.require(serving.release_for(ROOT, effective, now=now) == active
                           and serving.release_for(ROOT, today, now=now) == current
                           and serving.obstacle_release_for(ROOT, effective, now=now) == obstacle, "DIRT_OPPONENT_WEIGHT_DEPLOY_ROUTING")
            return store.write_json("receipt.json", common.seal({
                "effective_date": effective.isoformat(), "flat": active, "previous_flat": parent,
                "obstacle": obstacle, "preflight": proof, "scheduler_settings_file_sha": settings_sha,
            }, "receipt_sha"))
        except BaseException:
            if created:
                path.unlink()
            raise


def rollback(output, *, root=ROOT, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(root) / "activation.lock"):
        path = serving.dirt_opponent_weight_activation_path(root)
        before = sealed(path, "active_sha")
        day, now = date.fromisoformat(before["effective_date"]), clock()
        common.require(serving.release_for(root, day, now=now) == before, "DIRT_OPPONENT_WEIGHT_ROLLBACK_SELECTION_CHANGED")
        store.write_json(path.name, before)
        path.unlink()
        try:
            restored = serving.release_for(root, day, now=now)
            common.require(restored is not None and restored["model_version"] == serving.DIRT_OPPONENT_MODEL
                           and restored["release_sha"] == before["dirt_opponent_release_sha"], "DIRT_OPPONENT_WEIGHT_ROLLBACK_FAILED")
            return store.write_json("rollback.json", common.seal({"removed": before, "restored": restored,
                                    "recorded_at": now.isoformat()}, "rollback_sha"))
        except BaseException:
            common.write(path, before, immutable=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    enable = actions.add_parser("activate")
    enable.add_argument("--effective-date", required=True, type=date.fromisoformat)
    enable.add_argument("--stage", required=True, type=Path)
    enable.add_argument("--preflight", required=True, type=Path)
    for action in (enable, actions.add_parser("rollback")):
        action.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(activate(args.output, args.effective_date, args.stage, args.preflight)
          if args.action == "activate" else rollback(args.output))
