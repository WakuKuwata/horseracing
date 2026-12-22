"""Activate the fixed obstacle form candidate or restore the clock release."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_draw_idm_deploy as deployment
from . import stable_obstacle_form_release as form
from .stable_pace_clock_deploy import _commit

ROOT, common, sealed = deployment.ROOT, deployment.common, deployment.sealed


def _stage(folder, preflight, parent):
    release = sealed(folder / "manifest.json", "release_sha")
    proof = sealed(preflight, "preflight_sha")
    common.require(
        release["model"] == serving.OBSTACLE_FORM_MODEL
        and release["release_sha"] == proof["release_sha"]
        and release["evaluation_sha"] == proof["source_evaluation_sha"]
        and release["recipe"] == proof["candidate"]
        and release["parent_release_sha"] == parent["release_sha"]
        and release["base_release_sha"] == parent["base_release_sha"]
        and release["idm_release_sha"] == parent["obstacle_idm_release_sha"]
        and proof["parent_release_sha"] == parent["release_sha"]
        and proof["saved_morning_races"] == 6 and proof["saved_morning_runners"] == 65
        and proof["exact_v3_fallback"] is True and proof["same_day_odds_invariant"] is True,
        "OBSTACLE_FORM_DEPLOY_RELEASE_BINDING",
    )
    form.verify_release(ROOT, release, directory=folder)
    target = ArtifactStore(serving.obstacle_form_release_path(ROOT).parent)
    for name, expected in release["files"].items():
        path = folder / name
        common.require(common.file_sha(path) == expected, "OBSTACLE_FORM_DEPLOY_STAGE_CHANGED")
        target.write_bytes(name, path.read_bytes())
    target.write_json("manifest.json", release)
    form.verify_release(ROOT, release)
    return release, {"path": str(preflight.resolve()), "file_sha": common.file_sha(preflight),
                     "preflight_sha": proof["preflight_sha"]}


def activate(output, effective, stage, preflight, *, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        parent = serving.obstacle_clock_activation(ROOT, now=now)
        common.require(effective > today and parent is not None
                       and effective >= date.fromisoformat(parent["effective_date"]), "OBSTACLE_FORM_DEPLOY_EFFECTIVE_DATE")
        current = serving.obstacle_release_for(ROOT, today, now=now)
        flat = serving.release_for(ROOT, effective, now=now)
        release, proof = _stage(stage, preflight, parent)
        settings_sha = deployment.repin(store, added=tuple(release["code_sha"]))
        path = serving.obstacle_form_activation_path(ROOT)
        active, created = _commit(path, {
            "model_version": serving.OBSTACLE_FORM_MODEL, "release_sha": release["release_sha"],
            "base_release_sha": parent["base_release_sha"], "obstacle_clock_release_sha": parent["release_sha"],
            "track_code": serving.OBSTACLE_TRACK_CODE, "activated_at": now.isoformat(), "effective_date": effective.isoformat(),
        }, store)
        try:
            common.require(serving.obstacle_release_for(ROOT, effective, now=now) == active
                           and serving.obstacle_release_for(ROOT, today, now=now) == current
                           and serving.release_for(ROOT, effective, now=now) == flat, "OBSTACLE_FORM_DEPLOY_ROUTING")
            return store.write_json("receipt.json", common.seal({
                "effective_date": effective.isoformat(), "obstacle": active, "previous_obstacle": parent,
                "flat": flat, "preflight": proof, "scheduler_settings_file_sha": settings_sha,
            }, "receipt_sha"))
        except BaseException:
            if created:
                path.unlink()
            raise


def rollback(output, *, root=ROOT, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(root) / "activation.lock"):
        path = serving.obstacle_form_activation_path(root)
        before = sealed(path, "active_sha")
        day, now = date.fromisoformat(before["effective_date"]), clock()
        common.require(serving.obstacle_release_for(root, day, now=now) == before,
                       "OBSTACLE_FORM_ROLLBACK_SELECTION_CHANGED")
        store.write_json(path.name, before)
        path.unlink()
        try:
            restored = serving.obstacle_release_for(root, day, now=now)
            common.require(restored is not None and restored["model_version"] == serving.OBSTACLE_CLOCK_MODEL
                           and restored["release_sha"] == before["obstacle_clock_release_sha"], "OBSTACLE_FORM_ROLLBACK_FAILED")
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
