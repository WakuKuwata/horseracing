"""Deploy or withdraw the frozen dirt and obstacle adjustments."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

from . import stable_dirt_draw_release as dirt
from . import stable_obstacle_idm_release as obstacle

ROOT = common.ROOT
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"
UPDATED = (
    "eval/src/horseracing_eval/stable_forecast.py",
    "scripts/jrdb_archive200/stable_forecast.py",
)
ADDED = (
    "scripts/jrdb_archive200/stable_dirt_draw_release.py",
    "scripts/jrdb_archive200/stable_obstacle_idm_release.py",
)
OBSTACLE_STAGE = ROOT / "artifacts/jrdb-morning-dataset/stable-obstacle-idm-v2-release-20261202-v1"


def sealed(path, key):
    return common.sealed(common.read(path), key)


def stage(store):
    dirt_path = dirt.prepare(ROOT)
    hurdle = sealed(OBSTACLE_STAGE / "manifest.json", "release_sha")
    obstacle.verify_release(ROOT, hurdle, directory=OBSTACLE_STAGE)
    target = ArtifactStore(serving.obstacle_idm_release_path(ROOT).parent)
    for name, expected in hurdle["files"].items():
        p = OBSTACLE_STAGE / name
        common.require(common.file_sha(p) == expected, "DRAW_IDM_OBSTACLE_ARTIFACT_DRIFT")
        target.write_bytes(name, p.read_bytes())
    target.write_json("manifest.json", hurdle)
    obstacle.verify_release(ROOT, hurdle)
    draw = sealed(dirt_path, "release_sha")
    store.write_json("staged-releases.json", common.seal({
        "dirt": draw["release_sha"], "obstacle": hurdle["release_sha"],
        "dirt_manifest_path": str(dirt_path), "obstacle_manifest_path": str(target.root / "manifest.json"),
    }, "stage_sha"))
    return draw, hurdle


def repin(store, *, updated=UPDATED, added=ADDED):
    before = sealed(SETTINGS, "settings_sha")
    allowed = {str(ROOT / name) for name in updated}
    stale = {p for p, sha in before["code_hashes"].items() if common.file_sha(p) != sha}
    common.require(stale <= allowed, "DRAW_IDM_UNRELATED_SCHEDULER_CODE_CHANGED")
    fingerprints = {str(ROOT / name): common.file_sha(ROOT / name) for name in (*updated, *added)}
    config = common.seal({**before, "code_hashes": {**before["code_hashes"], **fingerprints}}, "settings_sha")
    staged = store.write_json("scheduler-settings-verified.json", config)
    common.load_settings(staged)
    if config != before:
        old = common.file_sha(SETTINGS)
        store.write_bytes("scheduler-settings-before.json", SETTINGS.read_bytes())
        common.require(common.file_sha(SETTINGS) == old, "DRAW_IDM_SCHEDULER_SETTINGS_MOVED")
        common.write(SETTINGS, config)
    common.load_settings(SETTINGS)
    return common.file_sha(SETTINGS)


def _new_or_existing(path, content, store):
    if path.exists():
        existing = sealed(path, "active_sha")
        stable = {k: v for k, v in existing.items() if k not in {"activated_at", "active_sha"}}
        common.require(stable == {k: v for k, v in content.items() if k != "activated_at"},
                       "DRAW_IDM_EXISTING_ACTIVATION_DIFFERS")
        return existing, False
    receipt = common.seal(content, "active_sha")
    store.write_json(path.name, receipt)
    common.write(path, receipt, immutable=True)
    return receipt, True


def activate(output, effective, *, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        common.require(effective > today, "DRAW_IDM_EFFECTIVE_DATE_NOT_FUTURE")
        flat_parent = serving.turf_identity_activation(ROOT, now=now)
        obstacle_parent = serving.obstacle_activation(ROOT, now=now)
        common.require(flat_parent and obstacle_parent
                       and all(effective >= date.fromisoformat(parent["effective_date"])
                               for parent in (flat_parent, obstacle_parent)), "DRAW_IDM_PARENT_DATE")
        draw, hurdle = stage(store)
        dirt_active = {
            "model_version": serving.DIRT_DRAW_MODEL, "release_sha": draw["release_sha"],
            "base_release_sha": flat_parent["base_release_sha"],
            "turf_identity_release_sha": flat_parent["release_sha"],
            "activated_at": now.isoformat(), "effective_date": effective.isoformat(),
        }
        obstacle_active = {
            "model_version": serving.OBSTACLE_IDM_MODEL, "release_sha": hurdle["release_sha"],
            "base_release_sha": obstacle_parent["release_sha"], "track_code": serving.OBSTACLE_TRACK_CODE,
            "activated_at": now.isoformat(), "effective_date": effective.isoformat(),
        }
        common.require(hurdle["base_release_sha"] == obstacle_parent["release_sha"], "DRAW_IDM_OBSTACLE_PARENT")
        dirt.load(ROOT, dirt_active, flat_parent)
        before = serving.release_for(ROOT, today, now=now), serving.obstacle_release_for(ROOT, today, now=now)
        settings_sha = repin(store)
        written = []
        try:
            receipts = []
            for path, spec in ((serving.dirt_draw_activation_path(ROOT), dirt_active),
                               (serving.obstacle_idm_activation_path(ROOT), obstacle_active)):
                receipt, created = _new_or_existing(path, spec, store)
                receipts.append(receipt)
                if created:
                    written.append(path)
            common.require(
                serving.release_for(ROOT, effective, now=now) == receipts[0]
                and serving.obstacle_release_for(ROOT, effective, now=now) == receipts[1]
                and (serving.release_for(ROOT, today, now=now),
                     serving.obstacle_release_for(ROOT, today, now=now)) == before,
                "DRAW_IDM_ACTIVATION_REPLAY_FAILED",
            )
        except BaseException:
            for path in written:
                path.unlink()
            raise
        return store.write_json("receipt.json", common.seal({
            "effective_date": effective.isoformat(), "dirt": receipts[0], "obstacle": receipts[1],
            "active_scheduler_settings_sha": settings_sha, "prior_routes_on_activation_day": list(before),
        }, "receipt_sha"))


def rollback(output, model, *, root=ROOT, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(root) / "activation.lock"):
        path, version = {
            "dirt": (serving.dirt_draw_activation_path(root), serving.DIRT_DRAW_MODEL),
            "obstacle": (serving.obstacle_idm_activation_path(root), serving.OBSTACLE_IDM_MODEL),
        }[model]
        value = sealed(path, "active_sha")
        common.require(value["model_version"] == version, "DRAW_IDM_ROLLBACK_VERSION_MISMATCH")
        now = clock()
        when = date.fromisoformat(value["effective_date"])
        selector, parent = (serving.release_for, serving.TURF_IDENTITY_MODEL) if model == "dirt" else (
            serving.obstacle_release_for, serving.OBSTACLE_MODEL,
        )
        common.require(selector(root, when, now=now) == value, "DRAW_IDM_ROLLBACK_TARGET_CHANGED")
        store.write_json(path.name, value)
        path.unlink()
        try:
            restored = selector(root, when, now=now)
            common.require(restored is not None and restored["model_version"] == parent, "DRAW_IDM_ROLLBACK_FAILED")
        except BaseException:
            common.write(path, value, immutable=True)
            raise
        return store.write_json("rollback.json", common.seal({
            "removed": value, "restored": restored, "recorded_at": now.isoformat(),
        }, "rollback_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    enable = commands.add_parser("activate")
    enable.add_argument("--effective-date", required=True, type=date.fromisoformat)
    disable = commands.add_parser("rollback")
    disable.add_argument("--model", choices=("dirt", "obstacle"), required=True)
    for command in (enable, disable):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(activate(args.output, args.effective_date) if args.action == "activate" else rollback(args.output, args.model))
