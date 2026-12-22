"""Activate the evaluated dirt pace and obstacle clock adjustments, or roll them back."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_pace_release as dirt
from . import stable_draw_idm_deploy as deployment
from . import stable_obstacle_clock_release as obstacle

ROOT, common = deployment.ROOT, deployment.common
sealed = deployment.sealed
ADDED = (
    "scripts/jrdb_archive200/stable_dirt_pace_release.py",
    "scripts/jrdb_archive200/stable_obstacle_clock_release.py",
)


def stage(store, obstacle_stage, parity):
    dirt_path = dirt.prepare(ROOT)
    clock_path = obstacle_stage / "manifest.json"
    clock = sealed(clock_path, "release_sha")
    obstacle.verify_release(ROOT, clock, directory=obstacle_stage)
    target = ArtifactStore(serving.obstacle_clock_release_path(ROOT).parent)
    for name, expected in clock["files"].items():
        path = obstacle_stage / name
        common.require(common.file_sha(path) == expected, "PACE_CLOCK_OBSTACLE_ARTIFACT_DRIFT")
        target.write_bytes(name, path.read_bytes())
    target.write_json("manifest.json", clock)
    obstacle.verify_release(ROOT, clock)
    pace = sealed(dirt_path, "release_sha")
    common.require(parity["dirt"]["release_sha"] == pace["release_sha"]
                   and parity["obstacle"]["release_sha"] == clock["release_sha"],
                   "PACE_CLOCK_PREFLIGHT_RELEASE_CHANGED")
    store.write_json("staged-releases.json", common.seal({
        "dirt_manifest_path": str(dirt_path), "dirt_release_sha": pace["release_sha"],
        "obstacle_manifest_path": str(serving.obstacle_clock_release_path(ROOT)),
        "obstacle_release_sha": clock["release_sha"], "preflight": parity,
    }, "stage_sha"))
    return pace, clock


def _commit(path, content, store):
    staged = store.path(path.name)
    if path.exists() or not staged.exists():
        return deployment._new_or_existing(path, content, store)
    record = sealed(staged, "active_sha")
    common.require({k: v for k, v in record.items() if k not in {"activated_at", "active_sha"}}
                   == {k: v for k, v in content.items() if k != "activated_at"},
                   "PACE_CLOCK_STAGED_ACTIVATION_CHANGED")
    common.write(path, record, immutable=True)
    return record, True


def activate(output, effective, obstacle_stage, preflight, *, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        common.require(effective > today, "PACE_CLOCK_EFFECTIVE_DATE_NOT_FUTURE")
        parents = (serving.dirt_draw_activation(ROOT, now=now), serving.obstacle_idm_activation(ROOT, now=now))
        common.require(all(parent and effective >= date.fromisoformat(parent["effective_date"]) for parent in parents),
                       "PACE_CLOCK_PARENT_DATE")
        flat_parent, hurdle_parent = parents
        parity = {}
        for name, path in zip(("dirt", "obstacle"), preflight, strict=True):
            proof = common.read(path)
            key = next((k for k in ("report_sha", "evaluation_sha", "preflight_sha") if k in proof), None)
            common.require(key is not None, "PACE_CLOCK_PREFLIGHT_NOT_SEALED")
            common.sealed(proof, key)
            release_sha = proof.get("release_sha", proof.get("candidate_release_sha"))
            common.require(isinstance(release_sha, str) and serving.SHA.fullmatch(release_sha),
                           "PACE_CLOCK_PREFLIGHT_RELEASE_REQUIRED")
            parity[name] = {"path": str(path.resolve()), "file_sha": common.file_sha(path),
                            "semantic_sha": proof[key], "release_sha": release_sha}
        dirt_release, obstacle_release = stage(store, obstacle_stage, parity)
        dirt_active = {
            "model_version": serving.DIRT_PACE_MODEL, "release_sha": dirt_release["release_sha"],
            "base_release_sha": flat_parent["base_release_sha"], "dirt_draw_release_sha": flat_parent["release_sha"],
            "activated_at": now.isoformat(), "effective_date": effective.isoformat(),
        }
        obstacle_active = {
            "model_version": serving.OBSTACLE_CLOCK_MODEL, "release_sha": obstacle_release["release_sha"],
            "base_release_sha": hurdle_parent["base_release_sha"], "obstacle_idm_release_sha": hurdle_parent["release_sha"],
            "track_code": serving.OBSTACLE_TRACK_CODE, "activated_at": now.isoformat(),
            "effective_date": effective.isoformat(),
        }
        common.require(obstacle_release["base_release_sha"] == hurdle_parent["base_release_sha"]
                       and obstacle_release["parent_release_sha"] == hurdle_parent["release_sha"],
                       "PACE_CLOCK_OBSTACLE_PARENT")
        dirt.load(ROOT, dirt_active, flat_parent)
        selectors = (serving.release_for, serving.obstacle_release_for)
        before = tuple(resolve(ROOT, today, now=now) for resolve in selectors)
        settings_sha = deployment.repin(store, updated=deployment.UPDATED, added=ADDED)
        written, receipts = [], []
        try:
            paths = (serving.dirt_pace_activation_path(ROOT), serving.obstacle_clock_activation_path(ROOT))
            for path, spec in zip(paths, (dirt_active, obstacle_active), strict=True):
                receipt, created = _commit(path, spec, store)
                receipts.append(receipt)
                if created:
                    written.append(path)
            common.require(all(resolve(ROOT, effective, now=now) == expected
                               for resolve, expected in zip(selectors, receipts, strict=True))
                           and tuple(resolve(ROOT, today, now=now) for resolve in selectors) == before,
                           "PACE_CLOCK_ACTIVATION_REPLAY_FAILED")
            return store.write_json("receipt.json", common.seal({
                "effective_date": effective.isoformat(), "dirt": receipts[0], "obstacle": receipts[1],
                "previous": {"dirt": flat_parent, "obstacle": hurdle_parent},
                "scheduler_settings_file_sha": settings_sha, "preflight": parity,
            }, "receipt_sha"))
        except BaseException:
            for path in written:
                path.unlink()
            raise


def rollback(output, model, *, root=ROOT, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(root) / "activation.lock"):
        selector, path, version, parent = {
            "dirt": (serving.release_for, serving.dirt_pace_activation_path(root),
                     serving.DIRT_PACE_MODEL, serving.DIRT_DRAW_MODEL),
            "obstacle": (serving.obstacle_release_for, serving.obstacle_clock_activation_path(root),
                         serving.OBSTACLE_CLOCK_MODEL, serving.OBSTACLE_IDM_MODEL),
        }[model]
        before = sealed(path, "active_sha")
        now = clock()
        day = date.fromisoformat(before["effective_date"])
        common.require(before["model_version"] == version and selector(root, day, now=now) == before,
                       "PACE_CLOCK_ROLLBACK_TARGET_CHANGED")
        store.write_json(path.name, before)
        path.unlink()
        try:
            after = selector(root, day, now=now)
            common.require(after is not None and after["model_version"] == parent, "PACE_CLOCK_ROLLBACK_FAILED")
            return store.write_json("rollback.json", common.seal({
                "removed": before, "restored": after, "recorded_at": now.isoformat(),
            }, "rollback_sha"))
        except BaseException:
            common.write(path, before, immutable=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    enable = commands.add_parser("activate")
    enable.add_argument("--effective-date", required=True, type=date.fromisoformat)
    enable.add_argument("--obstacle-stage", required=True, type=Path)
    enable.add_argument("--preflight", required=True, type=Path, nargs=2, metavar=("DIRT", "OBSTACLE"))
    disable = commands.add_parser("rollback")
    disable.add_argument("--model", choices=("dirt", "obstacle"), required=True)
    for command in (enable, disable):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(activate(args.output, args.effective_date, args.obstacle_stage, args.preflight)
          if args.action == "activate" else rollback(args.output, args.model))
