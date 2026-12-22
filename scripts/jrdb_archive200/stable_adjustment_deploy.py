"""Validate and enable the accepted v14 turf and v6 obstacle adjustments."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_draw_idm_deploy as deployment
from . import stable_recent_teacher_deploy as prior

ROOT, common, serving = prior.ROOT, prior.common, prior.serving
KEYS, HEADS, publisher = prior.KEYS, prior.HEADS, prior.publisher
SELECT = prior.SELECT
ENGINES = {
    "flat": "stable_turf_matchup_amplified_release",
    "obstacle": "stable_obstacle_shift_release",
}
PARENTS = {
    "flat": serving.flat_recent_teacher_activation,
    "obstacle": serving.obstacle_support_activation,
}
MARKERS = {
    "flat": serving.turf_matchup_amplified_activation_path,
    "obstacle": serving.obstacle_shift_activation_path,
}
PARENT_LINKS = {
    "flat": "flat_recent_teacher_release_sha",
    "obstacle": "obstacle_support_release_sha",
}
COUNTS = {
    "flat": {"turf": (56, 831), "dirt": (60, 849)},
    "obstacle": {"obstacle": (6, 65)},
}


def _engine(kind):
    return import_module(f".{ENGINES[kind]}", __package__)


def _manifest(path):
    return common.sealed(common.read(path), "release_sha")


def _install(kind, stage):
    engine = _engine(kind)
    release = _manifest(stage / "manifest.json")
    engine.verify_release(ROOT, release, directory=stage)
    target = ArtifactStore(engine.release_path(ROOT).parent)
    for name, sha in release["files"].items():
        raw = stage / name
        common.require(common.file_sha(raw) == sha, "ADJUSTMENT_STAGE_CHANGED")
        target.write_bytes(name, raw.read_bytes())
    target.write_json("manifest.json", release)
    engine.verify_release(ROOT, release)
    return release


def _record(kind, release, effective, now):
    parent = PARENTS[kind](ROOT, now=now)
    common.require(
        parent
        and parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"]
        and effective >= date.fromisoformat(parent["effective_date"])
        and effective > now.astimezone(serving.JST).date(),
        "ADJUSTMENT_PARENT_OR_DATE",
    )
    output = dict(
        model_version=release["model"],
        release_sha=release["release_sha"],
        base_release_sha=release["base_release_sha"],
        activated_at=now.isoformat(),
        effective_date=effective.isoformat(),
    )
    output[PARENT_LINKS[kind]] = parent["release_sha"]
    if kind == "obstacle":
        output["track_code"] = serving.OBSTACLE_TRACK_CODE
    return output, parent


def _proof(snapshots, day, rid, child, parent, cutoff):
    version = child["model_version"]
    path = serving.forecast_path(snapshots, day, rid, model=version)
    forecast = serving.validate_forecast(common.read(path), day, rid, now=cutoff)
    proof_path = path.parent / "inputs" / f"{forecast['input_sha']}.json"
    proof = common.sealed(common.read(proof_path), "input_sha")
    if version == serving.TURF_MATCHUP_AMPLIFIED_MODEL:
        common.require(
            proof["parent_release_sha"] == parent["release_sha"]
            and proof["grandparent_release_sha"]
            == parent["dirt_opponent_weight_release_sha"]
            and not proof["turf_amplified_fallback"],
            "ADJUSTMENT_TURF_INPUT_BINDING",
        )
    else:
        predictor = proof["predictor"]
        common.require(
            predictor["parent_release_sha"] == parent["release_sha"]
            and not predictor["fallback_races"],
            "ADJUSTMENT_OBSTACLE_INPUT_BINDING",
        )


def _check_vectors(reference, published, incumbent, parent_prefix, surface):
    keys = reference[KEYS]
    current = keys.merge(published, on=KEYS, validate="one_to_one")[HEADS].to_numpy(
        float
    )
    parent = keys.merge(incumbent, on=KEYS, validate="one_to_one")[HEADS].to_numpy(
        float
    )
    expected = reference[[f"candidate_{h}" for h in HEADS]].to_numpy(float)
    expected_parent = reference[[f"{parent_prefix}_{h}" for h in HEADS]].to_numpy(float)
    np.testing.assert_allclose(parent, expected_parent, rtol=0, atol=2e-12)
    np.testing.assert_allclose(current, expected, rtol=0, atol=2e-12)
    if surface == "dirt":
        np.testing.assert_array_equal(current, parent)
    return {
        "races": int(reference.race_id.nunique()),
        "runners": len(reference),
        "max_abs_error": float(np.abs(current - expected).max()),
    }


@threadpool_limits.wrap(limits=1)
def preflight(kind, stage, output, effective):
    engine = _engine(kind)
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        release = _install(kind, stage.resolve())
    now = datetime.now(UTC)
    child_raw, parent = _record(kind, release, effective, now)
    child = common.seal(child_raw, "active_sha")
    expected_path = engine.release_path(ROOT).with_name("morning-predictions.parquet")
    expected = pd.read_parquet(expected_path)
    if kind == "obstacle":
        expected = expected.assign(surface="obstacle")
    common.require(
        set(expected.surface) == set(COUNTS[kind])
        and not expected.duplicated(KEYS).any(),
        "ADJUSTMENT_EXPECTED_FIELD_COVERAGE",
    )
    source = prior.p.forecast.c.MORNING
    manifest = publisher.rank._manifest(source, "jrdb-morning-dataset-v1")
    stamps = sorted(expected.race_date.unique())
    bundle = prior._morning_raw(manifest, stamps)
    paths = (
        Path(__file__),
        Path(engine.__file__),
        Path(serving.__file__),
        Path(publisher.__file__),
        expected_path,
        source,
    )
    pins = {str(path): common.file_sha(path) for path in paths}
    totals = {surface: [] for surface in COUNTS[kind]}
    parent_prefix = "v13" if kind == "flat" else "v5"
    with TemporaryDirectory(prefix=f"adjustment-{kind}-") as scratch:
        scratch = Path(scratch).resolve()
        for index, stamp in enumerate(stamps):
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
            members = {
                k: v
                for k, v in bundle[stamp].items()
                if kind != "obstacle" or k in publisher.morning.KINDS
            }
            values = expected.loc[expected.race_date.eq(stamp)]
            wanted = (
                values[KEYS]
                .sort_values([*KEYS[:2], "horse_number"], kind="stable")
                .reset_index(drop=True)
            )
            snapshots = scratch / "primary"
            published, incumbent = prior._replay_day(
                kind,
                snapshots,
                members,
                day,
                wanted,
                cutoff,
                now,
                child,
                parent,
            )
            for rid in wanted.race_id.unique():
                _proof(snapshots, day, rid, child, parent, cutoff)
            if index == 0:
                changed = prior._replay_day(
                    kind,
                    scratch / "odds-perturbed",
                    members,
                    day,
                    wanted,
                    cutoff,
                    now,
                    child,
                    parent,
                    mutate=True,
                )
                for a, b in zip((published, incumbent), changed, strict=True):
                    pd.testing.assert_frame_equal(a, b, check_exact=True)
            for surface, frame in values.groupby("surface", sort=False):
                totals[surface].append(
                    _check_vectors(frame, published, incumbent, parent_prefix, surface)
                )
            print(kind, stamp, int(wanted.race_id.nunique()), flush=True)
    counts = {
        surface: {
            "races": sum(r["races"] for r in parts),
            "runners": sum(r["runners"] for r in parts),
            "max_abs_error": max(r["max_abs_error"] for r in parts),
        }
        for surface, parts in totals.items()
    }
    common.require(
        all(
            (counts[s]["races"], counts[s]["runners"]) == e
            for s, e in COUNTS[kind].items()
        ),
        "ADJUSTMENT_PUBLISH_COUNTS",
    )
    return store.write_json(
        f"{kind}-publisher-preflight.json",
        common.seal(
            {
                "kind": kind,
                "release_sha": release["release_sha"],
                "parent_release_sha": parent["release_sha"],
                "effective_date": effective.isoformat(),
                "counts": counts,
                "source_sha": pins,
                "same_day_odds_invariant": True,
                "whole_publisher_replay": True,
                "dirt_probabilities_equal_parent_bitwise": kind == "flat",
            },
            "preflight_sha",
        ),
    )


def activate(output, effective, *, clock=lambda: datetime.now(UTC)):
    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        old = {kind: select(ROOT, today, now=now) for kind, select in SELECT.items()}
        previous, records, proofs, files = {}, {}, {}, set()
        for kind in ENGINES:
            engine = _engine(kind)
            release = _manifest(engine.release_path(ROOT))
            engine.verify_release(ROOT, release)
            records[kind], previous[kind] = _record(kind, release, effective, now)
            path = store.path(f"{kind}-publisher-preflight.json")
            proof = common.sealed(common.read(path), "preflight_sha")
            common.require(
                proof["kind"] == kind
                and proof["release_sha"] == release["release_sha"]
                and proof["parent_release_sha"] == previous[kind]["release_sha"]
                and proof["effective_date"] == effective.isoformat()
                and proof["whole_publisher_replay"] is True
                and proof["same_day_odds_invariant"] is True
                and all(
                    common.file_sha(p) == sha for p, sha in proof["source_sha"].items()
                ),
                "ADJUSTMENT_PREFLIGHT_DRIFT",
            )
            proofs[kind] = dict(
                path=str(path),
                file_sha=common.file_sha(path),
                preflight_sha=proof["preflight_sha"],
            )
            files.update(release["code_sha"])
        settings_sha = deployment.repin(store, added=tuple(sorted(files)))
        scheduled, created = {}, []
        try:
            for kind, record in records.items():
                path = MARKERS[kind](ROOT)
                scheduled[kind], new = deployment._new_or_existing(path, record, store)
                if new:
                    created.append(path)
            for kind, select in SELECT.items():
                common.require(
                    select(ROOT, today, now=now) == old[kind]
                    and select(ROOT, effective, now=now) == scheduled[kind],
                    "ADJUSTMENT_ACTIVATION_ROUTING",
                )
            return store.write_json(
                "receipt.json",
                common.seal(
                    {
                        "effective_date": effective.isoformat(),
                        "scheduled": scheduled,
                        "previous": previous,
                        "unchanged_today": old,
                        "preflight": proofs,
                        "dirt_probabilities_equal_parent_bitwise": True,
                        "including_same_day_odds_as_probability_input": False,
                        "scheduler_settings_file_sha": settings_sha,
                    },
                    "receipt_sha",
                ),
            )
        except BaseException:
            for path in created:
                path.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("preflight")
    check.add_argument("kind", choices=tuple(ENGINES))
    check.add_argument("--stage", type=Path, required=True)
    commit = sub.add_parser("activate")
    for cmd in (check, commit):
        cmd.add_argument("--effective-date", type=date.fromisoformat, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.action == "preflight":
        print(
            preflight(
                options.kind, options.stage, options.output, options.effective_date
            )
        )
    else:
        print(activate(options.output, options.effective_date))
