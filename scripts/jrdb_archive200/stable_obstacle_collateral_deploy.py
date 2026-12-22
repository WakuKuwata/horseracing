"""Validate and enable the accepted odds-free obstacle collateral release."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_adjustment_deploy as adjustment
from . import stable_draw_idm_deploy as deployment
from . import stable_recent_teacher_deploy as replay

ROOT, common, serving = replay.ROOT, replay.common, replay.serving
KEYS, publisher = replay.KEYS, replay.publisher
EXPECTED = adjustment.COUNTS["obstacle"]["obstacle"]
LINK = "obstacle_shift_release_sha"
CERTIFICATION = replay.p.ROOT / "stable-v15-v6-angles-review-20261202-v1/summary.json"
RULE = "b580fd891cd21616"


def _record(release, effective, now):
    parent = serving.obstacle_shift_activation(ROOT, now=now)
    common.require(
        parent
        and parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"]
        and release["model"] == serving.OBSTACLE_COLLATERAL_MODEL
        and type(release["track_code"]) is int
        and release["track_code"] == serving.OBSTACLE_TRACK_CODE
        and effective >= date.fromisoformat(parent["effective_date"])
        and effective > now.astimezone(serving.JST).date(),
        "OBSTACLE_COLLATERAL_PARENT_OR_DATE",
    )
    return {
        "model_version": release["model"],
        "release_sha": release["release_sha"],
        "base_release_sha": release["base_release_sha"],
        LINK: parent["release_sha"],
        "track_code": serving.OBSTACLE_TRACK_CODE,
        "activated_at": now.isoformat(),
        "effective_date": effective.isoformat(),
    }, parent


def _installed(stage):
    from . import stable_obstacle_collateral_release as engine

    release = adjustment._manifest(stage / "manifest.json")
    engine.verify_release(ROOT, release, directory=stage)
    store = ArtifactStore(engine.release_path(ROOT).parent)
    for name, expected in release["files"].items():
        source = stage / name
        common.require(
            common.file_sha(source) == expected, "OBSTACLE_COLLATERAL_STAGE_CHANGED"
        )
        store.write_bytes(name, source.read_bytes())
    store.write_json("manifest.json", release)
    engine.verify_release(ROOT, release)
    return release


def _verify_proof(snapshots, day, rid, child, parent, cutoff):
    path = serving.forecast_path(snapshots, day, rid, model=child["model_version"])
    forecast = serving.validate_forecast(common.read(path), day, rid, now=cutoff)
    proof = common.sealed(
        common.read(path.parent / "inputs" / f"{forecast['input_sha']}.json"),
        "input_sha",
    )
    evidence = proof["predictor"]
    common.require(
        proof["track_code"] == serving.OBSTACLE_TRACK_CODE
        and evidence["parent_release_sha"] == parent["release_sha"]
        and evidence["collateral_recipe"] == RULE
        and not evidence["fallback_races"],
        "OBSTACLE_COLLATERAL_PUBLISH_PROOF",
    )


@threadpool_limits.wrap(limits=1)
def preflight(stage, output, effective):
    from . import stable_obstacle_collateral_release as engine

    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        release = _installed(stage.resolve())
    now = datetime.now(UTC)
    raw, parent = _record(release, effective, now)
    child = common.seal(raw, "active_sha")
    expected_path = engine.release_path(ROOT).with_name("morning-predictions.parquet")
    expected = pd.read_parquet(expected_path)
    common.require(
        not expected.duplicated(KEYS).any()
        and (expected.race_id.nunique(), len(expected)) == EXPECTED,
        "OBSTACLE_COLLATERAL_STAGE_COVERAGE",
    )
    source = replay.p.forecast.c.MORNING
    manifest = publisher.rank._manifest(source, "jrdb-morning-dataset-v1")
    stamps = sorted(expected.race_date.unique())
    bundle = replay._morning_raw(manifest, stamps)
    paths = (
        Path(__file__),
        Path(engine.__file__),
        Path(serving.__file__),
        Path(publisher.__file__),
        Path(replay.__file__),
        Path(adjustment.__file__),
        expected_path,
        source,
        CERTIFICATION,
    )
    pins = {str(path): common.file_sha(path) for path in paths}
    totals = []
    with TemporaryDirectory(prefix="obstacle-collateral-") as scratch:
        scratch = Path(scratch).resolve()
        for index, stamp in enumerate(stamps):
            day = date.fromisoformat(stamp)
            cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
            day_rows = expected.loc[expected.race_date.eq(stamp)]
            wanted = (
                day_rows[KEYS]
                .sort_values([*KEYS[:2], "horse_number"], kind="stable")
                .reset_index(drop=True)
            )
            members = {
                k: member
                for k, member in bundle[stamp].items()
                if k in publisher.morning.KINDS
            }
            target = scratch / "primary"
            result, previous = replay._replay_day(
                "obstacle",
                target,
                members,
                day,
                wanted,
                cutoff,
                now,
                child,
                parent,
            )
            for race in wanted.race_id.unique():
                _verify_proof(target, day, race, child, parent, cutoff)
            if index == 0:
                changed = replay._replay_day(
                    "obstacle",
                    scratch / "quote-perturbed",
                    members,
                    day,
                    wanted,
                    cutoff,
                    now,
                    child,
                    parent,
                    mutate=True,
                )
                for actual, alternate in zip((result, previous), changed, strict=True):
                    pd.testing.assert_frame_equal(actual, alternate, check_exact=True)
            totals.append(
                adjustment._check_vectors(day_rows, result, previous, "v6", "obstacle")
            )
            print(stamp, int(wanted.race_id.nunique()), flush=True)
    counts = {
        "races": sum(part["races"] for part in totals),
        "runners": sum(part["runners"] for part in totals),
        "max_abs_error": max(part["max_abs_error"] for part in totals),
    }
    common.require(
        (counts["races"], counts["runners"]) == EXPECTED,
        "OBSTACLE_COLLATERAL_PUBLISHED_COUNTS",
    )
    return store.write_json(
        "obstacle-publisher-preflight.json",
        common.seal(
            {
                "release_sha": release["release_sha"],
                "parent_release_sha": parent["release_sha"],
                "effective_date": effective.isoformat(),
                "counts": counts,
                "source_sha": pins,
                "same_day_odds_invariant": True,
                "whole_publisher_replay": True,
            },
            "preflight_sha",
        ),
    )


def activate(output, effective, *, clock=lambda: datetime.now(UTC)):
    from . import stable_obstacle_collateral_release as engine

    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        old = {
            kind: select(ROOT, today, now=now)
            for kind, select in adjustment.SELECT.items()
        }
        flat = serving.release_for(ROOT, effective, now=now)
        release = adjustment._manifest(engine.release_path(ROOT))
        engine.verify_release(ROOT, release)
        record, parent = _record(release, effective, now)
        file = store.path("obstacle-publisher-preflight.json")
        proof = common.sealed(common.read(file), "preflight_sha")
        common.require(
            proof["release_sha"] == release["release_sha"]
            and proof["parent_release_sha"] == parent["release_sha"]
            and proof["effective_date"] == effective.isoformat()
            and all(
                common.file_sha(path) == h for path, h in proof["source_sha"].items()
            )
            and proof["whole_publisher_replay"] is True
            and proof["same_day_odds_invariant"] is True,
            "OBSTACLE_COLLATERAL_PREFLIGHT_DRIFT",
        )
        approval = common.sealed(common.read(CERTIFICATION), "summary_sha")
        common.require(
            approval["release_sha"]
            == {"flat": flat["release_sha"], "obstacle": parent["release_sha"]},
            "OBSTACLE_COLLATERAL_APPROVAL_BASELINE",
        )
        candidate = approval["frozen_passes"]["obstacle"][RULE]
        common.require(
            all(
                candidate[period]["delta"][metric] < 0
                for period in ("teacher_2024_2025", "2024", "2025", "morning")
                for metric in replay.p.METRICS
            ),
            "OBSTACLE_COLLATERAL_APPROVAL_DRIFT",
        )
        settings_sha = deployment.repin(store, added=tuple(sorted(release["code_sha"])))
        marker = serving.obstacle_collateral_activation_path(ROOT)
        installed, created = deployment._new_or_existing(marker, record, store)
        try:
            scheduled = {"flat": flat, "obstacle": installed}
            for kind, select in adjustment.SELECT.items():
                common.require(
                    select(ROOT, today, now=now) == old[kind]
                    and select(ROOT, effective, now=now) == scheduled[kind],
                    "OBSTACLE_COLLATERAL_ACTIVATION_ROUTING",
                )
            return store.write_json(
                "receipt.json",
                common.seal(
                    {
                        "effective_date": effective.isoformat(),
                        "scheduled": scheduled,
                        "changed_components": ["obstacle"],
                        "previous": {"flat": flat, "obstacle": parent},
                        "unchanged_today": old,
                        "including_same_day_odds_as_probability_input": False,
                        "scheduler_settings_file_sha": settings_sha,
                        "preflight": {
                            "obstacle": {
                                "path": str(file),
                                "file_sha": common.file_sha(file),
                                "preflight_sha": proof["preflight_sha"],
                            }
                        },
                        "approval_summary_sha": approval["summary_sha"],
                        "approved_rule": RULE,
                        "additional_2026_place_brier_delta": candidate["2026"]["delta"][
                            "place_brier"
                        ],
                        "teacher_paired_day95": candidate["teacher_2024_2025"][
                            "paired_day95"
                        ],
                        "saved_morning_counts": proof["counts"],
                    },
                    "receipt_sha",
                ),
            )
        except BaseException:
            if created:
                marker.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    test = sub.add_parser("preflight")
    test.add_argument("--stage", type=Path, required=True)
    enable = sub.add_parser("activate")
    for action in (test, enable):
        action.add_argument("--effective-date", type=date.fromisoformat, required=True)
        action.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.action == "preflight":
        print(preflight(options.stage, options.output, options.effective_date))
    else:
        print(activate(options.output, options.effective_date))
