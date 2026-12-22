"""Validate and enable the accepted odds-free turf clock-profile release."""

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
EXPECTED = adjustment.COUNTS["flat"]
LINK = "turf_connection_release_sha"
CERTIFICATION = (
    replay.p.ROOT / "stable-v15-v7-improvement-review-20261202-v1/summary.json"
)
RULE = "b18ff06939df70c0"


def _record(release, effective, now):
    parent = serving.turf_connection_activation(ROOT, now=now)
    common.require(
        parent
        and parent["release_sha"] == release["parent_release_sha"]
        and parent["base_release_sha"] == release["base_release_sha"]
        and release["model"] == serving.TURF_CLOCK_PROFILE_MODEL
        and effective >= date.fromisoformat(parent["effective_date"])
        and effective > now.astimezone(serving.JST).date(),
        "TURF_CLOCK_PROFILE_PARENT_OR_DATE",
    )
    return {
        "model_version": release["model"],
        "release_sha": release["release_sha"],
        "base_release_sha": release["base_release_sha"],
        LINK: parent["release_sha"],
        "activated_at": now.isoformat(),
        "effective_date": effective.isoformat(),
    }, parent


def _installed(stage):
    from . import stable_turf_clock_profile_release as engine

    release = adjustment._manifest(stage / "manifest.json")
    engine.verify_release(ROOT, release, directory=stage)
    store = ArtifactStore(engine.release_path(ROOT).parent)
    for name, expected in release["files"].items():
        source = stage / name
        common.require(
            common.file_sha(source) == expected, "TURF_CLOCK_PROFILE_STAGE_CHANGED"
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
    evidence = proof["turf_clock_profile"]
    common.require(
        proof["parent_release_sha"]
        == parent["release_sha"]
        == evidence["parent_release_sha"]
        and proof["turf_connection"]["parent_release_sha"]
        == parent["turf_matchup_amplified_release_sha"]
        and evidence["formal_sed"] == proof["recent_formal_sed"]
        and evidence["candidate"] == RULE
        and not proof["turf_clock_profile_fallback"],
        "TURF_CLOCK_PROFILE_PUBLISH_PROOF",
    )


@threadpool_limits.wrap(limits=1)
def preflight(stage, output, effective):
    from . import stable_turf_clock_profile_release as engine

    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        release = _installed(stage.resolve())
    now = datetime.now(UTC)
    raw, parent = _record(release, effective, now)
    child = common.seal(raw, "active_sha")
    expected_path = engine.release_path(ROOT).with_name("morning-predictions.parquet")
    expected = pd.read_parquet(expected_path)
    common.require(
        set(expected.surface) == set(EXPECTED) and not expected.duplicated(KEYS).any(),
        "TURF_CLOCK_PROFILE_STAGE_COVERAGE",
    )
    source = replay.p.forecast.c.MORNING
    manifest = publisher.rank._manifest(source, "jrdb-morning-dataset-v1")
    stamps = sorted(expected.race_date.unique())
    bundle = replay._morning_raw(manifest, stamps)
    totals = {surface: [] for surface in EXPECTED}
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
    with TemporaryDirectory(prefix="turf-clock-profile-") as scratch:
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
            base = scratch / "primary"
            result, prior = replay._replay_day(
                "flat",
                base,
                bundle[stamp],
                day,
                wanted,
                cutoff,
                now,
                child,
                parent,
            )
            for race in wanted.race_id.unique():
                _verify_proof(base, day, race, child, parent, cutoff)
            if index == 0:
                changed = replay._replay_day(
                    "flat",
                    scratch / "quote-perturbed",
                    bundle[stamp],
                    day,
                    wanted,
                    cutoff,
                    now,
                    child,
                    parent,
                    mutate=True,
                )
                for previous, alternate in zip((result, prior), changed, strict=True):
                    pd.testing.assert_frame_equal(previous, alternate, check_exact=True)
            for surface, group in day_rows.groupby("surface", sort=False):
                totals[surface].append(
                    adjustment._check_vectors(group, result, prior, "v15", surface)
                )
            print(stamp, int(wanted.race_id.nunique()), flush=True)
    counts = {
        surface: {
            "races": sum(part["races"] for part in evidence),
            "runners": sum(part["runners"] for part in evidence),
            "max_abs_error": max(part["max_abs_error"] for part in evidence),
        }
        for surface, evidence in totals.items()
    }
    common.require(
        all(
            (counts[key]["races"], counts[key]["runners"]) == limit
            for key, limit in EXPECTED.items()
        ),
        "TURF_CLOCK_PROFILE_PUBLISHED_COUNTS",
    )
    return store.write_json(
        "flat-publisher-preflight.json",
        common.seal(
            {
                "release_sha": release["release_sha"],
                "parent_release_sha": parent["release_sha"],
                "effective_date": effective.isoformat(),
                "counts": counts,
                "source_sha": pins,
                "same_day_odds_invariant": True,
                "whole_publisher_replay": True,
                "dirt_probabilities_equal_parent_bitwise": True,
            },
            "preflight_sha",
        ),
    )


def activate(output, effective, *, clock=lambda: datetime.now(UTC)):
    from . import stable_turf_clock_profile_release as engine

    store = ArtifactStore(output.resolve())
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        now = clock()
        today = now.astimezone(serving.JST).date()
        old = {
            kind: select(ROOT, today, now=now)
            for kind, select in adjustment.SELECT.items()
        }
        hurdle = serving.obstacle_release_for(ROOT, effective, now=now)
        release = adjustment._manifest(engine.release_path(ROOT))
        engine.verify_release(ROOT, release)
        record, parent = _record(release, effective, now)
        file = store.path("flat-publisher-preflight.json")
        proof = common.sealed(common.read(file), "preflight_sha")
        common.require(
            proof["release_sha"] == release["release_sha"]
            and proof["parent_release_sha"] == parent["release_sha"]
            and proof["effective_date"] == effective.isoformat()
            and all(
                common.file_sha(path) == hash_
                for path, hash_ in proof["source_sha"].items()
            )
            and proof["whole_publisher_replay"] is True
            and proof["same_day_odds_invariant"] is True
            and proof["dirt_probabilities_equal_parent_bitwise"] is True,
            "TURF_CLOCK_PROFILE_PREFLIGHT_DRIFT",
        )
        approval = common.sealed(common.read(CERTIFICATION), "summary_sha")
        candidate = approval["turf_selected_candidate"]
        scores = candidate["scores"]
        common.require(
            candidate["id"] == RULE
            and approval["strictly_prior_selected_passes"]["turf"] == [RULE]
            and approval["releases"]
            == {"flat": parent["model_version"], "obstacle": hurdle["model_version"]}
            and all(
                scores[period]["delta"][metric] < 0
                for period in ("teacher", "morning", "2023", "2024", "2025")
                for metric in replay.p.METRICS
            ),
            "TURF_CLOCK_PROFILE_APPROVAL_DRIFT",
        )
        settings_sha = deployment.repin(store, added=tuple(sorted(release["code_sha"])))
        marker = serving.turf_clock_profile_activation_path(ROOT)
        installed, created = deployment._new_or_existing(marker, record, store)
        try:
            scheduled = {"flat": installed, "obstacle": hurdle}
            for kind, select in adjustment.SELECT.items():
                common.require(
                    select(ROOT, today, now=now) == old[kind]
                    and select(ROOT, effective, now=now) == scheduled[kind],
                    "TURF_CLOCK_PROFILE_ACTIVATION_ROUTING",
                )
            return store.write_json(
                "receipt.json",
                common.seal(
                    {
                        "effective_date": effective.isoformat(),
                        "scheduled": scheduled,
                        "changed_components": ["flat"],
                        "previous": {"flat": parent, "obstacle": hurdle},
                        "unchanged_today": old,
                        "including_same_day_odds_as_probability_input": False,
                        "dirt_probabilities_equal_parent_bitwise": True,
                        "scheduler_settings_file_sha": settings_sha,
                        "preflight": {
                            "flat": {
                                "path": str(file),
                                "file_sha": common.file_sha(file),
                                "preflight_sha": proof["preflight_sha"],
                            }
                        },
                        "approval_summary_sha": approval["summary_sha"],
                        "approved_rule": RULE,
                        "morning_runner_win_brier_delta": scores["morning"][
                            "runner_win_brier_delta"
                        ],
                        "additional_2026_winner_nll_delta": scores["2026"]["delta"][
                            "winner_nll"
                        ],
                        "teacher_paired_day95": scores["teacher"]["paired_day95"],
                        "morning_paired_day95": scores["morning"]["paired_day95"],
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
