"""Publish the verified distance weights with the existing dirt specialist."""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

ROOT = common.ROOT
STUDIES = ROOT / "artifacts/jrdb-morning-dataset"
STUDY = STUDIES / "stable-dirt-mix-20261201-v1"
REPLAY = STUDIES / "stable-dirt-mix-2023-20261201-v1"
RULE = "2c3f34c2e041fb4817ee9bc046a0557768ef1b8c5deb07b507c178b1fa6d0c82"
LIMITS = (1400, 1800)
WEIGHTS = (0.25, 0.50, 0.50)
METRICS = ("winner_nll", "top2_brier", "place_brier")


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _verify_trials(cohort):
    candidate = next(row for row in cohort["rules"] if row["id"] == RULE)
    common.require(
        candidate["family"] == "distance"
        and tuple(candidate["weights"]) == WEIGHTS
        and all(candidate["delta_v4"][m] < 0 for m in METRICS),
        "STABLE_DISTANCE_EVIDENCE_CHANGED",
    )
    return {"races": cohort["races"], "delta": candidate["delta_v4"]}


def prepare():
    study = _sealed(STUDY / "report.json", "report_sha")
    frozen = _sealed(STUDY / "selection.json", "selection_sha")
    replay = _sealed(REPLAY / "report.json", "report_sha")
    parent = _sealed(serving.surface_release_path(ROOT), "release_sha")
    common.require(
        study["selected"] == frozen["selected"] == RULE
        and replay["validation_report_sha"] == study["report_sha"]
        and replay["selection_sha"] == frozen["selection_sha"]
        and study["anchor_sha"] == parent["release_sha"]
        and parent["model"] == serving.SURFACE_MODEL
        and parent["dirt_weight"] == WEIGHTS[0],
        "STABLE_DISTANCE_STUDY_CHANGED",
    )
    cohorts = {**study["evidence"], "2023": replay["results"]}
    common.require(
        {k: v["races"] for k, v in cohorts.items()}
        == {"2023": 1561, "2025": 1530, "2026": 1308, "morning": 49},
        "STABLE_DISTANCE_COHORT_CHANGED",
    )
    evidence = {k: _verify_trials(v) for k, v in cohorts.items()}
    path = serving.distance_release_path(ROOT)
    return ArtifactStore(path.parent).write_json(
        path.name,
        common.seal(
            {
                "model": serving.DISTANCE_MODEL,
                "recipe": RULE,
                "surface_release_sha": parent["release_sha"],
                "base_release_sha": parent["base_release_sha"],
                "distance_limits_metres": LIMITS,
                "dirt_weights": WEIGHTS,
                "anchor_dirt_weight": parent["dirt_weight"],
                "study_sha": study["report_sha"],
                "frozen_selection_sha": frozen["selection_sha"],
                "replay_sha": replay["report_sha"],
                "evidence": evidence,
            },
            "release_sha",
        ),
    )


def mix(root, active, parent, rows, sizes, base, previous):
    release = _sealed(serving.distance_release_path(root), "release_sha")
    common.require(
        release["release_sha"] == active["release_sha"]
        and release["model"] == active["model_version"] == serving.DISTANCE_MODEL
        and release["surface_release_sha"]
        == active["surface_release_sha"]
        == parent["release_sha"]
        and release["base_release_sha"]
        == active["base_release_sha"]
        == parent["base_release_sha"]
        and release["recipe"] == RULE
        and tuple(release["distance_limits_metres"]) == LIMITS
        and tuple(release["dirt_weights"]) == WEIGHTS
        and release["anchor_dirt_weight"] == WEIGHTS[0],
        "STABLE_DISTANCE_RELEASE_BINDING_INVALID",
    )
    starts = np.r_[0, sizes.cumsum()[:-1]]
    track = rows.track_code.to_numpy(dtype=int)
    trip = rows.distance.to_numpy(dtype=int)
    common.require(
        np.array_equal(track, np.repeat(track[starts], sizes))
        and np.array_equal(trip, np.repeat(trip[starts], sizes))
        and np.isin(track, (1, 2)).all()
        and (trip > 0).all(),
        "STABLE_DISTANCE_WHOLE_FIELD_REQUIRED",
    )
    bin_ids = np.searchsorted(LIMITS, trip[starts], side="left")
    weights = np.asarray(WEIGHTS)[bin_ids]
    apply = (track[starts] == 2) & (weights != WEIGHTS[0])
    result = previous.copy()
    mask = np.repeat(apply, sizes)
    # V4 is base + 0.25 * (specialist - base). Substitute the verified weight.
    factor = np.repeat(weights / WEIGHTS[0] - 1, sizes)[mask, None]
    values = previous[mask] + (previous[mask] - base[mask]) * factor
    common.require(
        np.isfinite(values).all()
        and np.all(values >= -1e-12)
        and np.all(values <= 1 + 1e-12)
        and np.all(np.diff(values, axis=1) >= -1e-12),
        "STABLE_DISTANCE_MIX_PROBABILITIES_INVALID",
    )
    result[mask] = np.maximum.accumulate(np.clip(values, 0, 1), axis=1)
    return result


def activate(effective, *, clock=lambda: dt.datetime.now(dt.UTC)):
    now = clock()
    path = serving.distance_activation_path(ROOT)
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        parent = serving.surface_activation(ROOT, now=now)
        release = _sealed(serving.distance_release_path(ROOT), "release_sha")
        common.require(
            parent
            and parent["release_sha"] == release["surface_release_sha"]
            and parent["base_release_sha"] == release["base_release_sha"]
            and effective >= dt.date.fromisoformat(parent["effective_date"]),
            "STABLE_DISTANCE_PARENT_RELEASE_CHANGED",
        )
        prior = serving.distance_activation(ROOT, now=now)
        if prior is not None:
            common.require(
                prior["release_sha"] == release["release_sha"]
                and prior["effective_date"] == effective.isoformat(),
                "STABLE_DISTANCE_ACTIVE_DIFFERS",
            )
            return path
        common.require(
            effective > now.astimezone(serving.JST).date(),
            "STABLE_DISTANCE_EFFECTIVE_DATE_INVALID",
        )
        return common.write(
            path,
            common.seal(
                {
                    "model_version": serving.DISTANCE_MODEL,
                    "release_sha": release["release_sha"],
                    "surface_release_sha": parent["release_sha"],
                    "base_release_sha": parent["base_release_sha"],
                    "activated_at": now.isoformat(),
                    "effective_date": effective.isoformat(),
                },
                "active_sha",
            ),
            immutable=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    activation = commands.add_parser("activate")
    activation.add_argument(
        "--effective-date", type=dt.date.fromisoformat, required=True
    )
    args = parser.parse_args()
    print(prepare() if args.action == "prepare" else activate(args.effective_date))
