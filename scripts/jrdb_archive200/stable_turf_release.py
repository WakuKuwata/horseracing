"""Install and apply the verified all-turf JRDB probability specialist."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import lightgbm as lgb
import numpy as np
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

ROOT = common.ROOT
STUDY = ROOT / "artifacts/jrdb-morning-dataset/stable-lite-probability240-20261201-v1"
RECIPE = "8ac22c4dc0988f576330d804ddc38a6a2da4ba52e4184195256ecd35b630f1f9"
METRICS = ("winner_nll", "top2_brier", "place_brier")
TREES = 50
WEIGHT = 0.4


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _load(directory, files, base_spec):
    for name in ("inputs.json", "model.txt"):
        common.require(
            common.file_sha(directory / name) == files[name],
            "STABLE_TURF_ARTIFACT_CHANGED",
        )
    spec = common.read(directory / "inputs.json")
    model = lgb.Booster(model_file=str(directory / "model.txt"))
    temperatures = spec["temperatures"]
    common.require(
        spec["numeric"] == base_spec["numeric"]
        and spec["categorical"] == base_spec["categorical"]
        and model.feature_name() == spec["numeric"] + spec["categorical"]
        and spec["reference_offset"] == base_spec["reference_offset"] == 0.65
        and TREES in spec["rounds"]
        and model.num_trees() >= TREES
        and len(temperatures) == 3
        and all(np.isfinite(v) and v > 0 for v in temperatures),
        "STABLE_TURF_INFERENCE_SPEC_CHANGED",
    )
    return model, spec


def prepare():
    report = _sealed(STUDY / "report.json", "report_sha")
    registration = _sealed(STUDY / "registration.json", "registration_sha")
    selection = _sealed(STUDY / "selection.json", "selection_sha")
    trial = next(t for t in selection["candidates"] if t["id"] == RECIPE)
    common.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"]
        and trial
        == {
            "id": RECIPE,
            "scope": "all_turf",
            "loss": "place_priority",
            "profile": "compact",
            "trees": TREES,
            "weight": WEIGHT,
        },
        "STABLE_TURF_SELECTION_CHANGED",
    )
    for cohort in (*report["replays"].values(), report["saved_morning"]):
        turf = cohort["scopes"]["all_turf"]
        result = next(t for t in turf["trials"] if t["id"] == RECIPE)
        common.require(
            all(result["metrics"][m] < turf["production"][m] for m in METRICS),
            "STABLE_TURF_PROBABILITY_EVIDENCE_CHANGED",
        )
    base_path = serving.refined_release_path(ROOT)
    base = _sealed(base_path, "release_sha")
    common.require(
        registration["release_sha"] == base["release_sha"]
        and base["model"] == serving.REFINED_MODEL,
        "STABLE_TURF_BASE_RELEASE_CHANGED",
    )
    directory = Path("2026/models/all_turf/place_priority/compact")
    files = {
        name: report["outputs"][str(directory / name)]
        for name in ("inputs.json", "model.txt")
    }
    _load(STUDY / directory, files, common.read(base_path.parent / "model-inputs.json"))
    store = ArtifactStore(serving.turf_release_path(ROOT).parent)
    for name in files:
        store.write_bytes(name, (STUDY / directory / name).read_bytes())
    release = common.seal(
        {
            "model": serving.TURF_MODEL,
            "model_year": base["model_year"],
            "recipe": RECIPE,
            "trees": TREES,
            "weight": WEIGHT,
            "track_code": 1,
            "base_release_sha": base["release_sha"],
            "history_release_sha": base["history_release_sha"],
            "study_sha": report["report_sha"],
            "files": files,
        },
        "release_sha",
    )
    return store.write_json("manifest.json", release)


def mix(root, active, base_release, base_spec, rows, sizes, probabilities):
    from . import refine_stable_features as fields, refine_stable_search as refinement

    path = serving.turf_release_path(root)
    release = _sealed(path, "release_sha")
    common.require(
        release["model"] == active["model_version"] == serving.TURF_MODEL
        and release["release_sha"] == active["release_sha"]
        and release["base_release_sha"]
        == active["base_release_sha"]
        == base_release["release_sha"]
        and release["history_release_sha"] == base_release["history_release_sha"]
        and release["model_year"] == base_release["model_year"]
        and (
            release["track_code"],
            release["recipe"],
            release["trees"],
            release["weight"],
        )
        == (1, RECIPE, TREES, WEIGHT),
        "STABLE_TURF_RELEASE_BINDING_INVALID",
    )
    starts = np.r_[0, sizes.cumsum()[:-1]]
    tracks = rows.track_code.to_numpy()
    race_tracks = tracks[starts]
    common.require(
        np.array_equal(tracks, np.repeat(race_tracks, sizes))
        and np.isin(race_tracks, (1, 2)).all(),
        "STABLE_TURF_FIELD_ROUTE_INVALID",
    )
    turf = race_tracks == 1
    if not turf.any():
        return probabilities
    mask = np.repeat(turf, sizes)
    model, spec = _load(path.parent, release["files"], base_spec)
    card = fields._field_context(rows.loc[mask].reset_index(drop=True))
    raw = model.predict(
        design_matrix(card, spec), num_iteration=TREES, raw_score=True, num_threads=1
    )
    specialist = refinement._marginals(
        raw + refinement._offset(card), sizes[turf], spec["temperatures"]
    )
    out = probabilities.copy()
    out[mask] = (1 - WEIGHT) * probabilities[mask] + WEIGHT * specialist
    return out


def activate(effective, *, clock=lambda: dt.datetime.now(dt.UTC)):
    now = clock()
    path = serving.turf_activation_path(ROOT)
    with common.lock(serving.artifact_root(ROOT) / "activation.lock"):
        base = serving.active_release(ROOT, now=now)
        release_path = serving.turf_release_path(ROOT)
        release = _sealed(release_path, "release_sha")
        common.require(
            base and base["release_sha"] == release["base_release_sha"],
            "STABLE_TURF_BASE_RELEASE_CHANGED",
        )
        prior = serving.turf_activation(ROOT, now=now)
        if prior is not None:
            common.require(
                prior["release_sha"] == release["release_sha"]
                and prior["effective_date"] == effective.isoformat(),
                "STABLE_TURF_ACTIVE_DIFFERS",
            )
            return path
        common.require(
            effective > now.astimezone(serving.JST).date(),
            "STABLE_TURF_EFFECTIVE_DATE_INVALID",
        )
        _load(
            release_path.parent,
            release["files"],
            common.read(
                serving.refined_release_path(ROOT).parent / "model-inputs.json"
            ),
        )
        return common.write(
            path,
            common.seal(
                {
                    "model_version": serving.TURF_MODEL,
                    "release_sha": release["release_sha"],
                    "base_release_sha": base["release_sha"],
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
