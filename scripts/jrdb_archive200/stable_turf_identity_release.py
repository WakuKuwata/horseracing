"""Deploy the validated turf model with restricted feature interactions."""

from __future__ import annotations

import argparse
import datetime as dt

import lightgbm as lgb
import numpy as np

from . import refine_stable_features as fields, refine_stable_search as refinement
from . import stable_turf_release as previous

common, serving, ROOT = previous.common, previous.serving, previous.ROOT
STUDY = previous.STUDY.with_name("stable-turf-feature-interactions-20261201-v1")
ARCHIVE = STUDY.with_name("stable-turf-interactions-archive-replay-20261201-v1")
MODEL_FOLDER = "2026/models/identity_card"
TREES = 70
SHARE = 0.5
TEMPERATURES = (0.85, 1.0, 1.18)
TRIAL = {
    "family": "identity_card",
    "models": ["identity_card"],
    "gate": "all_turf",
    "trees": TREES,
    "replace": SHARE,
}
RULE = common.digest(TRIAL)


def _load(directory, files, base_spec):
    for name in ("inputs.json", "model.txt"):
        common.require(
            common.file_sha(directory / name) == files[name],
            "STABLE_TURF_IDENTITY_FILE_CHANGED",
        )
    spec = common.read(directory / "inputs.json")
    model = lgb.Booster(model_file=str(directory / "model.txt"))
    common.require(
        spec["numeric"] == base_spec["numeric"]
        and spec["categorical"] == base_spec["categorical"]
        and model.feature_name() == spec["numeric"] + spec["categorical"]
        and spec["reference_offset"] == base_spec["reference_offset"] == 0.65
        and tuple(spec["temperatures"]) == TEMPERATURES
        and TREES in spec["rounds"]
        and model.num_trees() == TREES
        and spec["fit"]["date_last"] == "2025-12-27",
        "STABLE_TURF_IDENTITY_INFERENCE_SPEC_CHANGED",
    )
    return model, spec


def prepare(root=ROOT):
    seal = previous._sealed
    season = seal(serving.season_release_path(root), "release_sha")
    turf = seal(serving.turf_release_path(root), "release_sha")
    base_path = serving.refined_release_path(root)
    base = seal(base_path, "release_sha")
    protocol = seal(STUDY / "registration.json", "registration_sha")
    selection = seal(STUDY / "selection.json", "selection_sha")
    report = seal(STUDY / "report.json", "report_sha")
    history_plan = seal(ARCHIVE / "registration.json", "registration_sha")
    history = seal(ARCHIVE / "report.json", "report_sha")
    distance = seal(STUDY / "distance-comparison.json", "distance_sha")
    stability = seal(STUDY / "saved-morning-stability.json", "stability_sha")
    common.require(
        season["release_sha"] == protocol["v6_release_sha"]
        and season["base_release_sha"]
        == turf["base_release_sha"]
        == base["release_sha"]
        and turf["recipe"] == previous.RECIPE
        and turf["weight"] == previous.WEIGHT
        and base["model_year"] == turf["model_year"] == 2026
        and protocol["registration_sha"] == report["registration_sha"]
        and selection["selection_sha"] == report["selection_sha"]
        and report["outputs"]["selection.json"]
        == common.file_sha(STUDY / "selection.json")
        and {**TRIAL, "id": RULE} in selection["trials"]
        and RULE in report["passes_all"]["delta"]
        and history_plan["registration_sha"] == history["registration_sha"]
        and history_plan["source_pins"][str(STUDY / "report.json")]
        == common.file_sha(STUDY / "report.json")
        and RULE in history["improves_three_in_both_years"]
        and report["report_sha"]
        == distance["parent_report_sha"]
        == stability["parent_report_sha"]
        and stability["stability"][RULE]["leave_one_out"]["all_three_improved"]
        == stability["days"]
        == 6
        and all(
            max(b["delta"].values()) < 0
            for c in distance["cohorts"].values()
            for b in c["comparisons"][RULE].values()
        ),
        "STABLE_TURF_IDENTITY_ADOPTION_EVIDENCE_CHANGED",
    )
    directory = serving.turf_identity_release_path(root).parent
    files = {
        name: report["outputs"][f"{MODEL_FOLDER}/{name}"]
        for name in ("model.txt", "inputs.json")
    }
    source = STUDY / MODEL_FOLDER
    _load(source, files, common.read(base_path.with_name("model-inputs.json")))
    store = previous.ArtifactStore(directory)
    for name in files:
        store.write_bytes(name, (source / name).read_bytes())
    return store.write_json(
        "manifest.json",
        common.seal(
            {
                "model": serving.TURF_IDENTITY_MODEL,
                "model_year": base["model_year"],
                "recipe": RULE,
                "trees": TREES,
                "specialist_weight": previous.WEIGHT,
                "specialist_replacement": SHARE,
                "track_code": 1,
                "season_release_sha": season["release_sha"],
                "base_release_sha": base["release_sha"],
                "research_sha": report["report_sha"],
                "archive_sha": history["report_sha"],
                "distance_sha": distance["distance_sha"],
                "morning_stability_sha": stability["stability_sha"],
                "files": files,
            },
            "release_sha",
        ),
    )


def _release(root, active, season):
    path = serving.turf_identity_release_path(root)
    registered = previous._sealed(path, "release_sha")
    common.require(
        registered["release_sha"] == active["release_sha"]
        and registered["model"]
        == active["model_version"]
        == serving.TURF_IDENTITY_MODEL
        and registered["season_release_sha"]
        == active["season_release_sha"]
        == season["release_sha"]
        and registered["base_release_sha"]
        == active["base_release_sha"]
        == season["base_release_sha"]
        and (
            registered["track_code"],
            registered["recipe"],
            registered["trees"],
            registered["specialist_weight"],
            registered["specialist_replacement"],
        )
        == (1, RULE, TREES, previous.WEIGHT, SHARE),
        "STABLE_TURF_IDENTITY_RELEASE_CHANGED",
    )
    return path, registered


def mix(root, active, season, base_spec, rows, sizes, base, incumbent):
    path, release = _release(root, active, season)
    tracks = rows.track_code.to_numpy(dtype=int)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    common.require(
        np.array_equal(tracks, np.repeat(tracks[starts], sizes))
        and np.isin(tracks, (1, 2)).all(),
        "STABLE_TURF_IDENTITY_FIELD_ROUTE_INVALID",
    )
    turf = tracks[starts] == 1
    if not turf.any():
        return incumbent
    mask = np.repeat(turf, sizes)
    model, spec = _load(path.parent, release["files"], base_spec)
    card = fields._field_context(rows.loc[mask].reset_index(drop=True))
    raw = model.predict(
        previous.design_matrix(card, spec),
        num_iteration=TREES,
        raw_score=True,
        num_threads=1,
    )
    specialist = refinement._marginals(
        raw + refinement._offset(card), sizes[turf], spec["temperatures"]
    )
    updated = (1 - previous.WEIGHT) * base[mask] + previous.WEIGHT * specialist
    pred = incumbent.copy()
    pred[mask] += SHARE * (updated - incumbent[mask])
    return pred


def activate(effective, *, root=ROOT, clock=lambda: dt.datetime.now(dt.UTC)):
    now = clock()
    path = serving.turf_identity_activation_path(root)
    with common.lock(serving.artifact_root(root) / "activation.lock"):
        season = serving.season_activation(root, now=now)
        manifest = serving.turf_identity_release_path(root)
        release = previous._sealed(manifest, "release_sha")
        common.require(
            season and effective >= dt.date.fromisoformat(season["effective_date"]),
            "STABLE_TURF_IDENTITY_DATE_INVALID",
        )
        existing = serving.turf_identity_activation(root, now=now)
        if existing is not None:
            _release(root, existing, season)
            common.require(
                existing["effective_date"] == effective.isoformat(),
                "STABLE_TURF_IDENTITY_DATE_CHANGED",
            )
            return path
        common.require(
            effective > now.astimezone(serving.JST).date(),
            "STABLE_TURF_IDENTITY_EFFECTIVE_DATE_INVALID",
        )
        value = common.seal(
            {
                "model_version": serving.TURF_IDENTITY_MODEL,
                "release_sha": release["release_sha"],
                "season_release_sha": season["release_sha"],
                "base_release_sha": season["base_release_sha"],
                "activated_at": now.isoformat(),
                "effective_date": effective.isoformat(),
            },
            "active_sha",
        )
        _release(root, value, season)
        _load(
            manifest.parent,
            release["files"],
            common.read(
                serving.refined_release_path(root).with_name("model-inputs.json")
            ),
        )
        return common.write(path, value, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    start = commands.add_parser("activate")
    start.add_argument("--effective-date", type=dt.date.fromisoformat, required=True)
    args = parser.parse_args()
    print(prepare() if args.command == "prepare" else activate(args.effective_date))
