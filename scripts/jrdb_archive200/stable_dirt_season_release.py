"""Deploy the verified preceding-season replacement inside the dirt specialist."""

from __future__ import annotations

import argparse
import datetime as dt

import lightgbm as lgb
import numpy as np

from . import stable_dirt_season_shadow as validated

common, serving = validated.common, validated.serving
ROOT = validated.ROOT
ADOPTION = validated.STUDY.with_name("stable-dirt-archived-adoption-20261201-v1")
METRICS = validated.METRICS


def prepare(root=ROOT):
    parent = validated._sealed(serving.distance_release_path(root), "release_sha")
    report = validated._sealed(ADOPTION / "report.json", "report_sha")
    protocol = validated._sealed(ADOPTION / "registration.json", "registration_sha")
    hold = validated._sealed(validated.STUDY / "report.json", "report_sha")
    anchor = validated._plan()
    common.require(
        report["registration_sha"] == protocol["registration_sha"]
        and report["three_losses_lower_across_years"]["fixed_12_5_vs_v5"] is True
        and protocol["fixed_share"] == validated.SHARE
        and all(
            report["scored"][k]["races"] == size
            for k, size in (("2020", 1570), ("2021", 1626), ("pooled", 3196))
        )
        and all(
            b[1] < 0
            for b in report["scored"]["pooled"]["comparisons"]["fixed_12_5_vs_v5"][
                "all_dirt"
            ]["day95"].values()
        )
        and common.file_sha(serving.distance_release_path(root))
        == protocol["sources"][str(serving.distance_release_path(root))]
        and parent["release_sha"] == anchor["release_sha"]
        and hold["report_sha"] == anchor["research_sha"]
        and hold["fit"]["last_training_day"] == hold["strict_cutoff"] == "2025-12-27",
        "STABLE_DIRT_SEASON_ADOPTION_EVIDENCE_CHANGED",
    )
    directory = serving.season_release_path(root).parent
    store = validated.ArtifactStore(directory)
    files = {}
    for source, rule, name in (
        (validated.MODEL_PATH, "model", "model.txt"),
        (validated.SPEC_PATH, "inputs", "inputs.json"),
    ):
        pin = hold["outputs"][f"2026/{name}"]
        common.require(
            pin == anchor["files"][rule], "STABLE_DIRT_SEASON_MODEL_NOT_APPROVED"
        )
        store.write_bytes(name, validated.dirt_release._file(source, pin).read_bytes())
        files[name] = pin
    return store.write_json(
        "manifest.json",
        common.seal(
            {
                "model": serving.SEASON_MODEL,
                "recipe": validated.RULE,
                "distance_release_sha": parent["release_sha"],
                "base_release_sha": parent["base_release_sha"],
                "distance_limits_metres": parent["distance_limits_metres"],
                "dirt_weights": parent["dirt_weights"],
                "replacement_share": validated.SHARE,
                "last_training_day": hold["strict_cutoff"],
                "training_report_sha": hold["report_sha"],
                "adoption_report_sha": report["report_sha"],
                "files": files,
            },
            "release_sha",
        ),
    )


def _release(root, active, parent):
    path = serving.season_release_path(root)
    release = validated._sealed(path, "release_sha")
    policy = validated.distance_release
    common.require(
        release["release_sha"] == active["release_sha"]
        and release["model"] == active["model_version"] == serving.SEASON_MODEL
        and release["distance_release_sha"]
        == active["distance_release_sha"]
        == parent["release_sha"]
        and release["base_release_sha"]
        == active["base_release_sha"]
        == parent["base_release_sha"]
        and release["recipe"] == validated.RULE
        and release["replacement_share"] == validated.SHARE
        and tuple(release["distance_limits_metres"]) == policy.LIMITS
        and tuple(release["dirt_weights"]) == policy.WEIGHTS,
        "STABLE_DIRT_SEASON_RELEASE_INVALID",
    )
    return path, release


def mix(root, active, parent, rows, sizes, base, incumbent, projection):
    path, release = _release(root, active, parent)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    tracks = rows.track_code.to_numpy(dtype=int)
    dirt = tracks[starts] == 2
    common.require(
        np.array_equal(tracks, np.repeat(tracks[starts], sizes)),
        "STABLE_DIRT_SEASON_FIELD_CHANGED",
    )
    if not dirt.any():
        return incumbent
    common.require(projection is not None, "STABLE_DIRT_SEASON_PROJECTION_MISSING")
    enriched, dirt_sizes, original_spec = projection[:3]
    mask = np.repeat(dirt, sizes)
    from . import stable_forecast as forecast

    keys = forecast.rank.KEYS
    common.require(
        np.array_equal(dirt_sizes, sizes[dirt])
        and enriched[keys].equals(rows.loc[mask, keys].reset_index(drop=True)),
        "STABLE_DIRT_SEASON_FIELD_CHANGED",
    )
    inputs = common.read(
        validated.dirt_release._file(
            path.with_name("inputs.json"), release["files"]["inputs.json"]
        )
    )
    model = lgb.Booster(
        model_file=str(
            validated.dirt_release._file(
                path.with_name("model.txt"), release["files"]["model.txt"]
            )
        )
    )
    common.require(
        all(inputs[k] == original_spec[k] for k in ("numeric", "categorical"))
        and model.feature_name() == inputs["numeric"] + inputs["categorical"]
        and model.num_trees() == validated.dirt_release.TREES,
        "STABLE_DIRT_SEASON_MODEL_INPUTS_CHANGED",
    )
    raw = model.predict(
        validated.design_matrix(enriched, inputs), raw_score=True, num_threads=1
    )
    refine = validated.dirt_release.refinement
    new = refine._marginals(
        raw + refine._offset(enriched), dirt_sizes, validated.dirt_release.TEMPERATURES
    )
    output = incumbent.copy()
    output[mask] = validated._blend(
        incumbent[mask], base[mask], new, enriched.distance.to_numpy(dtype=int)
    )
    return output


def activate(effective, *, root=ROOT, clock=lambda: dt.datetime.now(dt.UTC)):
    now = clock()
    path = serving.season_activation_path(root)
    with common.lock(serving.artifact_root(root) / "activation.lock"):
        parent = serving.distance_activation(root, now=now)
        release_path = serving.season_release_path(root)
        release = validated._sealed(release_path, "release_sha")
        common.require(
            parent and effective >= dt.date.fromisoformat(parent["effective_date"]),
            "STABLE_DIRT_SEASON_PARENT_DATE_INVALID",
        )
        existing = serving.season_activation(root, now=now)
        if existing is not None:
            _release(root, existing, parent)
            common.require(
                existing["effective_date"] == effective.isoformat(),
                "STABLE_DIRT_SEASON_ACTIVATION_CHANGED",
            )
            return path
        common.require(
            effective > now.astimezone(serving.JST).date(),
            "STABLE_DIRT_SEASON_EFFECTIVE_DATE_INVALID",
        )
        active = common.seal(
            {
                "model_version": serving.SEASON_MODEL,
                "release_sha": release["release_sha"],
                "distance_release_sha": parent["release_sha"],
                "base_release_sha": parent["base_release_sha"],
                "activated_at": now.isoformat(),
                "effective_date": effective.isoformat(),
            },
            "active_sha",
        )
        _release(root, active, parent)
        for name, sha in release["files"].items():
            validated.dirt_release._file(release_path.with_name(name), sha)
        return common.write(path, active, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    apply = sub.add_parser("activate")
    apply.add_argument("--effective-date", type=dt.date.fromisoformat, required=True)
    args = parser.parse_args()
    print(prepare() if args.command == "prepare" else activate(args.effective_date))
