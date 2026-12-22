"""Package and apply the adopted JRDB card adjustment for middle-distance dirt."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

ROOT = common.ROOT
MODEL = "jrdb-stable-pl-600-turf-identity20-dirt-season125-draw40-v8"
RULE = "ecc1ccb9acd9f9232b2e8dd517f933007a1cffb9781d80fe7e501cb744add4c0"
STUDY = "stable-v7-dirt-feature-combinations-20261202-v1"
STUDY_SHA = "a3a61b2f713625fd3488c422fc0bc9b846228839ac2d9e4c07ede9257185a2a9"
FEATURES = ("frame", "carried_weight", "age")
LIMITS = (1401, 1800)
SHARE = 0.4
TRACK_CODE = 2
METRICS = ("winner_nll", "top2_brier", "place_brier")
FILES = ("coefficients.json", "evidence.json")


def release_path(root):
    return serving.artifact_root(root) / "releases" / MODEL / "manifest.json"


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _coefficients(raw):
    try:
        coefficients = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        coefficients = np.empty((0, 0))
    common.require(
        coefficients.shape == (len(FEATURES), 4) and np.isfinite(coefficients).all(),
        "STABLE_DIRT_DRAW_COEFFICIENTS_INVALID",
    )
    return coefficients


def prepare(root=ROOT, *, output=None):
    """Store an immutable release from the exact rule and coefficient file evaluated."""
    source = root / "artifacts/jrdb-morning-dataset" / STUDY
    report = _sealed(source / "report.json", "report_sha")
    registration = _sealed(source / "registration.json", "registration_sha")
    selection = _sealed(source / "selection.json", "selection_sha")
    parent_path = serving.turf_identity_release_path(root)
    parent = _sealed(parent_path, "release_sha")
    coefficients_path = source / "coefficients.json"
    coefficients_sha = common.file_sha(coefficients_path)
    rule = {"groups": ["draw_and_weight"], "share": SHARE}
    common.require(
        report["report_sha"] == STUDY_SHA
        and report["selection_sha"] == selection["selection_sha"]
        and selection["registration_sha"] == registration["registration_sha"]
        and selection["coefficients_sha"] == coefficients_sha
        and selection["chosen"]["all_dirt"]["individual"] == RULE == common.digest(rule)
        and report["retained"][RULE] == registration["rules"][RULE] == rule
        and registration["v7_release_sha"] == parent["release_sha"]
        and parent["model"] == serving.TURF_IDENTITY_MODEL
        and registration["actual_same_day_win_place_prices_used"] is False
        and registration["race_bands_m"] == ["≤1400", "1401–1800", ">1800"],
        "STABLE_DIRT_DRAW_EVIDENCE_CHANGED",
    )
    scores = {}
    for period, races in (("2025", 757), ("2026", 662), ("morning", 21)):
        result = report["frozen_checks"][period][RULE]["middle"]
        common.require(
            report["coverage"][period]["groups"]["middle"]["race_count"] == races
            and all(result[k]["delta"] < 0 for k in METRICS)
            and (period == "morning" or all(result[k]["paired_day95"][1] < 0 for k in METRICS)),
            "STABLE_DIRT_DRAW_MIDDLE_GATE_FAILED",
        )
        scores[period] = {"races": races, "losses": result}
    coefficients = _coefficients(common.read(coefficients_path)["draw_and_weight"])
    store = ArtifactStore(release_path(root).parent if output is None else output)
    model = store.write_json(
        "coefficients.json", {"features": list(FEATURES), "coefficients": coefficients.tolist()},
    )
    evidence = store.write_json(
        "evidence.json",
        {
            "fit": registration["fit"], "selection": registration["select"],
            "research_report_sha": report["report_sha"], "registration_sha": registration["registration_sha"],
            "selection_sha": selection["selection_sha"], "research_coefficients_sha": coefficients_sha,
            "parent_manifest_sha": common.file_sha(parent_path), "middle": scores,
            "scope": "Middle-distance application chosen after reviewing the fixed all-dirt rule by band.",
        },
    )
    return store.write_json(
        "manifest.json",
        common.seal(
            {
                "model": MODEL, "recipe": RULE, "turf_identity_release_sha": parent["release_sha"],
                "track_code": TRACK_CODE, "distance_metres_inclusive": list(LIMITS),
                "adjustment_share": SHARE, "features": list(FEATURES), "target_market_prices_used": False,
                "code_sha": common.file_sha(Path(__file__)),
                "files": {path.name: common.file_sha(path) for path in (model, evidence)},
            },
            "release_sha",
        ),
    )


def load(root, active, parent):
    path = release_path(root)
    release = _sealed(path, "release_sha")
    current = _sealed(serving.turf_identity_release_path(root), "release_sha")
    common.require(
        release["model"] == active["model_version"] == MODEL
        and release["release_sha"] == active["release_sha"]
        and current["model"] == parent["model_version"] == serving.TURF_IDENTITY_MODEL
        and release["turf_identity_release_sha"] == active["turf_identity_release_sha"]
        == parent["release_sha"] == current["release_sha"]
        and release["recipe"] == RULE and release["track_code"] == TRACK_CODE
        and release["adjustment_share"] == SHARE and release["features"] == list(FEATURES)
        and release["distance_metres_inclusive"] == list(LIMITS)
        and release["target_market_prices_used"] is False
        and release["code_sha"] == common.file_sha(Path(__file__))
        and set(release["files"]) == set(FILES)
        and all(common.file_sha(path.with_name(k)) == v for k, v in release["files"].items()),
        "STABLE_DIRT_DRAW_RELEASE_INVALID",
    )
    model = common.read(path.with_name("coefficients.json"))
    common.require(model["features"] == list(FEATURES), "STABLE_DIRT_DRAW_FEATURE_ORDER_CHANGED")
    return _coefficients(model["coefficients"])


def _valid(values, starts):
    return (
        np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
        and (np.diff(values, axis=1) >= 0).all()
        and np.allclose(np.add.reduceat(values, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0)
    )


def _adjust_field(baseline, data, coefficients):
    size = len(baseline)
    categories = 3 if size == 3 else 4
    required = np.array([1, 1, 1, size - 3])[:categories]
    # Match the selected research rule's per-race standardization and rank masses.
    mean = np.add.reduceat(data, [0], axis=0) / size
    centered = data - mean
    scale = np.sqrt(np.add.reduceat(centered ** 2, [0], axis=0) / size)
    features = np.clip(centered / np.maximum(scale, 1e-8), -3, 3)
    mass = np.diff(np.column_stack((np.zeros(size), baseline, np.ones(size))), axis=1)
    mass = np.maximum(mass[:, :categories], 1e-14) * np.exp(features @ coefficients[:, :categories])
    for _ in range(200):
        mass /= mass.sum(axis=1, keepdims=True)
        mass *= required / mass.sum(axis=0)
        error = np.max(np.abs(mass.sum(axis=1) - 1))
        if error < 1e-12:
            break
    if error >= 1e-10:
        return None
    adjusted = np.cumsum(mass, axis=1)[:, :3].clip(0, 1)
    return baseline + SHARE * (adjusted - baseline)


def apply(rows, sizes, incumbent, coefficients, *, on_fallback=None):
    """Adjust eligible complete fields. Report whole-field fallbacks once, keyed by race ID."""
    coefficients = _coefficients(coefficients)
    sizes = np.asarray(sizes)
    values = np.asarray(incumbent, dtype=float)
    common.require(
        sizes.ndim == 1 and sizes.dtype.kind in "iu" and (sizes >= 3).all()
        and sizes.sum() == len(rows) and values.shape == (len(rows), 3),
        "STABLE_DIRT_DRAW_LAYOUT_INVALID",
    )
    out = values.copy()
    fallback = {}
    if rows.empty:
        if on_fallback is not None:
            on_fallback(fallback)
        return out
    ends = sizes.cumsum()
    starts = np.r_[0, ends[:-1]]
    ids = rows.race_id.to_numpy(dtype=str)
    common.require(
        _valid(values, starts) and rows.race_id.notna().all()
        and np.array_equal(ids, np.repeat(ids[starts], sizes)) and len(set(ids[starts])) == len(sizes),
        "STABLE_DIRT_DRAW_BASELINE_INVALID",
    )
    numeric = rows.reindex(columns=["track_code", "distance", *FEATURES]).apply(pd.to_numeric, errors="coerce")
    track, distance = numeric[["track_code", "distance"]].to_numpy(dtype=float, na_value=np.nan).T
    inputs = numeric[list(FEATURES)].to_numpy(dtype=float, na_value=np.nan)
    for start, end in zip(starts, ends, strict=True):
        section = slice(start, end)
        race_track, metres = track[section], distance[section]
        if not (race_track == TRACK_CODE).any():
            continue
        if not ((race_track == TRACK_CODE).all() and np.isfinite(metres).all()
                and metres[0] > 0 and metres[0] % 1 == 0 and (metres == metres[0]).all()):
            fallback[ids[start]] = "DIRT_DRAW_ROUTE_INCOMPLETE"
            continue
        if not LIMITS[0] <= metres[0] <= LIMITS[1]:
            continue
        data = inputs[section]
        frames, carried, age = data.T
        if not (np.isfinite(data).all() and ((1 <= frames) & (frames <= 8) & (frames % 1 == 0)).all()
                and (carried > 0).all() and ((age > 0) & (age % 1 == 0)).all()):
            fallback[ids[start]] = "DIRT_DRAW_INPUT_INCOMPLETE"
            continue
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                adjusted = _adjust_field(values[section], data, coefficients)
        except FloatingPointError:
            adjusted = None
        if adjusted is None or not _valid(adjusted, [0]):
            fallback[ids[start]] = "DIRT_DRAW_ADJUSTMENT_UNAVAILABLE"
            continue
        out[section] = adjusted
    if on_fallback is not None:
        on_fallback(fallback)
    return out


def mix(root, active, parent, rows, sizes, incumbent, *, on_fallback=None):
    return apply(rows, sizes, incumbent, load(root, active, parent), on_fallback=on_fallback)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    print(prepare(args.root, output=args.output))
