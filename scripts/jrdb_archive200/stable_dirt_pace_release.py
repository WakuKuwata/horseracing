"""Apply the frozen JRDB pace adjustment on top of v8 middle-distance dirt."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common

from . import ability_ablation as ability
from . import stable_dirt_draw_release as draw

ROOT = common.ROOT
MODEL = "jrdb-stable-pl-600-turf-identity20-dirt-season125-draw40-pace45-v9"
RULE = "78c97ee9d3c8587ca76f0ca7ee1820dbe2bff90db7be87ea0cefc97d1216c4e5"
STUDY = "stable-v8-dirt-followup-20261202-v1"
STUDY_SHA = "01bd80578a01a65e0081563ce0e4cdd3cae8f432e5f79769186ed5723951fe8b"
ADOPTION = "stable-v8-dirt-followup-adoption-review-20261202-v1"
ADOPTION_SHA = "595f84d8f35b9ed2479926bc83e9be078f8c67b23ea3c57a6cdc97c95df25460"
POOLED_SHA = "18614795c3619e6335cc92e91ccfc01e7e33d39ca437b6c06c5c9edee275bcb2"
SHARE = .45
LIMITS = draw.LIMITS
TRACK_CODE = draw.TRACK_CODE
METRICS = draw.METRICS
RAW_FEATURES = (*draw.FEATURES, "form_early_pos_frac_mean3", "form_finish_gain_frac_mean3",
                "form_first3f_frac_last", "form_last3f_frac_last")
FEATURES = (*draw.FEATURES, "form_early_pos_frac_mean3", "form_finish_gain_frac_mean3",
            "early_late_balance", "late_advantage_under_pressure", "frame_x_field_pressure",
            "frame_x_early_position", "frame_x_late_advantage")
FILES = ("coefficients.json", "evidence.json")


def release_path(root):
    return serving.artifact_root(root) / "releases" / MODEL / "manifest.json"


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _runtime_pins():
    return {Path(source).name: common.file_sha(Path(source)) for source in (__file__, ability.__file__, draw.__file__)}


def _coefficients(raw):
    try:
        model = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        model = np.empty((0, 0))
    common.require(model.shape == (len(FEATURES), 4) and np.isfinite(model).all(),
                   "STABLE_DIRT_PACE_COEFFICIENTS_INVALID")
    return model


def prepare(root=ROOT, *, output=None):
    """Write an immutable runtime release from the screened, fixed middle-distance candidate."""
    studies = root / "artifacts/jrdb-morning-dataset"
    source = studies / STUDY
    report = _sealed(source / "report.json", "report_sha")
    registration = _sealed(source / "registration.json", "registration_sha")
    selection = _sealed(source / "selection.json", "selection_sha")
    adoption = _sealed(studies / ADOPTION / "report.json", "report_sha")
    pooled = _sealed(studies / ADOPTION / "historical-pooled.json", "report_sha")
    parent = _sealed(draw.release_path(root), "release_sha")
    path = source / "coefficients.json"
    coefficient_sha = common.file_sha(path)
    rule = {"family": "draw_field_pressure", "penalty": .04, "scope": "middle", "share": SHARE}
    common.require(
        report["report_sha"] == STUDY_SHA == adoption["fixed_evaluation_report_sha"] == pooled["source_report_sha"]
        and adoption["report_sha"] == ADOPTION_SHA and pooled["report_sha"] == POOLED_SHA
        and report["selection_sha"] == selection["selection_sha"] == adoption["selection_sha"]
        and selection["registration_sha"] == registration["registration_sha"]
        and selection["coefficients_sha"] == adoption["coefficients_sha"] == coefficient_sha
        and selection["by_scope"]["middle"] == RULE == common.digest(rule) == adoption["rule_id"] == pooled["rule"]
        and report["candidate_rules"][RULE] == selection["retained"][RULE] == registration["rules"][RULE] == rule
        and RULE in report["all_three_improved_in_every_fixed_evaluation"]
        and registration["release"] == adoption["adopted_base_release"] == parent["release_sha"]
        and parent["model"] == draw.MODEL and parent["distance_metres_inclusive"] == list(LIMITS)
        and registration["current_jra_win_place_odds_used"] is False,
        "STABLE_DIRT_PACE_EVIDENCE_CHANGED",
    )
    scores = {}
    for period, races in (("2025", 757), ("2026", 662), ("morning", 21)):
        result = report["frozen_checks"][period][RULE]
        losses = result["results"]["middle"]
        common.require(result["races_adjusted"] == races and all(losses[k]["delta"] < 0 for k in METRICS),
                       "STABLE_DIRT_PACE_MIDDLE_GATE_FAILED")
        scores[period] = {"races": races, "losses": losses}
    common.require(
        pooled["races"] == 1419 and all(pooled["pooled_2025_2026"][m]["paired_day95"][1] < 0 for m in METRICS)
        and all(adoption["morning"]["normal"]["leave_one_day"].values()),
        "STABLE_DIRT_PACE_ROBUSTNESS_GATE_FAILED",
    )
    model = _coefficients(common.read(path)["draw_field_pressure/0.04"])
    store = ArtifactStore(release_path(root).parent if output is None else output)
    model_path = store.write_json("coefficients.json", {"features": list(FEATURES), "coefficients": model.tolist()})
    evidence = store.write_json("evidence.json", {
        "fit": registration["fit"], "selection": registration["select"], "middle": scores,
        "research_report_sha": STUDY_SHA, "selection_sha": selection["selection_sha"],
        "adoption_review_sha": ADOPTION_SHA, "pooled_evaluation_sha": POOLED_SHA,
        "research_coefficients_sha": coefficient_sha, "history_lag_days": ability.LAG,
    })
    return store.write_json("manifest.json", common.seal({
        "model": MODEL, "recipe": RULE, "dirt_draw_release_sha": parent["release_sha"],
        "track_code": TRACK_CODE, "distance_metres_inclusive": list(LIMITS), "adjustment_share": SHARE,
        "features": list(FEATURES), "raw_features": list(RAW_FEATURES), "target_market_prices_used": False,
        "code_sha": common.file_sha(Path(__file__)), "runtime_pins": _runtime_pins(),
        "files": {p.name: common.file_sha(p) for p in (model_path, evidence)},
    }, "release_sha"))


def load(root, active, parent):
    path = release_path(root)
    release = _sealed(path, "release_sha")
    current = _sealed(draw.release_path(root), "release_sha")
    common.require(
        release["model"] == active["model_version"] == MODEL
        and release["release_sha"] == active["release_sha"]
        and current["model"] == parent["model_version"] == draw.MODEL
        and release["dirt_draw_release_sha"] == active["dirt_draw_release_sha"]
        == parent["release_sha"] == current["release_sha"]
        and release["recipe"] == RULE and release["track_code"] == TRACK_CODE
        and release["adjustment_share"] == SHARE and release["features"] == list(FEATURES)
        and release["raw_features"] == list(RAW_FEATURES)
        and release["distance_metres_inclusive"] == list(LIMITS)
        and release["target_market_prices_used"] is False
        and release["code_sha"] == common.file_sha(Path(__file__)) and release["runtime_pins"] == _runtime_pins()
        and set(release["files"]) == set(FILES)
        and all(common.file_sha(path.with_name(k)) == v for k, v in release["files"].items()),
        "STABLE_DIRT_PACE_RELEASE_INVALID",
    )
    model = common.read(path.with_name("coefficients.json"))
    common.require(model["features"] == list(FEATURES), "STABLE_DIRT_PACE_FEATURE_ORDER_CHANGED")
    return _coefficients(model["coefficients"])


def _standardize(values):
    present = np.isfinite(values)
    count = np.maximum(present.sum(axis=0), 1)
    mean = np.add.reduceat(np.where(present, values, 0.), [0], axis=0) / count
    centered = np.where(present, values - mean, 0.)
    spread = np.sqrt(np.add.reduceat(centered**2, [0], axis=0) / count)
    return np.clip(centered / np.maximum(spread, 1e-8), -3, 3)


def design(raw):
    """Project one field from v8's official D−7 history, matching the frozen interaction design."""
    early_position, gain, early_split, late_split = raw[:, 3:].T
    split_count = np.isfinite(early_split).sum()
    fast_share = (early_split < .25).sum() / split_count if split_count >= 3 else np.nan
    late_advantage = (.5 - late_split) * fast_share
    normalized = _standardize(np.column_stack((raw[:, :3], early_position, gain,
                                                early_split - late_split, late_advantage)))
    count = np.isfinite(early_position).sum()
    pressure = np.clip((early_position <= .25).sum() / count - .30, -.30, .70) if count >= 3 else 0.
    frame = normalized[:, 0]
    return _standardize(np.column_stack((normalized, frame * pressure, frame * normalized[:, 3],
                                         frame * normalized[:, 6])))


def _adjust_field(prior, shifts):
    count = len(prior)
    k = 3 if count == 3 else 4
    targets = np.array([1, 1, 1, count - 3])[:k]
    rank_mass = np.diff(np.column_stack((np.zeros(count), prior, np.ones(count))), axis=1)
    mass = np.maximum(rank_mass[:, :k], 1e-14) * np.exp(shifts[:, :k])
    for _ in range(200):
        mass /= mass.sum(axis=1, keepdims=True)
        mass *= targets / mass.sum(axis=0)
        error = np.max(np.abs(mass.sum(axis=1) - 1))
        if error < 1e-12:
            break
    if error >= 1e-10:
        return None
    adjusted = np.cumsum(mass, axis=1)[:, :3].clip(0, 1)
    return prior + SHARE * (adjusted - prior)


def apply(rows, sizes, incumbent, coefficients, *, on_fallback=None):
    """Hold v8 on out-of-scope fields and when an eligible field cannot be safely projected."""
    model = _coefficients(coefficients)
    sizes = np.asarray(sizes)
    values = np.asarray(incumbent, dtype=float)
    common.require(
        sizes.ndim == 1 and sizes.dtype.kind in "iu" and (sizes >= 3).all()
        and sizes.sum() == len(rows) and values.shape == (len(rows), 3),
        "STABLE_DIRT_PACE_LAYOUT_INVALID",
    )
    out, fallback = values.copy(), {}
    if len(sizes):
        ends = sizes.cumsum()
        starts = np.r_[0, ends[:-1]]
        ids = rows.race_id.to_numpy(dtype=str)
        common.require(
            draw._valid(values, starts) and rows.race_id.notna().all()
            and np.array_equal(ids, np.repeat(ids[starts], sizes)) and len(set(ids[starts])) == len(sizes),
            "STABLE_DIRT_PACE_BASELINE_INVALID",
        )
        route = ["track_code", "distance"]
        source = rows.reindex(columns=[*route, *RAW_FEATURES])
        numeric = source.apply(pd.to_numeric, errors="coerce")
        bad = (source.notna() & numeric.isna()).any(axis=1).to_numpy()
        track, distance = numeric[route].to_numpy(dtype=float, na_value=np.nan).T
        inputs = numeric[list(RAW_FEATURES)].to_numpy(dtype=float, na_value=np.nan)
        has_schema = set(RAW_FEATURES) <= set(rows)
        for start, end in zip(starts, ends, strict=True):
            section = slice(start, end)
            race_track, metres = track[section], distance[section]
            if not (race_track == TRACK_CODE).any():
                continue
            if not ((race_track == TRACK_CODE).all() and np.isfinite(metres).all()
                    and metres[0] > 0 and metres[0] % 1 == 0 and (metres == metres[0]).all()):
                fallback[ids[start]] = "DIRT_PACE_ROUTE_INCOMPLETE"
                continue
            if not LIMITS[0] <= metres[0] <= LIMITS[1]:
                continue
            current = inputs[section]
            frame, carried, age = current[:, :3].T
            historical = current[:, 3:]
            # Individual missing past runs were part of the frozen fit and are centered at
            # zero after standardization. Malformed card values and missing projection
            # columns make this overlay unavailable for the whole race.
            admissible = has_schema and not bad[section].any() and not np.isinf(current).any()
            admissible &= bool(np.isfinite(current[:, :3]).all()
                               and ((1 <= frame) & (frame <= 8) & (frame % 1 == 0)).all()
                               and (carried > 0).all() and ((age > 0) & (age % 1 == 0)).all())
            bounds = np.array([0., -1., 0., 0.])
            admissible &= bool((np.isnan(historical) | ((historical >= bounds) & (historical <= 1))).all())
            if not admissible:
                fallback[ids[start]] = "DIRT_PACE_INPUT_INCOMPLETE"
                continue
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    adjusted = _adjust_field(values[section], design(current) @ model)
            except FloatingPointError:
                adjusted = None
            if adjusted is None or not draw._valid(adjusted, [0]):
                fallback[ids[start]] = "DIRT_PACE_ADJUSTMENT_UNAVAILABLE"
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
