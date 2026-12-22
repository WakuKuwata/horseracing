"""Distance-by-going conditional summaries of immutable corrected speed history."""
# ruff: noqa: E402 -- set native numerical thread limits before library imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import unicodedata
import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["jointcond_spdfig_mean", "jointcond_spdfig_delta", "jointcond_spdfig_effective_n", "jointcond_spdfig_similarity_share"]
LAST = "jointcond_last_observation_date"
SURFACES = {"芝": "turf", "turf": "turf", "ダ": "dirt", "ダート": "dirt", "dirt": "dirt"}
EFOLD_DAYS, DISTANCE_SCALE, SNAP_ZERO = 365., 400., 1e-12
CONFIG = {"features": EXTRA, "last_observation_column": LAST,
    "surface_aliases": SURFACES, "surface_rule": "NFKC and strip,then exact listed aliases only; no casefold; all other values unsupported",
    "going_aliases_after_NFKC_strip": {"良": 0, "稍": 1, "稍重": 1, "重": 2, "不": 3, "不良": 3},
    "going_factor": "known equal1; known different0.5; either unknown neutral1",
    "history": "same exact horse ID and canonical flat surface, strictly before target calendar day",
    "age_weights": "exp(-age_days/365),365-day e-folding time,not half-life",
    "distance_weights": "exp(-0.5*((past_distance-target_distance)/400)^2)",
    "conditional_mean": "sum(w*z)/sum(w)", "delta": "conditional_mean minus sum(w0*z)/sum(w0)",
    "effective_n": "sum(w)^2/sum(w^2)", "similarity_share": "sum(w)/sum(w0)",
    "numerics": "float64 logweights,max-shift separately for w/w0; actual share from log-sum difference may underflow0",
    "snap_zero_abs_le": SNAP_ZERO,
    "no_history": "known target surface and positive finite distance:mean/deltaNaN,effective_n/share0,lastNaT",
    "unsupported_target": "unknown surface or invalid distance:all4NaN,lastNaT",
    "unknown_going": "neutral weighting,not an observed match",
    "target_results_or_prices_used": False,
}


def surface(value):
    return SURFACES.get(unicodedata.normalize("NFKC", value).strip()) if isinstance(value, str) else None


def going(value):
    if not isinstance(value, str):
        return None
    return CONFIG["going_aliases_after_NFKC_strip"].get(unicodedata.normalize("NFKC", value).strip())


def calendar(values):
    days = pd.to_datetime(values, errors="raise")
    if days.isna().any() or days.dt.tz is not None or not days.eq(days.dt.normalize()).all():
        raise ValueError("Strict nonmissing timezone-free calendar days required")
    return days


def _identities(frame, required):
    if not set(required).issubset(frame) or frame.columns.duplicated().any():
        raise ValueError("Missing or duplicate required feature columns")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate race/horse identity")
    if any(not isinstance(v, str) or not v for c in KEYS for v in frame[c]):
        raise ValueError("Feature identities must be nonempty strings")


def enrich_observations(original, metadata):
    """Join unique race metadata without changing a corrected observation value."""
    _identities(original, KEYS+["race_date", "spdfig_z"])
    needed = ["race_id", "race_date", "track_type", "distance", "going"]
    if not set(needed).issubset(metadata) or metadata.race_id.isna().any() or metadata.race_id.duplicated().any():
        raise ValueError("History metadata requires unique complete race IDs")
    added = ["track_type", "distance", "going", "jointcond_surface", "jointcond_going_code"]
    if set(added) & set(original):
        raise ValueError("Enrichment cannot overwrite an original observation column")
    days = calendar(original.race_date)
    race_days = calendar(metadata.race_date)
    aligned = metadata.assign(race_date=race_days.to_numpy()).set_index("race_id")
    if not original.race_id.isin(aligned.index).all():
        raise ValueError("Observation lacks exact history race metadata")
    aligned = aligned.loc[original.race_id]
    if not np.array_equal(days.to_numpy(dtype="datetime64[ns]"), pd.to_datetime(aligned.race_date).to_numpy(dtype="datetime64[ns]")):
        raise ValueError("Observation/history race date mismatch")
    if original.assign(_day=days.to_numpy()).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous same horse/day in observation pool")
    z = original.spdfig_z.to_numpy(float)
    if not np.isfinite(z).all() or (abs(z) > 5).any():
        raise ValueError("Corrected observation pool must retain finite clipped speed z")
    out = original.reset_index(drop=True).copy()
    for column in ("track_type", "distance", "going"):
        out[column] = aligned[column].to_numpy()
    out["jointcond_surface"] = out.track_type.map(surface)
    out["jointcond_going_code"] = out.going.map(going)
    distance = pd.to_numeric(out.distance, errors="coerce").to_numpy(float)
    flat = out.jointcond_surface.notna().to_numpy()
    if not np.isfinite(distance[flat]).all() or (distance[flat] <= 0).any():
        raise ValueError("Original flat observation distances must be positive and finite")
    pd.testing.assert_frame_equal(out[original.columns], original.reset_index(drop=True), check_exact=True)
    return out


def _weighted(z, logw):
    maximum = float(np.max(logw))
    if not np.isfinite(maximum):
        raise ValueError("Finite relative logweights required")
    scaled = np.exp(logw-maximum)
    total = float(scaled.sum())
    return float(scaled @ z/total), total*total/float(scaled @ scaled), maximum+float(np.log(total))


def history_features(observations, targets):
    """Return4 float64 columns/provenance in target order, excluding all same-day runs."""
    _identities(observations, KEYS+["race_date", "spdfig_z", "track_type", "distance", "going"])
    _identities(targets, KEYS+["race_date", "track_type", "distance", "going"])
    obs_days, target_days = calendar(observations.race_date), calendar(targets.race_date)
    if observations.assign(_day=obs_days.to_numpy()).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous same horse/day observation")
    obs = observations[KEYS+["spdfig_z", "distance", "going", "track_type"]].copy()
    obs["_day"] = obs_days.to_numpy(dtype="datetime64[D]")
    obs["_surface"], obs["_going"] = obs.track_type.map(surface), obs.going.map(going)
    obs["_distance"] = pd.to_numeric(obs.distance, errors="coerce").to_numpy(float)
    if not np.isfinite(obs.spdfig_z.to_numpy(float)).all():
        raise ValueError("Nonfinite corrected speed observation")
    flat = obs._surface.notna()
    if not np.isfinite(obs.loc[flat, "_distance"]).all() or obs.loc[flat, "_distance"].le(0).any():
        raise ValueError("Invalid original flat observation distance")
    pools = {}
    selected = obs.loc[flat].sort_values(["horse_id", "_surface", "_day", "race_id"], kind="stable")
    for key, group in selected.groupby(["horse_id", "_surface"], sort=False):
        pools[key] = (group._day.to_numpy(dtype="datetime64[D]"), group.spdfig_z.to_numpy(float),
                      group._distance.to_numpy(float), group._going.to_numpy(float))
    values = np.full((len(targets), 4), np.nan, dtype=np.float64)
    last = np.full(len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    distances = pd.to_numeric(targets.distance, errors="coerce").to_numpy(float)
    surfaces, goings = targets.track_type.map(surface), targets.going.map(going)
    counts = {"unsupported_target_rows": 0, "valid_target_no_history_rows": 0, "valid_target_with_history_rows": 0,
        "used_observation_pairs": 0, "known_equal_going_pairs": 0, "known_different_going_pairs": 0,
        "unknown_neutral_going_pairs": 0, "similarity_share_underflow_rows": 0}
    for i, (horse, day, kind, dist, target_going) in enumerate(zip(targets.horse_id, target_days.to_numpy(dtype="datetime64[D]"), surfaces, distances, goings, strict=True)):
        if kind is None or pd.isna(kind) or not np.isfinite(dist) or dist <= 0:
            counts["unsupported_target_rows"] += 1
            continue
        values[i, 2:] = 0.
        pool = pools.get((horse, kind))
        n = 0 if pool is None else int(np.searchsorted(pool[0], day, side="left"))
        if not n:
            counts["valid_target_no_history_rows"] += 1
            continue
        dates, z, past_distances, past_going = [v[:n] for v in pool]
        age = (day-dates).astype("timedelta64[D]").astype(np.float64)
        if not (age > 0).all():
            raise ValueError("Same-day/future observation entered feature pool")
        logw0 = -age/EFOLD_DAYS
        comparable = np.isfinite(past_going) & pd.notna(target_going)
        different = comparable & (past_going != target_going)
        distance_log = -.5*np.square((past_distances-dist)/DISTANCE_SCALE)
        logw = logw0+distance_log+np.where(different, np.log(.5), 0.)
        conditional, effective_n, log_total = _weighted(z, logw)
        baseline, _, log_total0 = _weighted(z, logw0)
        delta = conditional-baseline
        conditional = 0. if abs(conditional) <= SNAP_ZERO else conditional
        delta = 0. if abs(delta) <= SNAP_ZERO else delta
        share = float(np.exp(min(0., log_total-log_total0)))
        values[i] = conditional, delta, effective_n, share
        last[i] = dates[-1].astype("datetime64[ns]")
        counts["valid_target_with_history_rows"] += 1
        counts["used_observation_pairs"] += n
        counts["known_equal_going_pairs"] += int((comparable & ~different).sum())
        counts["known_different_going_pairs"] += int(different.sum())
        counts["unknown_neutral_going_pairs"] += int((~comparable).sum())
        counts["similarity_share_underflow_rows"] += int(share == 0.)
    result = targets[KEYS].reset_index(drop=True).copy()
    for j, col in enumerate(EXTRA):
        result[col] = values[:, j]
    result[LAST] = last
    result.attrs["feature_audit"] = {**counts,
        "history_rows": len(observations), "flat_history_rows": int(flat.sum()),
        "known_going_flat_history_rows": int((flat & obs._going.notna()).sum()),
        "known_going_target_rows": int(goings.notna().sum()),
        "known_going_target_rate": float(goings.notna().mean()) if len(targets) else None,
        "known_going_flat_history_rate": float(obs.loc[flat, "_going"].notna().mean()) if flat.any() else None}
    return result
