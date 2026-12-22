"""Strict-prior distance response with a centered time nuisance ridge term."""
# ruff: noqa: E402 -- constrain numerical libraries before importing them.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import unicodedata
import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["dr_distance_slope", "dr_target_delta", "dr_target_leverage", "dr_effective_n"]
LAST = "dr_last_observation_date"
SURFACES = {"芝": "turf", "turf": "turf", "ダ": "dirt", "ダート": "dirt", "dirt": "dirt"}
EFOLD_DAYS, DISTANCE_SCALE, RIDGE_DISTANCE, RIDGE_TIME, SNAP_ZERO = 365., 400., 5., 5., 1e-12
CONFIG = {"features": EXTRA, "last_observation_column": LAST,
    "surface_aliases": SURFACES, "surface_rule": "NFKC and strip,then exact listed aliases only; no casefold; all other values unsupported",
    "history": "same exact horse ID and canonical flat surface, strictly before target calendar day; all finite corrected V observations",
    "weight": "true exp(-(T-R)/365); 365-day e-fold, not half-life; do not rescale ridge moments",
    "distance_variable": "x=historical_distance/400;xT=target_distance/400",
    "time_nuisance": "t=(R-T)/365; weighted centered jointly with x and z; time coefficient never added to X",
    "ridge": {"distance_penalty": RIDGE_DISTANCE, "time_penalty": RIDGE_TIME, "intercept_penalty": 0},
    "schur_denominator": "A=Sxx+5-Sxt^2/(Stt+5)",
    "distance_slope": "(Sxz-Sxt*Stz/(Stt+5))/A",
    "target_delta": "distance_slope*(xT-xbar)",
    "target_leverage": "(xT-xbar)^2/A; descriptive support diagnostic, not a calibrated prediction variance",
    "effective_n": "sum(w)^2/sum(w^2)",
    "numerics": "maxlog weights only for centers/effective N; true exp weights for ridge centered moments; all-underflow moments0",
    "snap_zero_abs_le": SNAP_ZERO, "snap_columns": EXTRA[:2],
    "no_history": "valid flat surface and positive finite target distance: slope/delta/leverage NaN,effective_n0,lastNaT",
    "unsupported_target": "unknown surface or invalid distance:all4NaN,lastNaT",
    "constant_or_single_distance": "slope/delta0; leverage remains squared target distance displacement divided by Schur denominator",
    "going_used": False, "target_results_or_prices_used": False,
    "global_target_trained_parameter_fits": 0,
    "rowwise_ridge_descriptor_solves": "one deterministic centered two-variable ridge calculation per target with same-surface prior observations",
    "interpretation": "distance-speed response conditional on a shrunken time nuisance; neither physiological aptitude nor causal distance effect is identified"}


def surface(value):
    return SURFACES.get(unicodedata.normalize("NFKC", value).strip()) if isinstance(value, str) else None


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
        raise ValueError("Feature identities must be exact nonempty strings")


def enrich_observations(original, metadata):
    """Add exact pre-existing race surface/distance without changing V observations."""
    _identities(original, KEYS+["race_date", "spdfig_z"])
    needed = ["race_id", "race_date", "track_type", "distance"]
    if not set(needed).issubset(metadata) or metadata.race_id.isna().any() or metadata.race_id.duplicated().any():
        raise ValueError("History metadata requires unique complete race IDs")
    added = ["track_type", "distance", "distance_response_surface"]
    if set(added) & set(original):
        raise ValueError("Enrichment cannot overwrite an original observation column")
    days, race_days = calendar(original.race_date), calendar(metadata.race_date)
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
    for column in ("track_type", "distance"):
        out[column] = aligned[column].to_numpy()
    out["distance_response_surface"] = out.track_type.map(surface)
    distances = pd.to_numeric(out.distance, errors="coerce").to_numpy(float)
    flat = out.distance_response_surface.notna().to_numpy()
    if not np.isfinite(distances[flat]).all() or (distances[flat] <= 0).any():
        raise ValueError("Original flat observation distances must be positive and finite")
    pd.testing.assert_frame_equal(out[original.columns], original.reset_index(drop=True), check_exact=True)
    return out


def response(z, distances, ages, target_distance):
    """Closed-form Schur solve, retaining absolute prior-observation weights."""
    logw = -ages/EFOLD_DAYS
    scaled = np.exp(logw-float(np.max(logw)))
    total = float(scaled.sum())
    x, t = distances/DISTANCE_SCALE, -ages/EFOLD_DAYS
    xbar, tbar, zbar = float(scaled@x/total), float(scaled@t/total), float(scaled@z/total)
    xc, tc, zc = x-xbar, t-tbar, z-zbar
    w = np.exp(logw)
    sxx, sxt, stt = float(w@np.square(xc)), float(w@(xc*tc)), float(w@np.square(tc))
    sxz, stz = float(w@(xc*zc)), float(w@(tc*zc))
    denom = sxx+RIDGE_DISTANCE-sxt*sxt/(stt+RIDGE_TIME)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("Positive finite ridge Schur denominator required")
    beta = (sxz-sxt*stz/(stt+RIDGE_TIME))/denom
    dx = target_distance/DISTANCE_SCALE-xbar
    delta, leverage = beta*dx, dx*dx/denom
    effective_n = total*total/float(scaled@scaled)
    beta = 0. if abs(beta) <= SNAP_ZERO else beta
    delta = 0. if abs(delta) <= SNAP_ZERO else delta
    return (beta, delta, leverage, effective_n), bool(np.all(w == 0.))


def history_features(observations, targets):
    """Four float64 descriptors/LAST in exact target order; all Rday<T."""
    _identities(observations, KEYS+["race_date", "spdfig_z", "track_type", "distance"])
    _identities(targets, KEYS+["race_date", "track_type", "distance"])
    obs_days, target_days = calendar(observations.race_date), calendar(targets.race_date)
    if observations.assign(_day=obs_days.to_numpy()).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous same horse/day observation")
    obs = observations[KEYS+["spdfig_z", "distance", "track_type"]].copy()
    obs["_day"] = obs_days.to_numpy(dtype="datetime64[D]")
    obs["_surface"] = obs.track_type.map(surface)
    obs["_distance"] = pd.to_numeric(obs.distance, errors="coerce").to_numpy(float)
    if not np.isfinite(obs.spdfig_z.to_numpy(float)).all():
        raise ValueError("Nonfinite corrected speed observation")
    flat = obs._surface.notna()
    if not np.isfinite(obs.loc[flat, "_distance"]).all() or obs.loc[flat, "_distance"].le(0).any():
        raise ValueError("Invalid original flat observation distance")
    pools = {}
    selected = obs.loc[flat].sort_values(["horse_id", "_surface", "_day", "race_id"], kind="stable")
    for key, group in selected.groupby(["horse_id", "_surface"], sort=False):
        pools[key] = (group._day.to_numpy(dtype="datetime64[D]"), group.spdfig_z.to_numpy(float), group._distance.to_numpy(float))
    values = np.full((len(targets), 4), np.nan, dtype=np.float64)
    last = np.full(len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    distances = pd.to_numeric(targets.distance, errors="coerce").to_numpy(float)
    surfaces = targets.track_type.map(surface)
    counts = {"unsupported_target_rows": 0, "valid_target_no_history_rows": 0, "valid_target_with_history_rows": 0,
        "used_observation_pairs": 0, "rowwise_ridge_descriptor_solves": 0, "single_observation_rows": 0,
        "constant_distance_rows": 0, "true_weight_all_underflow_rows": 0, "history_rows": len(observations), "flat_history_rows": int(flat.sum())}
    for i, (horse, day, kind, dist) in enumerate(zip(targets.horse_id, target_days.to_numpy(dtype="datetime64[D]"), surfaces, distances, strict=True)):
        if kind is None or pd.isna(kind) or not np.isfinite(dist) or dist <= 0:
            counts["unsupported_target_rows"] += 1
            continue
        values[i, 3] = 0.
        pool = pools.get((horse, kind))
        n = 0 if pool is None else int(np.searchsorted(pool[0], day, side="left"))
        if not n:
            counts["valid_target_no_history_rows"] += 1
            continue
        dates, z, past_distances = [v[:n] for v in pool]
        ages = (day-dates).astype("timedelta64[D]").astype(np.float64)
        if not (ages > 0).all():
            raise ValueError("Same-day/future observation entered feature pool")
        values[i], underflow = response(z, past_distances, ages, dist)
        last[i] = dates[-1].astype("datetime64[ns]")
        counts["valid_target_with_history_rows"] += 1
        counts["used_observation_pairs"] += n
        counts["rowwise_ridge_descriptor_solves"] += 1
        counts["single_observation_rows"] += int(n == 1)
        counts["constant_distance_rows"] += int(np.all(past_distances == past_distances[0]))
        counts["true_weight_all_underflow_rows"] += int(underflow)
    result = targets[KEYS].reset_index(drop=True).copy()
    for j, col in enumerate(EXTRA):
        result[col] = values[:, j]
    result[LAST] = last
    result.attrs["feature_audit"] = counts
    return result
