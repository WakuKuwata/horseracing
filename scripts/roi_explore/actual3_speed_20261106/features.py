"""Summarize the last three actual starts without carrying older valid clocks forward."""
# ruff: noqa: E402 -- constrain native libraries before importing numerical modules.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["actual3_spdfig_mean", "actual3_spdfig_valid_count", "actual3_spdfig_valid_fraction", "actual_last_spdfig_missing"]
LAST = "actual3_last_run_date"
HISTORY_COLUMNS = [*KEYS, "race_date", "track_type", "spdfig_z", "has_spdfig"]
LAST_RUNS = 3
CONFIG = {"features": EXTRA, "last_observation_column": LAST, "history_limit": LAST_RUNS,
    "selection": "latest3 actual STARTED entries across all surfaces, exact saved horse ID, Rday<T",
    "pool": "all original747430 finite corrected speed observations retained unchanged; left join to all STARTED entries",
    "missing_slots": "stopped, no result, missing clock/baseline or unsupported speed still occupy an actual-start slot; cancelled entries excluded",
    "mean": "mean of finite z within selected actual3; never replace missing slots with older valid observations",
    "valid_count": "finite z count within actual3,0..3; zero without history",
    "valid_fraction": "valid_count/min(3,number of actual prior starts); NaN without history",
    "latest_missing": "latest actual start exists and z missing1, finite z0, no actual historyNaN",
    "no_history": "meanNaN,count0,fractionNaN,latest_missingNaN,LASTNaT",
    "no_valid_in_selected": "actual history exists but selected z all missing:meanNaN,count0,fraction0,latest_missing1",
    "provenance": "latest selected actual STARTED calendar day even if z missing; diagnostic only, never X",
    "target_results_or_prices_used": False, "surface_filter": False, "imputation_or_parameter_fit": False}


def calendar(values):
    days = pd.to_datetime(values, errors="raise")
    if days.isna().any() or days.dt.tz is not None or not days.eq(days.dt.normalize()).all():
        raise ValueError("Nonmissing timezone-free calendar days required")
    return days


def identities(frame, columns=KEYS):
    if frame.columns.duplicated().any() or not set(columns).issubset(frame):
        raise ValueError("Missing or duplicate required columns")
    if frame[list(columns)].isna().any().any() or frame.duplicated(list(columns)).any():
        raise ValueError("Missing or duplicate identities")
    for column in columns:
        if any(not isinstance(v, str) or not v for v in frame[column]):
            raise ValueError("Identities must be exact nonempty strings")


def build_history(races, entries, observations):
    """Preserve every actual start, including one without a valid speed observation."""
    identities(races, ["race_id"])
    identities(entries)
    identities(observations)
    if not {"race_date", "track_type"}.issubset(races) or "entry_status" not in entries:
        raise ValueError("Race dates/surfaces and entry status required")
    if not {"race_date", "spdfig_z"}.issubset(observations):
        raise ValueError("Corrected observation dates/speed required")
    if not entries.race_id.isin(races.race_id).all() or not observations.race_id.isin(races.race_id).all():
        raise ValueError("Entry or observation without exact race metadata")
    race = races[["race_id", "race_date", "track_type"]].copy()
    race["race_date"] = calendar(race.race_date).to_numpy()
    started = entries.loc[entries.entry_status.eq("started"), KEYS].merge(
        race, on="race_id", how="left", sort=False, validate="many_to_one")
    if started.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Ambiguous actual started horse/calendar day")
    obs = observations[[*KEYS, "race_date", "spdfig_z"]].copy()
    obs["race_date"] = calendar(obs.race_date).to_numpy()
    z = obs.spdfig_z.to_numpy(dtype=float)
    if not np.isfinite(z).all() or np.any(np.abs(z) > 5):
        raise ValueError("Original corrected observation pool must have finite clipped z")
    aligned = obs.merge(race[["race_id", "race_date"]], on="race_id", how="left", sort=False,
                        validate="many_to_one", suffixes=("", "_metadata"))
    if not np.array_equal(aligned.race_date.to_numpy(dtype="datetime64[ns]"),
                          aligned.race_date_metadata.to_numpy(dtype="datetime64[ns]")):
        raise ValueError("Corrected observation and exact race calendar date mismatch")
    if not pd.MultiIndex.from_frame(obs[KEYS]).isin(pd.MultiIndex.from_frame(started[KEYS])).all():
        raise ValueError("Corrected observation is not an actual STARTED entry")
    result = started.merge(obs[[*KEYS, "spdfig_z"]], on=KEYS, how="left", sort=False, validate="one_to_one")
    result["spdfig_z"] = result.spdfig_z.astype(np.float64)
    result["has_spdfig"] = np.isfinite(result.spdfig_z.to_numpy(dtype=float))
    result = result.sort_values(["horse_id", "race_date", "race_id"], kind="stable").reset_index(drop=True)[HISTORY_COLUMNS]
    result.attrs["history_audit"] = {"history_races": len(races), "all_entries": len(entries),
        "started_rows": len(result), "cancelled_or_other_entries": len(entries)-len(result),
        "corrected_observations": len(obs), "started_rows_with_z": int(result.has_spdfig.sum()),
        "started_rows_without_z": int((~result.has_spdfig).sum()), "all_surfaces_retained": True}
    return result


def history_features(history, targets):
    """Select actual starts first; summarize finite z only inside the fixed three slots."""
    identities(history)
    identities(targets)
    if not set(HISTORY_COLUMNS).issubset(history) or "race_date" not in targets:
        raise ValueError("Complete actual history and target calendar dates required")
    history = history.reset_index(drop=True)
    rdays = calendar(history.race_date).to_numpy(dtype="datetime64[D]")
    tdays = calendar(targets.race_date).to_numpy(dtype="datetime64[D]")
    if history.assign(_day=rdays).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous actual started horse/calendar day")
    # Materialize each full column once, not once per horse or selected lag.
    z = history.spdfig_z.to_numpy(dtype=float)
    valid = np.isfinite(z)
    if np.any(~valid & ~np.isnan(z)) or np.any(np.abs(z[valid]) > 5):
        raise ValueError("Actual history speed must be finite clipped z or missing")
    if history.has_spdfig.dtype != bool or not np.array_equal(history.has_spdfig.to_numpy(), valid):
        raise ValueError("Actual history observation flags disagree with speed missingness")
    values = np.full((len(targets), 4), np.nan, dtype=np.float64)
    values[:, 1] = 0.
    last = np.full(len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    nselected = np.zeros(len(targets), dtype=np.int64)
    would_carry_older = np.zeros(len(targets), dtype=bool)
    target_groups = targets.groupby("horse_id", sort=False).indices
    for horse, hix in history.groupby("horse_id", sort=False).indices.items():
        ix = target_groups.get(horse)
        if ix is None:
            continue
        ix, hix = np.asarray(ix), np.asarray(hix)
        hix = hix[np.argsort(rdays[hix], kind="stable")]
        dates, hz = rdays[hix], z[hix]
        position = np.searchsorted(dates, tdays[ix], side="left")
        offsets = position[:, None] - np.arange(1, LAST_RUNS+1)[None, :]
        selected = offsets >= 0
        indexes = np.maximum(offsets, 0)
        sampled = hz[indexes]
        observed = selected & np.isfinite(sampled)
        count = observed.sum(axis=1)
        slots = selected.sum(axis=1)
        nselected[ix] = slots
        has_history, has_z = slots > 0, count > 0
        total = np.where(observed, sampled, 0.).sum(axis=1)
        values[ix[has_z], 0] = total[has_z]/count[has_z]
        values[ix, 1] = count
        values[ix[has_history], 2] = count[has_history]/slots[has_history]
        values[ix[has_history], 3] = (~np.isfinite(sampled[has_history, 0])).astype(float)
        last[ix[has_history]] = dates[indexes[has_history, 0]].astype("datetime64[ns]")
        prefix_valid = np.r_[0, np.cumsum(np.isfinite(hz))]
        would_carry_older[ix] = np.minimum(LAST_RUNS, prefix_valid[position]) > count
    present = ~np.isnat(last)
    if not np.all(last[present] < tdays[present]):
        raise ValueError("Same-day or future actual run entered features")
    result = targets[KEYS].reset_index(drop=True).copy()
    for j, name in enumerate(EXTRA):
        result[name] = values[:, j]
    result[LAST] = last
    observed_counts = values[:, 1].astype(np.int64)
    result.attrs["feature_audit"] = {"target_rows": len(targets), "started_history_rows": len(history),
        "target_no_actual_history_rows": int((nselected == 0).sum()),
        "target_with_actual_history_rows": int((nselected > 0).sum()),
        "selected_actual_run_uses": int(nselected.sum()), "selected_finite_z_uses": int(observed_counts.sum()),
        "selected_missing_z_uses": int((nselected-observed_counts).sum()),
        "target_with_finite_selected_z_rows": int((observed_counts > 0).sum()),
        "target_with_only_missing_selected_z_rows": int(((nselected > 0) & (observed_counts == 0)).sum()),
        "target_with_missing_selected_z_rows": int((nselected > observed_counts).sum()),
        "target_latest_started_missing_z_rows": int(np.nansum(values[:, 3])),
        "old_valid3_would_use_older_started_rows": int(would_carry_older.sum()),
        "selected_actual_size_counts": {str(n): int((nselected == n).sum()) for n in range(4)},
        "selected_valid_count_counts": {str(n): int((observed_counts == n).sum()) for n in range(4)},
        "strict_past_all_actual_dates": True, "no_surface_filter": True}
    return result
