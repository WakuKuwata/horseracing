"""Strict-prior observed birth dates and focal-excluded maturity comparison."""
# ruff: noqa: E402 -- numerical thread limits precede imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["birth_exact_age_months", "birth_peer_age_advantage_months"]
LAST = "birth_last_observation_date"
DAYS_PER_MONTH, MAX_AGE_DAYS = 30.4375, 30 * 365.2425
GRAPH = KEYS + ["race_date"] + EXTRA + ["birth_date", "birth_first_observed_date",
    "birth_conflict_observed_date", "birth_reason", "birth_peer_count", "birth_peer_mean_epoch_day",
    "birth_peer_last_source_date", LAST]
CONFIG = {"features": EXTRA, "last_observation_column": LAST, "days_per_month": DAYS_PER_MONTH,
    "max_age_days_exclusive": MAX_AGE_DAYS, "availability": "raw first observation day strictly before target day",
    "identity": "exact horse_id only; no nk alias inference", "conflicts": "unknown only after second distinct DOB observed strictly before target day",
    "exact_age": "(target day minus resolved DOB)/30.4375; 0<age_days<30*365.2425",
    "relative_age": "(mean DOB of other known same-birth-year starters minus focal DOB)/30.4375",
    "no_peer": "NaN, not zero; omit focal and missing/conflicting DOB", "graph_columns": GRAPH,
    "source": "birthdate-inventory-20261106 distinct-DOB first observation events",
    "new_parameter_fits": 0, "target_outcomes_or_prices_used": False}


def calendar(values):
    dates = pd.to_datetime(values, errors="raise")
    if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Nonmissing timezone-free calendar dates required")
    return dates


def event_index(events):
    required = ["horse_id", "birth_date", "first_observed_date"]
    if events.columns.duplicated().any() or not set(required).issubset(events):
        raise ValueError("Invalid birth observation columns")
    if events[required].isna().any().any() or events.duplicated(["horse_id", "birth_date"]).any():
        raise ValueError("Birth observations require unique horse/DOB events")
    if any(not isinstance(h, str) or not h for h in events.horse_id):
        raise ValueError("Exact horse string IDs required")
    data = events[required].copy()
    data["birth_date"], data["first_observed_date"] = calendar(data.birth_date), calendar(data.first_observed_date)
    if not data.birth_date.lt(data.first_observed_date).all():
        raise ValueError("DOB must predate its observation")
    data = data.sort_values(["horse_id", "first_observed_date", "birth_date"], kind="stable")
    first = data.drop_duplicates("horse_id", keep="first").set_index("horse_id")
    second = data.loc[data.groupby("horse_id", sort=False).cumcount().eq(1)].set_index("horse_id")
    result = first.rename(columns={"birth_date": "first_birth", "first_observed_date": "first_seen"})
    result["conflict_seen"] = second.first_observed_date.reindex(result.index)
    return result


def history_features(events, targets):
    if targets.columns.duplicated().any() or not set(KEYS + ["race_date"]).issubset(targets):
        raise ValueError("Missing or duplicate target columns")
    if targets[KEYS].isna().any().any() or targets.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate target keys")
    if any(not isinstance(h, str) or not h for c in KEYS for h in targets[c]):
        raise ValueError("Exact nonempty target string IDs required")
    if set(EXTRA + [LAST]) & set(targets):
        raise ValueError("Cannot overwrite birth features")
    day = calendar(targets.race_date).reset_index(drop=True)
    if not targets.assign(_day=day.to_numpy()).groupby("race_id")._day.nunique().eq(1).all():
        raise ValueError("Race must have one target day")
    index = event_index(events)
    selected = index.reindex(targets.horse_id.to_numpy()).reset_index(drop=True)
    seen, birth, conflict = selected.first_seen, selected.first_birth, selected.conflict_seen
    prior = seen.lt(day)
    conflicting = prior & conflict.lt(day)
    age_days = (day - birth).dt.total_seconds().to_numpy() / 86400.
    plausible = (age_days > 0) & (age_days < MAX_AGE_DAYS)
    known = prior.to_numpy() & ~conflicting.to_numpy() & plausible
    n = len(targets)
    reason = np.full(n, "no_prior_valid_DOB", dtype=object)
    reason[prior.to_numpy() & ~plausible] = "age_out_of_range"
    reason[conflicting.to_numpy()] = "conflicting_prior_DOB"
    reason[known] = "known_prior_DOB"
    resolved = birth.where(known)
    first_seen = seen.where(prior)
    known_conflict = conflict.where(conflicting)
    epoch = pd.Timestamp("1970-01-01")
    dob_days = (resolved - epoch).dt.total_seconds() / 86400.
    work = pd.DataFrame({"race_id": targets.race_id.to_numpy(), "birth_year": resolved.dt.year,
                         "dob_days": dob_days, "seen": seen.where(known)})
    groups = work.groupby(["race_id", "birth_year"], sort=False, dropna=True)
    count = groups.dob_days.transform("count").fillna(0).to_numpy(np.int64)
    total = groups.dob_days.transform("sum").to_numpy(float)
    peers = np.where(known, np.maximum(count - 1, 0), 0)
    mean = np.full(n, np.nan)
    valid_peer = known & (peers > 0)
    mean[valid_peer] = (total[valid_peer] - dob_days.to_numpy()[valid_peer]) / peers[valid_peer]
    advantage = (mean - dob_days.to_numpy()) / DAYS_PER_MONTH
    # The combined source max includes focal and donors. For peer-only max,
    # temporarily remove focal from each small whole-field group.
    peer_last = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    seen_values = seen.to_numpy(dtype="datetime64[ns]")
    for ix in groups.indices.values():
        ix = np.asarray(ix, dtype=int)
        if len(ix) > 1:
            order = ix[np.argsort(seen_values[ix], kind="stable")]
            for focal in ix:
                peer_last[focal] = seen_values[order[-2] if order[-1] == focal else order[-1]]
    last = seen.where(known).to_numpy(dtype="datetime64[ns]").copy()
    has_peer = ~np.isnat(peer_last)
    last[has_peer] = np.maximum(last[has_peer], peer_last[has_peer])
    result = targets[KEYS + ["race_date"]].reset_index(drop=True).copy()
    result[EXTRA[0]] = np.where(known, age_days / DAYS_PER_MONTH, np.nan).astype(np.float64)
    result[EXTRA[1]] = advantage.astype(np.float64)
    for c, values in {"birth_date": resolved, "birth_first_observed_date": first_seen,
                      "birth_conflict_observed_date": known_conflict, "birth_reason": reason,
                      "birth_peer_count": peers, "birth_peer_mean_epoch_day": mean,
                      "birth_peer_last_source_date": peer_last, LAST: last}.items():
        result[c] = values
    for c in ["birth_first_observed_date", "birth_conflict_observed_date", "birth_peer_last_source_date", LAST]:
        values = result[c]
        if not values.loc[values.notna()].lt(day.loc[values.notna()]).all():
            raise ValueError("Same-day or future birth source entered feature graph")
    if np.isinf(result[EXTRA].to_numpy()).any():
        raise ValueError("Nonfinite birth feature")
    result.attrs["feature_audit"] = {"rows": n, "known_rows": int(known.sum()),
        "relative_known_rows": int(valid_peer.sum()), "reasons": pd.Series(reason).value_counts().to_dict(),
        "maximum_source_strictly_before_target": True, "target_results_or_prices_used": False}
    return result[GRAPH]
