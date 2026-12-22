"""Pure prior horse/rider familiarity and returning-switch descriptors."""
# ruff: noqa: E402 -- constrain native libraries before numerical imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["jh_prior_starts_log1p", "jh_prior_ride_share", "jh_days_since_pair_ride", "jh_returning_switch"]
LAST = "jh_last_prior_run_date"
HISTORY_COLUMNS = [*KEYS, "race_date", "jockey_id"]
CONTEXT_COLUMNS = [*KEYS, "race_date", "jockey_id", "rider_source"]
CONFIG = {"features": EXTRA, "last_observation_column": LAST,
    "history": "all saved STARTED appearances across all surfaces; exact horse/rider strings; Rday<T",
    "log_pair_count": "log1p(number of prior STARTED rides of current rider on this horse)",
    "pair_share": "pair count/all prior STARTED appearances, including missing historical rider IDs; no historyNaN",
    "pair_age": "target calendar day minus last prior exact pair ride; no prior pairNaN",
    "returning_switch": "latest prior rider known and differs from current known rider and prior exact pair count>0",
    "return_zero": "known continuation or first observed pair on a known-rider switch",
    "return_unknown": "no horse history or latest historical rider unknown",
    "current_rider_unknown": "None/NaN/empty string gives all4NaN; contextual LAST remains available",
    "id_rule": "exact nonempty strings; no strip, alias, prefix or leading-zero normalization; nonstring nonmissing rejected",
    "no_history_known_current": "log0,shareNaN,ageNaN,returnNaN,LASTNaT",
    "last_date": "latest prior STARTED appearance regardless of pair/current ID availability; diagnostic only, never X",
    "target_results_or_prices_used": False, "historical_results_or_clocks_used": False,
    "new_fit_parameters": 0, "window_or_shrinkage": None,
    "interpretation": "observed riding familiarity, not identified causal rider-horse ability or lifetime first ride"}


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


def known_riders(values):
    """Validate once while preserving raw ID strings and unknown representations."""
    array = np.asarray(values, dtype=object)
    known = np.zeros(len(array), dtype=bool)
    for i, value in enumerate(array):
        if isinstance(value, str):
            known[i] = bool(value)
        elif value is not None and value is not pd.NA and not pd.isna(value):
            raise ValueError("Rider IDs must be strings or missing; numeric ID coercion is forbidden")
    return known


def build_history(races, entries):
    identities(races, ["race_id"])
    identities(entries)
    if "race_date" not in races or not {"entry_status", "jockey_id"}.issubset(entries):
        raise ValueError("Race date, actual entry status and rider IDs required")
    if not entries.race_id.isin(races.race_id).all():
        raise ValueError("Entry without exact race metadata")
    race = races[["race_id", "race_date"]].copy()
    race["race_date"] = calendar(race.race_date).to_numpy()
    result = entries.loc[entries.entry_status.eq("started"), [*KEYS, "jockey_id"]].merge(
        race, on="race_id", how="left", sort=False, validate="many_to_one")
    if result.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Ambiguous actual started horse/calendar day")
    known = known_riders(result.jockey_id.to_numpy())
    result = result.sort_values(["horse_id", "race_date", "race_id"], kind="stable").reset_index(drop=True)[HISTORY_COLUMNS]
    result.attrs["history_audit"] = {"history_races": len(races), "all_entries": len(entries),
        "started_rows": len(result), "cancelled_or_other_entries": len(entries)-len(result),
        "known_rider_rows": int(known.sum()), "unknown_rider_rows": int((~known).sum()),
        "all_surfaces_retained": True, "results_clocks_or_prices_read": False}
    return result


def calculate(history, targets):
    """Return four model columns/LAST and a separate strict-as-of switch audit."""
    identities(history)
    identities(targets)
    if not set(HISTORY_COLUMNS).issubset(history) or not {"race_date", "jockey_id"}.issubset(targets):
        raise ValueError("Complete rider history and target rider context required")
    history = history.reset_index(drop=True)
    rdays = calendar(history.race_date).to_numpy(dtype="datetime64[D]")
    tdays = calendar(targets.race_date).to_numpy(dtype="datetime64[D]")
    if history.assign(_day=rdays).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous actual started horse/calendar day")
    riders, current = history.jockey_id.to_numpy(dtype=object), targets.jockey_id.to_numpy(dtype=object)
    rider_known, current_known = known_riders(riders), known_riders(current)
    values = np.full((len(targets), 4), np.nan, dtype=np.float64)
    values[current_known, 0] = 0.
    last = np.full(len(targets), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    switch = np.full(len(targets), np.nan, dtype=np.float64)
    nprior, npair = np.zeros(len(targets), dtype=np.int64), np.zeros(len(targets), dtype=np.int64)
    latest_unknown = np.zeros(len(targets), dtype=bool)
    target_groups = targets.groupby("horse_id", sort=False).indices
    for horse, hix in history.groupby("horse_id", sort=False).indices.items():
        ix = target_groups.get(horse)
        if ix is None:
            continue
        ix, hix = np.asarray(ix), np.asarray(hix)
        hix = hix[np.argsort(rdays[hix], kind="stable")]
        dates, jockeys, known = rdays[hix], riders[hix], rider_known[hix]
        pos = np.searchsorted(dates, tdays[ix], side="left")
        nprior[ix] = pos
        has = pos > 0
        latest = np.maximum(pos-1, 0)
        last[ix[has]] = dates[latest[has]].astype("datetime64[ns]")
        latest_unknown[ix[has]] = ~known[latest[has]]
        # IDs are materialized once above; this loop uses only this horse's small arrays.
        groups = {}
        for local in np.flatnonzero(current_known[ix]):
            groups.setdefault(current[ix[local]], []).append(local)
        for jockey, local_list in groups.items():
            local = np.asarray(local_list)
            out_ix, before = ix[local], pos[local]
            pair_mask = np.array([k and value == jockey for k, value in zip(known, jockeys)], dtype=bool)
            pair_days = dates[pair_mask]
            count = np.searchsorted(pair_days, tdays[out_ix], side="left")
            npair[out_ix] = count
            values[out_ix, 0] = np.log1p(count)
            with_history = before > 0
            values[out_ix[with_history], 1] = count[with_history]/before[with_history]
            with_pair = count > 0
            values[out_ix[with_pair], 2] = (tdays[out_ix[with_pair]]-pair_days[count[with_pair]-1]).astype("timedelta64[D]").astype(float)
            last_pos = np.maximum(before-1, 0)
            comparable = with_history & known[last_pos]
            if comparable.any():
                changed = np.array([value != jockey for value in jockeys[last_pos[comparable]]], dtype=bool)
                switch[out_ix[comparable]] = changed.astype(float)
                values[out_ix[comparable], 3] = (changed & (count[comparable] > 0)).astype(float)
    present = ~np.isnat(last)
    if not np.all(last[present] < tdays[present]):
        raise ValueError("Same-day/future rider history entered features")
    if not np.isnan(values[~current_known]).all():
        raise ValueError("Unknown current rider produced asserted experience")
    result = targets[KEYS].reset_index(drop=True).copy()
    for j, name in enumerate(EXTRA):
        result[name] = values[:, j]
    result[LAST] = last
    result.attrs["feature_audit"] = {"target_rows": len(targets), "started_history_rows": len(history),
        "known_current_rider_rows": int(current_known.sum()), "unknown_current_rider_rows": int((~current_known).sum()),
        "target_no_horse_history_rows": int((nprior == 0).sum()), "target_with_horse_history_rows": int((nprior > 0).sum()),
        "target_pair_experienced_rows": int((current_known & (npair > 0)).sum()),
        "returning_switch_rows": int(np.nansum(values[:, 3])), "strict_switch_rows": int(np.nansum(switch)),
        "known_continuation_rows": int(np.sum(switch == 0)),
        "first_observed_pair_switch_rows": int(np.sum((switch == 1) & (npair == 0))),
        "latest_historical_rider_unknown_rows": int(latest_unknown.sum()),
        "strict_switch_unknown_rows": int(np.isnan(switch).sum()),
        "prior_horse_start_uses": int(nprior.sum()), "prior_pair_start_uses": int(npair.sum()),
        "strict_past_all_actual_dates": True, "results_clocks_or_prices_used": False}
    audit = targets[KEYS+["race_date"]].reset_index(drop=True).copy()
    audit["strict_jockey_change"] = switch
    return result, audit


def history_features(history, targets):
    return calculate(history, targets)[0]
