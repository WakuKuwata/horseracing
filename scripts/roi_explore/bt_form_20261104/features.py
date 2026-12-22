"""Prior-day Bradley--Terry reference-rank observations; no current-race input."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
EXTRA = ["pm_bt_finish_last", "pm_bt_finish_mean5", "pm_bt_finish_shrunk_all", "pm_bt_finish_obs_count"]
KNOWN_RESULTS = {"finished", "stopped", "disqualified"}
ZERO_ATOL = 1e-12
CONFIG = {"columns": EXTRA, "shrink_to": 0., "shrink_strength": 5., "recent_valid_observations": 5,
          "zero_atol": ZERO_ATOL, "time_rule": "all observations strictly before target calendar day",
          "observation": "(1+sum_j qj/(qi+qj)-finish_order)/(N_started-1), finished only",
          "field": "full starters, finite positive saved odds; cap999.9 included; unique finished positions; one winner",
          "nonfinishers": "remain in market/field denominator; no own rank observation",
          "missing": "n0 last/mean5/shrunk NaN, count zero", "same_horse_day": "fail before invalid-field exclusion"}


def zero_small(values):
    a = np.asarray(values, dtype=float).copy()
    a[np.abs(a) <= ZERO_ATOL] = 0.
    return a


def validate_dates(frame):
    dates = pd.to_datetime(frame.race_date, errors="raise")
    if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Expected known timezone-free calendar dates")
    return dates


def expected_rank(odds):
    odds = np.asarray(odds, dtype=float)
    if odds.ndim != 1 or not len(odds) or not np.isfinite(odds).all() or (odds <= 0).any():
        raise ValueError("Full finite-positive market required")
    q = 1/odds
    pair = q[None, :] / (q[:, None] + q[None, :])
    np.fill_diagonal(pair, 0.)
    return 1+pair.sum(axis=1)


def build_observations(history):
    """Whole-field QA precedes observing finished horses. Return immutable exclusions."""
    required = KEYS + ["horse_number", "race_date", "odds", "field_size", "result_status", "finish_order"]
    if not set(required).issubset(history):
        raise ValueError("Missing raw field metadata")
    h = history[required].copy().reset_index(drop=True)
    if h[KEYS + ["race_date"]].isna().any().any() or h.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate history identity")
    h["race_date"] = validate_dates(h)
    if h.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Ambiguous same horse on one day before price filtering")
    values = np.full(len(h), np.nan)
    ledger = []
    for rid, positions in h.groupby("race_id", sort=False).indices.items():
        g = h.iloc[positions]
        n = len(g)
        reason = "eligible"
        finished = g.result_status.eq("finished").fillna(False).to_numpy(dtype=bool)
        order = pd.to_numeric(g.finish_order, errors="coerce").to_numpy(float)
        odds = pd.to_numeric(g.odds, errors="coerce").to_numpy(float)
        numbers = pd.to_numeric(g.horse_number, errors="coerce").to_numpy(float)
        if n < 2:
            reason = "singleton_field"
        elif (g.horse_number.isna().any() or g.horse_number.duplicated().any()
              or not np.isfinite(numbers).all() or (numbers <= 0).any() or (numbers % 1 != 0).any()):
            reason = "ambiguous_horse_number"
        elif g.race_date.nunique() != 1 or not g.field_size.eq(n).all():
            reason = "field_date_or_size_mismatch"
        elif not np.isfinite(odds).all() or (odds <= 0).any():
            reason = "invalid_whole_field_price"
        elif not g.result_status.isin(KNOWN_RESULTS).all():
            reason = "incomplete_or_unknown_results"
        elif (not np.isfinite(order[finished]).all() or ((order[finished] < 1) | (order[finished] > n)).any()
              or (order[finished] % 1 != 0).any()):
            reason = "invalid_finished_rank"
        elif len(np.unique(order[finished])) != finished.sum():
            reason = "dead_heat_or_duplicate_finished_rank"
        elif np.count_nonzero(finished & (order == 1)) != 1:
            reason = "not_one_finished_winner"
        if reason == "eligible":
            observed = zero_small((expected_rank(odds)-order)/(n-1))
            if not np.isfinite(observed[finished]).all() or (np.abs(observed[finished]) > 1+1e-10).any():
                raise ValueError("Rank observation outside [-1,1]")
            values[np.asarray(positions)[finished]] = observed[finished]
        ledger.append({"race_id": rid, "race_date": str(g.race_date.iloc[0].date()), "n_started": n,
                       "reason": reason, "n_observations": int(finished.sum()) if reason == "eligible" else 0,
                       "n_literal_cap999_9": int(np.count_nonzero(odds == 999.9))})
    valid = np.isfinite(values)
    obs = h.loc[valid, KEYS + ["race_date"]].copy()
    obs["bt_rank_surprise"] = values[valid]
    return obs.sort_values(["horse_id", "race_date", "race_id"], kind="stable").reset_index(drop=True), pd.DataFrame(ledger)


def history_features(observations, targets):
    """Prefix lookup at strictly earlier dates; target prices/results are never read."""
    if targets[KEYS].isna().any().any() or targets.duplicated(KEYS).any():
        raise ValueError("Ambiguous target identity")
    dates = validate_dates(targets)
    if targets.assign(_date=dates).duplicated(["horse_id", "_date"]).any():
        raise ValueError("Ambiguous target horse/day")
    o = observations.copy()
    o["race_date"] = validate_dates(o)
    if o.duplicated(["horse_id", "race_date"]).any() or not np.isfinite(o.bt_rank_surprise).all():
        raise ValueError("Ambiguous/nonfinite observations")
    out = targets[KEYS].reset_index(drop=True).copy()
    result = np.full((len(out), 4), np.nan)
    result[:, 3] = 0.
    through = np.full(len(out), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    source = {hid: g.sort_values("race_date", kind="stable") for hid, g in o.groupby("horse_id", sort=False)}
    target_days = dates.to_numpy(dtype="datetime64[ns]")
    for hid, positions in targets.groupby("horse_id", sort=False).indices.items():
        group = source.get(hid)
        if group is None:
            continue
        days = group.race_date.to_numpy(dtype="datetime64[ns]")
        score = group.bt_rank_surprise.to_numpy(float)
        cumulative = np.r_[0., np.cumsum(score)]
        count = np.searchsorted(days, target_days[positions], side="left")
        positive = count > 0
        local = np.asarray(positions)[positive]
        k = count[positive]
        result[local, 0] = score[k-1]
        result[local, 1] = (cumulative[k]-cumulative[np.maximum(0, k-5)])/np.minimum(k, 5)
        result[local, 2] = cumulative[k]/(k+5.)
        result[positions, 3] = count
        through[local] = days[k-1]
    result[:, :3] = zero_small(result[:, :3])
    if (np.isinf(result).any() or np.any(result[:, 3] < 0)
            or not np.all(np.isnat(through) | (through < target_days))):
        raise ValueError("Invalid or future prefix features")
    for j, name in enumerate(EXTRA):
        out[name] = result[:, j]
    out["bt_last_observation_date"] = through
    return out
