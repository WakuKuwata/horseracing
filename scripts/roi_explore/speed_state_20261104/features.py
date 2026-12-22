"""Fixed local-level speed state, fed only original 061 prior-day observations."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["race_id", "horse_id"]
STATIC = ["asof_spdfig_avg", "asof_spdfig_best", "asof_spdfig_recent3",
          "asof_spdfig_last", "asof_spdfig_count", "asof_spdfig_sample_sd", "asof_spdfig_age_days"]
STATE = ["asof_spdstate_mean", "asof_spdstate_sd", "asof_spdstate_change"]
EXTRA = STATIC + STATE
KNOWN_RESULTS = {"finished", "stopped", "disqualified"}
Q_YEAR, R, PRIOR_MEAN, PRIOR_VARIANCE = .25, 1., 0., 1.
CONFIG = {"static": STATIC, "state": STATE, "q_per_365_days": Q_YEAR, "r": R,
          "prior_mean": PRIOR_MEAN, "prior_variance": PRIOR_VARIANCE,
          "parameter_choice": "design constants, no estimated parameters or outcome-based tuning",
          "observations": "exact original061 clipped speed z; class-mixed cell; no new time QC",
          "time_rule": "all observations strictly before target calendar day; days/365",
          "state_model": "scalar random-walk latent speed; shared across track/distance like original061",
          "uncertainty": "assumed-model posterior state SD projected to target day, not predictive finish SD",
          "change": "last update posterior mean minus pre-update mean; no decay since last observation",
          "missing": "count0, all other features NaN; one observation sample SD NaN",
          "same_horse_day": "fail before observation exclusion", "fit_parameters": 0}


def calendar(values):
    days = pd.to_datetime(values, errors="raise")
    if days.isna().any() or days.dt.tz is not None or not days.eq(days.dt.normalize()).all():
        raise ValueError("Known timezone-free calendar dates required")
    return days


def filter_path(values, days):
    """Posterior path for valid observations; missing runs must not become updates."""
    values = np.asarray(values, dtype=float)
    days = np.asarray(days, dtype="datetime64[ns]")
    if (values.ndim != 1 or days.shape != values.shape or not np.isfinite(values).all()
            or np.isnat(days).any() or np.any(np.diff(days) <= np.timedelta64(0, "ns"))):
        raise ValueError("Finite, strictly ordered valid observation path required")
    path = np.empty((len(values), 3))
    mean, variance = PRIOR_MEAN, PRIOR_VARIANCE
    for i, value in enumerate(values):
        elapsed = 0. if i == 0 else float((days[i]-days[i-1]) / np.timedelta64(1, "D"))
        variance += Q_YEAR*elapsed/365.
        gain = variance/(variance+R)
        change = gain*(value-mean)
        mean += change
        variance *= 1.-gain
        path[i] = mean, variance, change
    return path


def history_features(observations, targets):
    """Same observations for static control/state; strict prior day lookup."""
    if targets[KEYS].isna().any().any() or targets.duplicated(KEYS).any():
        raise ValueError("Ambiguous target identity")
    target_days = calendar(targets.race_date).to_numpy(dtype="datetime64[ns]")
    if targets.assign(_day=target_days).duplicated(["horse_id", "_day"]).any():
        raise ValueError("Ambiguous target horse/day")
    o = observations.copy()
    o["race_date"] = calendar(o.race_date)
    if (o[KEYS].isna().any().any() or o.duplicated(KEYS).any()
            or o.duplicated(["horse_id", "race_date"]).any()
            or not np.isfinite(o.spdfig_z).all() or o.spdfig_z.abs().gt(5).any()):
        raise ValueError("Ambiguous/nonfinite/out-of-contract speed observations")
    out = targets[KEYS].reset_index(drop=True).copy()
    values = np.full((len(out), len(EXTRA)), np.nan)
    values[:, 4] = 0.
    through = np.full(len(out), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    by_horse = {h: g.sort_values("race_date", kind="stable") for h, g in o.groupby("horse_id", sort=False)}
    for hid, positions in targets.groupby("horse_id", sort=False).indices.items():
        g = by_horse.get(hid)
        if g is None:
            continue
        days = g.race_date.to_numpy(dtype="datetime64[ns]")
        z = g.spdfig_z.reset_index(drop=True)
        n = np.searchsorted(days, target_days[positions], side="left")
        local = np.asarray(positions)[n > 0]
        k = n[n > 0]-1
        if not len(local):
            continue
        path = filter_path(z.to_numpy(float), days)
        summaries = np.column_stack([z.expanding().mean(), z.cummax(), z.rolling(3, min_periods=1).mean(),
                                     z, np.arange(1, len(z)+1), z.expanding().std(ddof=1)])
        age = (target_days[local]-days[k])/np.timedelta64(1, "D")
        values[local, :6] = summaries[k]
        values[local, 6] = age
        values[local, 7] = path[k, 0]
        values[local, 8] = np.sqrt(path[k, 1]+Q_YEAR*age/365.)
        values[local, 9] = path[k, 2]
        through[local] = days[k]
    if np.isinf(values).any() or not np.all(np.isnat(through) | (through < target_days)):
        raise ValueError("Invalid or future speed state")
    for j, name in enumerate(EXTRA):
        out[name] = values[:, j]
    out["speed_last_observation_date"] = through
    return out
