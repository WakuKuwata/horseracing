"""First opposite-surface starts and same-sire clock changes using prior years."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.jrdb_maternal_clock_features import KEYS

SCORE = "sire_first_surface_clock_delta"
COUNT = "sire_first_surface_clock_count"
FEATURES = [SCORE, COUNT]
SWITCH = "first_opposite_surface"
PREVIOUS = ["previous_race_id", "horse_id", "previous_race_date"]
SHRINK = 20


def first_switches(history):
    assert not history.duplicated(["horse_id", "race_date"]).any()
    ordered = history.sort_values(["horse_id", "race_date"], kind="stable")
    assert ordered.track_type.isin(("芝", "ダ")).all()
    horse = ordered.groupby("horse_id", sort=False)
    assert horse.cumcount().eq(ordered.career_starts).all()
    prev = horse[["race_id", "race_date", "track_type", "distance"]].shift()
    new_surface = ordered.groupby(["horse_id", "track_type"], sort=False).cumcount().eq(0)
    switched = (new_surface & prev.track_type.notna() & prev.track_type.ne(ordered.track_type)
                & ordered.horse_id.str[:4].ge("2005"))
    relevant = ordered.loc[switched, KEYS + ["track_type", "distance", "career_starts"]].copy()
    relevant[["previous_race_id", "previous_race_date", "previous_distance"]] = prev.loc[switched, ["race_id", "race_date", "distance"]].to_numpy()
    assert relevant.horse_id.is_unique and relevant.previous_race_date.lt(relevant.race_date).all()
    return relevant


def clock_pairs(switches, clocks):
    assert clocks.reference_last_day.str[:4].lt(clocks.race_date.str[:4]).all()
    assert np.isfinite(clocks.clock_target).all()
    values = clocks[KEYS + ["clock_target"]]
    prior = values.rename(columns={
        "race_id": "previous_race_id", "race_date": "previous_race_date", "clock_target": "prior_clock",
    })
    paired = switches.merge(values, on=KEYS, how="inner", validate="one_to_one")
    paired = paired.merge(prior, on=PREVIOUS, how="inner", validate="one_to_one")
    days = (pd.to_datetime(paired.race_date) - pd.to_datetime(paired.previous_race_date)).dt.days
    assert days.gt(0).all() and paired.distance.gt(0).all() and paired.previous_distance.gt(0).all()
    return paired.assign(
        difference=paired.clock_target - paired.prior_clock, gap_days=days,
        distance_ratio=np.log(paired.distance.astype(float) / paired.previous_distance.astype(float)),
    )


def adjusted_values(pairs):
    """Remove typical same-direction changes with a pre-defined ridge fit."""
    values = []
    for _, group in pairs.groupby("track_type", sort=False):
        x = np.column_stack((group.prior_clock, np.log1p(group.career_starts), np.log1p(group.gap_days), group.distance_ratio))
        x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
        target = group.difference.to_numpy(float)
        intercept = target.mean()
        beta = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (target - intercept))
        values.append(group.assign(residual=target - intercept - x @ beta))
    return pd.concat(values, ignore_index=True) if values else pairs.assign(residual=np.nan)


def feature_year(targets, pairs, year):
    past = pairs.loc[pairs.race_date.lt(f"{year}-01-01")]
    eligible = targets.loc[targets[SWITCH]]
    assert not set(past.horse_id).intersection(eligible.horse_id)
    past = adjusted_values(past)
    sire = past.groupby(["sire", "track_type"]).residual.agg(["sum", "size"])
    joined = eligible[["sire", "track_type"]].join(sire, on=["sire", "track_type"], validate="many_to_one")
    output = targets[KEYS + [SWITCH]].copy()
    output[SCORE] = joined["sum"] / (joined["size"] + SHRINK)
    output[COUNT] = joined["size"].astype(float)
    coverage = {
        "rows": len(output), "switches": int(output[SWITCH].sum()),
        "with_sire_clock": int(output[SCORE].notna().sum()),
        "prior_complete_pairs": len(past),
        "prior_latest_race_date": past.race_date.max() if len(past) else None,
    }
    return output, coverage
