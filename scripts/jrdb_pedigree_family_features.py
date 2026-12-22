"""Dated JRDB sire keys, maternal distance patterns and sire clock distributions."""

from __future__ import annotations

from collections import Counter
import datetime as dt

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.errors import JrdbDecodeError
from scripts import jrdb_dam_phenotype_features as P

KEYS = P.KEYS
MIN_COUNT = 5


def sire_keys(history):
    """Resolve a horse only from the UKC file for the day it enters the experiment."""
    missing_days, rejected = [], Counter()
    files, output = {}, []
    for stamp, group in history.groupby("race_date", sort=True):
        day = dt.date.fromisoformat(stamp)
        available = day.strftime("%Y%m%d")
        horses = set(group.horse_id)
        records = P.filed_rows("UKC", stamp, P.raw197.RECORD["UKC"], files)
        if not records:
            missing_days.append(stamp)
        found, ambiguous = {}, set()
        for _, _, raw in records:
            changed = P.raw197.text(raw, 269, 8)
            if not (len(changed) == 8 and changed.isascii() and changed.isdigit() and "19000101" <= changed <= available):
                rejected["invalid_or_late_update_date"] += 1
                continue
            birth = P.raw197.text(raw, 158, 8)
            try:
                horse, birth_date = P.horse_identity(P.raw197.text(raw, 1, 8), birth, day.year)
            except (ValueError, JrdbDecodeError):
                rejected["invalid_identity"] += 1
                continue
            if horse not in horses or birth_date > stamp:
                continue
            key = P.name_key(P.raw197.text(raw, 50, 36), P.raw197.text(raw, 166, 4))
            identity = key, birth_date
            if horse in found and found[horse] != identity:
                ambiguous.add(horse)
            found[horse] = identity
        rejected["conflicts"] += len(ambiguous)
        output.extend((stamp, horse, *item) for horse, item in found.items() if horse not in ambiguous)
    result = pd.DataFrame(output, columns=["race_date", "horse_id", "sire", "birth_date"])
    assert not result.duplicated(["race_date", "horse_id"]).any()
    return result, {"ukc_file_sha": files, "missing_dates": missing_days, "excluded": dict(rejected)}


def materialize(targets, scoped, feature_names):
    rows = targets[KEYS].merge(scoped[KEYS + feature_names], on=KEYS, how="left", validate="one_to_one", sort=False)
    assert rows[KEYS].equals(targets[KEYS].reset_index(drop=True))
    rows["eligible"] = rows[feature_names[-1]].notna()
    return rows[KEYS + ["eligible", *feature_names]]


def maternal_distance(targets, history, clocks, dam):
    """Within-surface maternal ability difference by distance before birth of the foal."""
    names = ["ctrl_dam_mean", "ctrl_dam_count_same", "ctrl_dam_count_other", "blood_dam_distance"]
    selected = targets.loc[targets.career_starts.le(2), KEYS + ["track_type", "dist_band"]].merge(
        dam[KEYS + ["dam_id", "foal_birth", "dam_mean_clock"]], on=KEYS, validate="one_to_one", sort=False,
    )
    selected = selected.loc[selected.dam_id.notna() & selected.dam_mean_clock.notna()]
    prior = clocks.loc[clocks.horse_id.isin(selected.dam_id)].merge(
        history[KEYS + ["track_type", "dist_band"]], on=KEYS, validate="one_to_one",
    ).rename(columns={"horse_id": "dam_id", "track_type": "mother_surface",
                      "dist_band": "mother_band", "race_date": "clock_date"})
    use = selected.merge(prior[["dam_id", "mother_surface", "mother_band", "clock_date", "clock_target"]],
                         on="dam_id", validate="many_to_many")
    use = use.loc[use.clock_date.lt(use.foal_birth) & use.track_type.eq(use.mother_surface)
                  & use.dist_band.notna() & use.mother_band.notna()].copy()
    use["same_band"] = use.dist_band.eq(use.mother_band)
    stats = use.groupby(KEYS + ["same_band"]).clock_target.agg(["mean", "size"]).unstack("same_band")
    stats.columns = [f"{metric}_{'same' if same else 'other'}" for metric, same in stats.columns]
    stats = stats.loc[stats.size_same.ge(2) & stats.size_other.ge(2)].reset_index()
    stats = stats.merge(selected[KEYS + ["dam_mean_clock"]], on=KEYS, validate="one_to_one")
    support = 2 / (1 / stats.size_same + 1 / stats.size_other)
    stats[names[0]] = stats.dam_mean_clock
    stats[names[1]] = np.log1p(stats.size_same)
    stats[names[2]] = np.log1p(stats.size_other)
    stats[names[3]] = (stats.mean_same - stats.mean_other) * support / (support + 4)
    return materialize(targets, stats, names)


def sire_distribution(targets, history, keys, clocks):
    """Compare mean-level proxies against upper-tail/dispersion over distinct offspring."""
    names = ["ctrl_sire_median", "ctrl_offspring_count", "blood_upper_share", "blood_clock_std"]
    starters = history.loc[history.career_starts.between(0, 2), KEYS + ["career_starts"]]
    records = starters.merge(clocks[KEYS + ["clock_target"]], on=KEYS, validate="one_to_one")
    # Demand three completed clock rows so an eligible target (up to its third start)
    # cannot contribute its own score. Each qualifying offspring contributes once.
    records = records.sort_values(["horse_id", "career_starts"])
    groups = records.groupby("horse_id", sort=False)
    complete = groups.clock_target.transform("size").eq(3)
    completed = records.loc[complete & records.career_starts.eq(2), KEYS].copy()
    completed["score"] = groups.clock_target.transform("mean").loc[completed.index]
    assert completed.horse_id.is_unique
    completed = completed.merge(keys[["race_date", "horse_id", "sire"]],
                                on=["race_date", "horse_id"], how="left", validate="one_to_one")
    selected = targets.loc[targets.career_starts.le(2), KEYS + ["year"]].merge(
        keys[["race_date", "horse_id", "sire"]], on=["race_date", "horse_id"], how="left", validate="one_to_one",
    )
    joined = []
    for year, cohort in selected.groupby("year", sort=True):
        past = completed.loc[completed.race_date.lt(f"{year}-01-01") & completed.sire.notna()].copy()
        assert not set(past.horse_id).intersection(cohort.horse_id)
        threshold = past.score.quantile(0.8)
        past["upper"] = past.score.ge(threshold)
        mean_upper = past.upper.mean()
        aggregate = past.groupby("sire", as_index=False).agg(
            ctrl_sire_median=("score", "median"), offspring=("score", "size"),
            upper=("upper", "sum"), blood_clock_std=("score", "std"),
        )
        aggregate = aggregate.loc[aggregate.offspring.ge(MIN_COUNT)].copy()
        aggregate[names[1]] = np.log1p(aggregate.offspring)
        aggregate[names[2]] = (aggregate.upper + 5 * mean_upper) / (aggregate.offspring + 5) - mean_upper
        aggregate[names[3]] *= aggregate.offspring / (aggregate.offspring + 5)
        joined.append(cohort.merge(aggregate, on="sire", how="inner", validate="many_to_one")[KEYS + names])
    return materialize(targets, pd.concat(joined, ignore_index=True), names)
