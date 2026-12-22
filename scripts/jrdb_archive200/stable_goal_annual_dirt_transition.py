"""Inspect signed dirt forecast residuals around JRDB race-condition changes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_annual_diagnostic as source

c, KEYS = source.c, source.KEYS
OUT = source.OUT.with_name("stable-goal-annual-dirt-transition-20261205-v1")


def _opponent_share(indicator, fields):
    number = indicator.astype(float)
    count = number.groupby(fields).transform("size") - 1
    return (number.groupby(fields).transform("sum") - number) / count


def conditions(rows):
    starts = rows.form_surface_starts
    experienced = starts.ge(3)
    switched = rows.form_last_same_surface.eq(0)
    limited = starts.between(0, 2)
    surface = np.select(
        [starts.eq(0), switched & starts.gt(0), experienced, limited],
        ["no_dirt_starts", "return_from_other_surface", "regular_dirt", "limited_dirt"],
        default="unknown",
    )
    experience_share = _opponent_share(experienced, rows.race_id)
    blind = rows.past_relative_clock_rank_300d.isna()
    distance = (
        pd.cut(rows.form_last_distance_gap, [-np.inf, -200, 200, np.inf])
        .astype("string")
        .fillna("unknown")
    )
    rest = (
        pd.cut(rows.previous_days_ago, [-np.inf, 70, 140, np.inf])
        .astype("string")
        .fillna("unknown")
    )
    focal = pd.Series(surface, index=rows.index, dtype="string")
    rival_exposure = pd.cut(experience_share, [-1, 1 / 3, 2 / 3, 1]).astype("string")
    return {
        "dirt_exposure": focal,
        "dirt_exposure_by_rivals": focal + " / " + rival_exposure,
        "dirt_exposure_by_clock": focal
        + " / "
        + blind.map({True: "missing", False: "available"}),
        "dirt_exposure_by_rest": focal + " / " + rest,
        "dirt_exposure_by_latest_trip_change": focal + " / " + distance,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(name).resolve()): c.file_sha(name)
        for name in (__file__, source.__file__)
    }
    files = source._signed(pins)
    registration = c.seal(
        {
            "diagnostic_period": list(source.PERIOD),
            "descriptive_only": True,
            "source_pins": pins,
            "saved_morning_used": False,
            "hypothesis": "The dirt foundation may misallocate probability around return to dirt and among unproven horses when opposing runners have more established dirt form.",
            "registered_groups": [
                "previous dirt exposure",
                "previous exposure conditional on share of opponents with three dirt starts",
                "previous exposure and unavailable previous clock rating",
                "previous exposure and layoff bands (70 and 140 days)",
                "previous exposure and prior distance difference (±200m)",
            ],
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    rows = source._join(files)
    c.require(rows.race_id.nunique() == 3324, "DIRT_TRANSITION_DIAGNOSTIC_CENSUS")
    output = {}
    for year, group in rows.groupby(rows.race_date.str[:4], sort=True):
        group = group.reset_index(drop=True)
        observed = source._runner_losses(group)
        output[year] = {
            "races": group.race_id.nunique(),
            "profiles": {
                name: source._summary(values, group, observed)
                for name, values in conditions(group).items()
            },
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "by_year": output,
                "saved_morning_used": False,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
