"""Check the fixed dirt incident increment in separate rolling older vintages."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_trip_incident_increment as increment
from . import stable_v12_flat_pooling_vintage_2020 as vintage

p, c, parent = increment.p, increment.c, increment.parent
publisher, audit = parent.publisher, parent.source.audit
RULE_ID = "4f96dfbc51b512906ce908910d1fb8c30ab79daa9ac4bcc366a7f67dcd0f3b96"
SCHEDULE = (("2020", "2021"), ("2021", "2022"))


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(file)): c.file_sha(Path(file))
        for file in (__file__, increment.__file__, parent.__file__, vintage.__file__)
    }
    previous = p.ROOT / "stable-trip-incident-increment-20261202-v1"
    prior = audit._sealed(previous / "report.json", "report_sha", pins)
    selection = audit._sealed(previous / "dirt-selection.json", "selection_sha", pins)
    c.require(
        selection["selection_sha"] == prior["results"]["dirt"]["selection_sha"]
        and prior["same_day_odds_used"] is False,
        "TRIP_OLDER_SOURCE",
    )
    rule = selection["fixed"][RULE_ID]
    c.require(c.digest(rule) == RULE_ID, "TRIP_OLDER_RULE")
    registration = c.seal(
        {
            "run": "Frozen recipe, rolling refits of coefficients and v12-style reference.",
            "first_screen_report_sha": prior["report_sha"],
            "flat_release_sha": prior["flat_release_sha"],
            "same_day_odds_used": False,
            "candidate": RULE_ID,
            "rule": rule,
            "train_test": SCHEDULE,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    v = vintage.dirt.parents
    older, known, feature_sha = v.vintage._older_panels()
    for surface, (path, _) in v.vintage.older.SOURCES.items():
        evidence = audit._sealed(path / "report.json", "report_sha", pins)
        c.require(evidence["report_sha"] == known[surface], "TRIP_OLDER_ARCHIVE_BASE")
        for year in v.vintage.EARLY:
            file = p.roi._pinned(path, evidence, f"{year}/predictions.parquet")
            pins[str(file)] = c.file_sha(file)
    rebuilt = audit._sealed(v.vintage22.VINTAGE / "report.json", "report_sha", pins)
    file = "dirt/forecasts.parquet"
    frames = {year: older["dirt", year] for year in v.vintage.EARLY} | {
        "2022": p.Panel(
            audit._table(v.vintage22.VINTAGE / file, rebuilt["outputs"][file], pins)
        ),
    }
    features_path = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(features_path) == feature_sha, "TRIP_OLDER_FORECAST_CARD")
    pins[str(features_path)] = feature_sha
    archive = pd.read_parquet(
        features_path,
        columns=[
            *p.KEYS,
            "track_code",
            "distance",
            *vintage.pooling.base.v11.research.pace.RAW_FEATURES,
        ],
        filters=[("race_date", ">=", "2020-01-01"), ("race_date", "<", "2023-01-01")],
    )
    inv, proof = publisher.long_dataset._inventory(
        publisher.ROOT, date(2018, 9, 1), date(2022, 12, 31)
    )
    pins[str(publisher.ROOT / proof["path"])] = proof["sha256"]
    rows = []
    raw_refs = {}
    for day, group in sorted(inv.items()):
        (ref,) = group["SED"]
        member = publisher.long_dataset._member(publisher.ROOT, ref, day)
        if publisher.morning.has_formal_details(member):
            rows.extend(parent._parse_sed(member))
            raw_refs[day.isoformat()] = ref["sha256"]
    led = parent._ledger(parent._table(rows))

    outcome = {}
    for train_year, test_year in SCHEDULE:
        train, test = vintage._dirt_anchors(
            frames[train_year], frames[test_year], archive, pins
        )
        c.require(
            train.days.max() < test.days.min(),
            "TRIP_OLDER_FORWARD_CHRONOLOGY",
        )
        x, _ = increment._matrix(train, parent._project(train.rows, led, 2), None)
        fits = increment._fit(train, x, (rule["family"],))
        z, gates = increment._matrix(test, parent._project(test.rows, led, 2), None)
        _, values, eligible = next(
            increment._predict(test, z, gates, {RULE_ID: rule}, fits)
        )
        outcome[test_year] = {
            "fit_first": str(train.days.min()),
            "fit_last": str(train.days.max()),
            "test_first": str(test.days.min()),
            "test_last": str(test.days.max()),
            "estimate": increment.scores._score(
                test, values, np.ones(len(test.sizes), dtype=bool), detail=True
            ),
            "eligible": increment.scores._score(test, values, eligible, detail=True),
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "flat_release_sha": prior["flat_release_sha"],
                "first_screen_report_sha": prior["report_sha"],
                "candidate": RULE_ID,
                "same_day_odds_used": False,
                "results": outcome,
                "archived_formal_sed": raw_refs,
                "source_sha": pins,
                "limitation": "Earlier v12-style recipe reconstruction, including audit-bound legacy forecasts. No actual old morning delivery timestamps.",
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
