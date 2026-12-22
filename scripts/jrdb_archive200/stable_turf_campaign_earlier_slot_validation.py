"""Create earlier SED10/TYB coverage cohorts for the frozen turf forecasts."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_campaign_expanded_validation as expanded
from . import stable_v7_roi_prices as archive

campaign, flat, c = expanded.campaign, expanded.flat, expanded.c
KEYS, HEADS, LABELS = expanded.KEYS, expanded.HEADS, expanded.LABELS
OUT = campaign.OUT.with_name("stable-turf-campaign-earlier-slot-validation-20261203-v1")


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(OUT)
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, expanded.__file__, archive.__file__)
    }
    read = flat.production._doc
    parent = read(campaign.OUT / "report.json", "report_sha", pins)
    additions = read(expanded.OUT / "report.json", "report_sha", pins)
    config = read(expanded.OUT / "registration.json", "registration_sha", pins)
    c.require(
        additions["registration_sha"] == config["registration_sha"]
        and config["locked_chain_report_sha"] == parent["report_sha"],
        "TURF_OLDER_SLOTS_BINDING",
    )
    extra = flat.production._table(
        expanded.OUT / "extra-archive.parquet",
        additions["files"]["extra-archive.parquet"],
        pins,
    )
    anchored = flat.production._table(
        campaign.OUT / "2019-locked.parquet",
        parent["files"]["2019-locked.parquet"],
        pins,
    )
    early, _ = campaign._warm_sign(campaign.history.OUT, pins)
    archived = flat.production._table(
        campaign.history.OUT / "predictions.parquet", early["prediction_sha"], pins
    )
    out = [f"candidate_{h}" for h in HEADS]
    older = flat._join(anchored[[*KEYS, *HEADS, *out]], archived, list(LABELS))
    targets = pd.concat(
        (older[[*KEYS, *LABELS, *HEADS, *out]], extra[[*KEYS, *LABELS, *HEADS, *out]]),
        ignore_index=True,
    )
    panel = flat.p.Panel(targets)
    c.require(panel.rows.race_id.nunique() == 4706, "TURF_OLDER_SLOTS_ARCHIVE_COHORT")
    source_columns = [*KEYS, "win", "top3", "place_training_eligible"]
    registration = c.seal(
        {
            "sources": pins,
            "locked_campaign": parent["report_sha"],
            "extended_report": additions["report_sha"],
            "first_day": "2019-01-01",
            "last_outcome_year": 2021,
            "archived_coverage_only": True,
            "prices_used_by_prediction": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    items, receipts, provenance = archive._proxy(
        panel.rows[source_columns], start=date(2019, 1, 1)
    )
    records = pd.DataFrame(items, columns=archive.COLUMNS)
    markets = records[[*KEYS, "slot", "market"]].drop_duplicates()
    del records
    candidate = panel.rows[out].to_numpy(float)
    panel.check(candidate)
    results, union, timing = expanded._slot_scores(panel, candidate, markets)
    for slot, field in results.items():
        if field["races"]:
            days = timing.loc[timing.slot.eq(slot), "race_date"].str[:4].value_counts()
            field["year_races"] = {str(y): int(n) for y, n in days.items()}
    coverage = np.unique(timing["slot"])
    c.require(len(coverage) > 0, "TURF_OLDER_SLOTS_NO_COVERAGE")
    files = {
        "older-slot-rosters.parquet": c.file_sha(
            store.write_parquet("older-slot-rosters.parquet", timing)
        ),
        "raw-coverage-evidence.json": c.file_sha(
            store.write_json("raw-coverage-evidence.json", receipts)
        ),
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "predicted_races": 4706,
                "archive_slots": results,
                "deduplicated_union": union,
                "source_provenance": provenance,
                "files": files,
                "live_morning_claim": False,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
