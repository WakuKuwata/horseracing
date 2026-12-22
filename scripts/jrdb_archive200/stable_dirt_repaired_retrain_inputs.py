"""Build temporally valid flat training and dirt evaluation projections after history repair."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_three_year_inputs as universe
from . import stable_flat_foundation_serving_replay as native
from . import stable_production_training as training

flat, c = universe.flat, universe.c
publisher, replay = native.publisher, native.replay
KEYS, LABELS = flat.KEYS, flat.production.LABELS
OUT = universe.OUT.with_name("stable-dirt-repaired-retrain-20261204-v1") / "inputs"


def _canonical(saved, predictors, pins):
    release_path = publisher.serving.artifact_root(c.ROOT) / "release/manifest.json"
    release = flat.production._doc(release_path, "release_sha", pins)
    c.require(
        release["archive_end"] == publisher.HISTORY_END.isoformat(),
        "DIRT_REPAIRED_HISTORY_RANGE",
    )
    previous_path = release_path.with_name("previous-runs.json")
    previous = flat.production._doc(previous_path, "previous_sha", pins)
    c.require(
        previous["release_sha"] == release["release_sha"],
        "DIRT_REPAIRED_HISTORY_PREVIOUS",
    )
    for filename in ("form.parquet", "prices.parquet"):
        flat._checked_file(
            release_path.with_name(filename), release["files"][filename], pins
        )
    spec = previous["file"]
    flat._checked_file(previous_path.parent / spec["path"], spec["sha256"], pins)
    manifest = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    originals = replay._morning_raw(manifest, sorted(saved.race_date.unique()))
    projected, receipts = [], {}
    for stamp, expected in saved.groupby("race_date", sort=False):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        members = originals[stamp]
        card = publisher.morning.build_features(day, members, cutoff)
        selected = flat._order(
            card.loc[
                card.race_id.isin(expected.race_id)
                & card.track_code.eq(2)
                & card.entry_status.eq("started")
            ]
        )
        pd.testing.assert_frame_equal(
            selected[KEYS], expected[KEYS].reset_index(drop=True), check_dtype=False
        )
        rows, evidence, through, form = publisher._history_with_form(
            release, release_path, selected, day, cutoff, recover=True
        )
        c.require(
            through == previous["previous_sha"], "DIRT_REPAIRED_HISTORY_PREVIOUS_DRIFT"
        )
        latest = day - timedelta(days=publisher.ability.LAG)
        c.require(
            rows["previous_days_ago"].dropna().ge(publisher.ability.LAG).all()
            and all(date.fromisoformat(e["data_date"]) <= latest for e in evidence)
            and all(
                not e.get("available_at")
                or datetime.fromisoformat(e["available_at"]) <= cutoff
                for e in evidence
            ),
            "DIRT_REPAIRED_BITEMPORAL_CONTRACT",
        )
        sizes = publisher.odds.sizes_from_ids(rows.race_id.to_numpy())
        c.require(
            np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes)),
            "DIRT_REPAIRED_FULL_FIELD",
        )
        row = native._clock_rows(rows, sizes, form, day)
        projected.append(row[[*KEYS, *predictors]])
        receipts[stamp] = {
            "races": int(expected.race_id.nunique()),
            "cutoff": cutoff.isoformat(),
            "maximum_history_result_date": latest.isoformat(),
            "previous_sha": through,
            "original_card_members": {
                kind: publisher.morning.reference(m) for kind, m in members.items()
            },
            "history_sources": evidence,
            "prediction_roster": sorted(set(expected.race_id)),
        }
        print(
            stamp, receipts[stamp]["races"], "complete repaired dirt fields", flush=True
        )
    return flat._order(pd.concat(projected, ignore_index=True)), receipts


def _in_dtype(frame, schema, names):
    values = frame.copy()
    for name in names:
        values[name] = values[name].astype(schema[name])
    return values


@threadpool_limits.wrap(limits=1)
def build(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module).resolve()): c.file_sha(module)
        for module in (
            __file__,
            flat.__file__,
            native.__file__,
            publisher.__file__,
            publisher.history_sources.__file__,
            training.__file__,
            universe.__file__,
        )
    }
    archive_doc = flat.production._doc(universe.OUT / "report.json", "report_sha", pins)
    archive = flat.production._table(
        universe.OUT / "historical.parquet",
        archive_doc["historical_prediction_sha"],
        pins,
    )
    c.require(
        archive.race_id.nunique() == archive_doc["historical_races"] == 4943
        and archive_doc["actual_same_day_market_odds_used"] is False
        and archive.track_code.eq(2).all()
        and not archive.duplicated(KEYS).any(),
        "DIRT_REPAIRED_SCOPE",
    )
    contract = training._contracts(pins, flat_recipe=training.policy()["flat_recipe"])[
        "flat"
    ]
    numeric, categorical = contract["numeric"], contract["categorical"]
    predictors = [*numeric, *categorical]
    c.require(
        len(set(predictors)) == len(predictors)
        and not set(predictors).intersection(
            {
                *flat.refinement.odds.GROUPS["W"],
                *flat.refinement.odds.GROUPS["P"],
                *LABELS,
                *KEYS,
            }
        ),
        "DIRT_REPAIRED_PREDICTOR_CONTRACT",
    )
    _, controls = flat.production.load(pins)
    saved = flat._order(controls["dirt"][1][[*KEYS, *LABELS]])
    c.require(
        saved.race_id.nunique() == 60 and not saved.duplicated(KEYS).any(),
        "DIRT_REPAIRED_SAVED_SCOPE",
    )
    archived_subset = flat._order(
        archive.loc[archive.race_id.isin(saved.race_id), [*KEYS, *LABELS]]
    )
    pd.testing.assert_frame_equal(archived_subset, saved, check_dtype=False)
    repaired, receipts = _canonical(saved, predictors, pins)
    archive_columns = [*KEYS, *LABELS, *predictors]
    baseline = flat._order(archive[archive_columns])
    inside = baseline.race_id.isin(saved.race_id)
    repaired = _in_dtype(repaired, baseline.dtypes, [*KEYS, *predictors])
    updated = flat._join(archived_subset, repaired, predictors)[archive_columns]
    updated = _in_dtype(updated, baseline.dtypes, archive_columns)
    merged = flat._order(pd.concat([baseline.loc[~inside], updated], ignore_index=True))
    pd.testing.assert_frame_equal(merged[[*KEYS, *LABELS]], baseline[[*KEYS, *LABELS]])
    pd.testing.assert_frame_equal(merged.loc[~inside], baseline.loc[~inside])
    pd.testing.assert_frame_equal(merged.loc[inside].reset_index(drop=True), updated)
    print(
        "dirt roster",
        int(merged.race_id.nunique()),
        "retrospective unchanged",
        baseline.loc[~inside].race_id.nunique(),
        flush=True,
    )
    flat_rows, _, form, _, _, before_clock, cats, limits = flat._inputs(pins)
    c.require(
        before_clock + flat.CLOCK == numeric and cats == categorical,
        "DIRT_REPAIRED_MATCH_STABLE_TRAINING",
    )
    flat_rows = flat_rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(flat_rows, form).T, strict=True))
    )
    train = flat_rows[[*KEYS, "finish_order", *predictors]]
    c.require(
        not train.duplicated(KEYS).any() and train.race_date.is_monotonic_increasing,
        "DIRT_REPAIRED_ORIGINAL_TRAINING_ROSTER",
    )
    paths = {
        name: c.file_sha(store.write_parquet(name, frame))
        for name, frame in (
            ("training.parquet", train),
            ("archive.parquet", merged),
            ("morning.parquet", updated),
        )
    }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "files": paths,
                "numeric": numeric,
                "categorical": categorical,
                "predictors": predictors,
                "official_labels": LABELS,
                "ledger_sha": archive_doc["ledger_sha"],
                "previous_full_dirt_sha": archive_doc["report_sha"],
                "inputs": pins,
                "training_source_historic_limits": limits,
                "training_races": int(train.race_id.nunique()),
                "training_rows": len(train),
                "training_span": [train.race_date.min(), train.race_date.max()],
                "archive_races": int(merged.race_id.nunique()),
                "archive_rows": len(merged),
                "repaired_archive_races": int(updated.race_id.nunique()),
                "repaired_archive_rows": len(updated),
                "untouched_archive_races": int(merged.loc[~inside].race_id.nunique()),
                "saved_morning_races": int(updated.race_id.nunique()),
                "saved_morning_rows": len(updated),
                "separate_actual_morning_subset_no_extra_races": True,
                "training_availability": "Unchanged signed flat chronology plus original clock projection. New basic and formal source receipts were not retroactively inserted. No new November train labels added.",
                "historical_availability": "Retrospective archival predecessor inputs are unmodified outside the exact retained saved-morning rosters. Only those races use original morning card and actual availability-checked repaired history.",
                "history_repair_receipts": receipts,
                "same_day_single_place_odds_predictors": False,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(build(parser.parse_args().output), flush=True)
