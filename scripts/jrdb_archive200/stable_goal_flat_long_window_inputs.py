"""Project pre-2016 JRDB runners under the exact stable flat input contract."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import candidate_sources
from . import no_current_odds_search as workout
from . import stable_goal_availability_inputs as recent

c, flat, publisher = recent.c, recent.flat, recent.publisher
rank, ability, odds = workout.rank, recent.ability, recent.odds
KEYS = recent.KEYS
OUT = recent.OUT.with_name("stable-goal-flat-long-window-20261205-v2")
LONG = OUT.parent / "long-2007-20261108-v1/manifest.json"
FIRST, LAST, PARITY_YEAR = "2007", "2015", "2016"
STARTS = {
    "current_2016": "2016-01-01",
    "long_2007": "2007-01-01",
    "long_2009": "2009-01-01",
}


def _verified_workout_members(receipts):
    required = {tuple(row) for row in receipts}
    verified = {}
    for member in candidate_sources.morning_members(
        c.ROOT,
        {"CHA", "CYB"},
        lambda _: False,
        historical=True,
    ):
        if member.variant != "archive" or not int(FIRST) <= member.day.year <= int(
            PARITY_YEAR
        ):
            continue
        key = (member.kind, member.day.isoformat(), candidate_sources._sha(member.raw))
        if key in required:
            verified[key] = {
                "kind": key[0],
                "day": key[1],
                "member_sha": key[2],
                "source": publisher.morning.reference(member),
            }
    c.require(set(verified) == required, "GOAL_LONG_WINDOW_WORKOUT_ARCHIVE_LINEAGE")
    return [verified[key] for key in sorted(verified)]


def _parity(old_schema, fresh, predictors, categories):
    wanted = old_schema.loc[
        old_schema.race_date.str.startswith(PARITY_YEAR)
    ].reset_index(drop=True)
    found = fresh.loc[fresh.race_date.str.startswith(PARITY_YEAR)].reset_index(
        drop=True
    )
    equal = flat._join(wanted[[*KEYS, "finish_order"]], found, predictors)
    visible = flat._join(found[KEYS], wanted, ["finish_order", *predictors])
    pd.testing.assert_frame_equal(found[KEYS], equal[KEYS], check_dtype=False)
    pd.testing.assert_frame_equal(visible[KEYS], found[KEYS], check_dtype=False)
    pd.testing.assert_series_equal(
        visible.finish_order, found.finish_order, check_dtype=False
    )
    changed = {}
    for field in predictors:
        present = visible[field]
        compare = found[field]
        if field in categories:
            bad = ~present.astype("string").fillna("").eq(
                compare.astype("string").fillna("")
            )
        else:
            bad = ~np.isclose(
                present.to_numpy(float, na_value=np.nan),
                compare.to_numpy(float, na_value=np.nan),
                atol=1e-9,
                rtol=0,
                equal_nan=True,
            )
        if count := int(bad.sum()):
            changed[field] = count
    return {
        "year": PARITY_YEAR,
        "races": int(found.race_id.nunique()),
        "rows": len(found),
        "columns": len(predictors),
        "columns_with_changes": changed,
    }


def _coverage(rows, predictors):
    result = {}
    for year, data in rows.groupby(rows.race_date.str[:4], sort=True):
        result[year] = {
            "races": int(data.race_id.nunique()),
            "rows": len(data),
            "features_non_null": {
                k: int(v) for k, v in data[predictors].count().items()
            },
            "track_counts": {
                str(int(kind)): int(count)
                for kind, count in data.groupby("track_code").race_id.nunique().items()
            },
        }
    return result


@threadpool_limits.wrap(limits=1)
def build(output):
    store = ArtifactStore(output.resolve())
    read = flat.production._doc
    pins = {
        str(Path(file).resolve()): c.file_sha(file)
        for file in (
            __file__,
            recent.__file__,
            workout.__file__,
            candidate_sources.__file__,
        )
    }
    archive = rank._manifest(LONG, "jrdb-long-dataset-v1")
    pins[str(LONG)] = c.file_sha(LONG)
    current = read(recent.OUT / "inputs.json", "inputs_sha", pins)
    origin = read(recent.ORIGIN / "report.json", "report_sha", pins)
    contract = recent.parent.train._contracts(
        pins, flat_recipe=recent.parent.train.policy()["flat_recipe"]
    )["flat"]
    predictors = contract["numeric"] + contract["categorical"]
    c.require(
        origin["predictors"] == predictors
        and not set(predictors).intersection(recent.parent.ODDS_PROBES)
        and archive["date_range_requested"][0] == "2007-01-01"
        and archive["historical_point_in_time_proven"] is False
        and odds.MIN_LAG_DAYS == ability.LAG == 7,
        "GOAL_LONG_WINDOW_SOURCE_CONTRACT",
    )
    release_path = recent.backfill.RELEASE
    release = read(release_path, "release_sha", pins)
    c.require(
        archive["source_inventory"] == release["archive"],
        "GOAL_LONG_WINDOW_ARCHIVE_MATCH",
    )
    inventory = c.ROOT / archive["source_inventory"]["path"]
    flat._checked_file(inventory, archive["source_inventory"]["sha256"], pins)
    for name in ("form.parquet", "prices.parquet"):
        flat._checked_file(release_path.with_name(name), release["files"][name], pins)
    cases = {
        year: record
        for year, record in archive["years"].items()
        if FIRST <= year <= PARITY_YEAR
    }
    plan = c.seal(
        {
            "hypothesis": "Adding pre-2016 racing observations under current predictor and label definitions helps present-day three-outcome accuracy. Test whole 2007 start and 2009 start with comparably available CHA archives against the fixed 2016 foundation.",
            "starts": STARTS,
            "training_only_extra_years": [FIRST, LAST],
            "parity_year": PARITY_YEAR,
            "source_eligibility": archive["training_rule"],
            "available_input_state": "historical reconstruction; no per-race 09:00 proof for the archive",
            "old_cha_coverage_rule": "Keep original nulls. 2007 and partial 2008 missing members are retained only in long_2007; both long fits have original 2007+ result history when as-of eligible.",
            "old_past_odds_rule": "Results archived in SED and shown only after D−7 to safe horse-history joins; KYI JRDB standard baseline is permitted; future/Same-day observed odds excluded from features and filters.",
            "candidate_prepared_morning_source": current["inputs_sha"],
            "pinned_before_comparison": dict(pins),
            "folds": recent.c.read(recent.OUT / "registration.json")["training"][
                "folds"
            ],
            "evaluation_dates_previously_used": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)

    cards = []
    for year, record in sorted(cases.items()):
        base = rank._frame(LONG, record["files"])
        ref = rank._read(
            LONG,
            record["files"]["comparison"],
            [*KEYS, "kijun_odds", "kijun_place_odds"],
        )
        c.require(
            base.race_id.nunique() == record["eligible_races"]
            and base.track_code.isin([1, 2]).all(),
            "GOAL_LONG_WINDOW_ARCHIVE_CENSUS",
        )
        cards.append(ability._reference(base, ref))
    cards = flat._order(pd.concat(cards, ignore_index=True))
    cards, workouts = workout._workouts(cards, inventory)
    selected = _verified_workout_members(workouts)
    workout_receipt = store.write_json("verified-workout-members.json", selected)
    print(
        "signed original archive cards",
        len(cards),
        "verified old workout members",
        len(selected),
        flush=True,
    )
    form, prices = [
        pd.read_parquet(
            release_path.with_name(name),
            filters=[("race_date", "<", f"{int(PARITY_YEAR) + 1}-01-01")],
        )
        for name in ("form.parquet", "prices.parquet")
    ]
    selected_columns = [*KEYS, "finish_order", *predictors]
    projection = recent._formal(cards, form, prices, contract["numeric"])[
        selected_columns
    ]
    projection = flat._order(projection)
    pd.testing.assert_frame_equal(cards[KEYS], projection[KEYS], check_dtype=False)
    orig = recent._checked(
        recent.OUT,
        "training_full.parquet",
        current["files"]["training_full.parquet"],
        pins,
    )
    witness = _parity(orig, projection, predictors, contract["categorical"])
    store.write_json(
        "projection-audit.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "witness": witness,
            },
            "audit_sha",
        ),
    )
    c.require(
        not witness["columns_with_changes"],
        f"GOAL_LONG_WINDOW_FEATURE_PARITY {witness['columns_with_changes']}",
    )
    old = projection.loc[~projection.race_date.str.startswith(PARITY_YEAR)]
    actual = store.write_parquet("older-training.parquet", old)
    return store.write_json(
        "older-inputs.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "paths": {p.name: c.file_sha(p) for p in (actual, workout_receipt)},
                "verified_2016_parity": witness,
                "per_year_coverage": _coverage(old, predictors),
                "oldest_day": str(old.race_date.min()),
                "latest_day": str(old.race_date.max()),
                "minimum_result_lag_days": odds.MIN_LAG_DAYS,
                "workout_record_members_per_year": {
                    f"{year}_{kind}": count
                    for (year, kind), count in sorted(
                        Counter(
                            (item["day"][:4], item["kind"]) for item in selected
                        ).items()
                    )
                },
                "same_day_market_filtered": False,
                "same_day_market_predictor": False,
                "archival_days_proven_live": False,
            },
            "input_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(build(parser.parse_args().output), flush=True)
