"""Test take-to-another-venue dirt clock history by BAC turning direction."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb import decode as jrdb_decode
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_scrape.jrdb.layout import bac
from horseracing_scrape.jrdb import models as jrdb_models
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_new_connection_history as v20
from . import stable_goal_dirt_new_connection_history_native as native

c, flat, peer, fitting = v20.c, v20.flat, v20.peer, v20.fitting
KEYS, LABELS, HEADS = v20.KEYS, v20.LABELS, v20.HEADS
LONG = v20.peer.LONG
LONG_DATASET = flat.refinement.odds.long_dataset
OUT = v20.OUT.with_name("stable-goal-annual-dirt-v20-bac-turn-2023-20261205-v1")
FEATURES = ("dirt_bac_turn_clock_contrast", "dirt_bac_turn_comparable_starts")
LAG, WINDOW, DISTANCE_BAND, SHRINK = 7, 730, 200, 4
DIRT, DIRECTIONS = 2, (1, 2)
TARGET_AUDIT = ("2024", "2025")


def _read_bac(begin, end, pins):
    read = flat.production._doc
    long_manifest = read(LONG / "manifest.json", "manifest_sha", pins)
    inventory, references = LONG_DATASET._inventory(c.ROOT, begin, end)
    c.require(
        references == long_manifest["source_inventory"],
        "DIRT_BAC_TURN_SIGNED_ORIGINALS",
    )
    original = c.ROOT / references["path"]
    pins[str(original)] = references["sha256"]
    pins[str(original.with_name("qualification.final.json"))] = references[
        "qualification_sha256"
    ]
    known, counters = [], Counter()
    for day, files in sorted(inventory.items()):
        possible = defaultdict(set)
        for authority in files.get("BAC", ()):
            member = LONG_DATASET._member(c.ROOT, authority, day)
            for row in LONG_DATASET._decode(member):
                if row.track_code != DIRT:
                    continue
                identity = race_id_from_key(row.key, file_year=day.year)
                if identity is None:
                    continue
                c.require(row.race_date == day, "DIRT_BAC_TURN_PROGRAM_DATE")
                counters[f"{day.year}_edition_{row.data_kubun}"] += 1
                possible[identity].add((row.distance, row.turn_code))
        for key, entries in possible.items():
            if len(entries) == 1:
                dist, turn = next(iter(entries))
                known.append((day.isoformat(), key, dist, turn))
            else:
                counters[f"{day.year}_ambiguous_race"] += 1
    cards = pd.DataFrame(
        known, columns=["race_date", "race_id", "distance", "bac_turn"]
    )
    c.require(
        not cards.duplicated(["race_date", "race_id"]).any(),
        "DIRT_BAC_TURN_RACE_NOT_UNIQUE",
    )
    return cards, dict(counters)


def _fixed_directions(old):
    directions, observations = {}, {}
    for venue, races in old.groupby(old.race_id.str[4:6], sort=True):
        counts = races.bac_turn.value_counts(dropna=False)
        if len(counts) == 1 and counts.index[0] in DIRECTIONS:
            directions[venue] = int(counts.index[0])
            observations[venue] = int(counts.iloc[0])
    return directions, observations


def _native_direction_proof(directions, pins):
    proof = flat.production._doc(native.OUT / "report.json", "report_sha", pins)
    day = date.fromisoformat(proof["forecast_day"])
    cutoff = datetime.fromisoformat(proof["forecast_cutoff"])
    member = native.collector._members(day, cutoff)["BAC"]
    original = next(
        ref for ref in proof["target_card_originals"] if ref["kind"] == "BAC"
    )
    available = native.publisher.morning.available(member)
    c.require(
        available <= cutoff and original == native.publisher.morning.reference(member),
        "DIRT_BAC_TURN_NATIVE_SOURCE_OR_TIME",
    )
    confirmed, rejected, editions = 0, 0, Counter()
    for row in LONG_DATASET._decode(member):
        rid = race_id_from_key(row.key, file_year=day.year)
        if rid and row.track_code == DIRT:
            editions[str(row.data_kubun)] += 1
            if (
                directions.get(rid[4:6]) == row.turn_code
                and row.turn_code in DIRECTIONS
            ):
                confirmed += 1
            else:
                rejected += 1
    return {
        "forecast_day": day.isoformat(),
        "cutoff": cutoff.isoformat(),
        "available_at": available.isoformat(),
        "matching_dirt_races": confirmed,
        "other_dirt_races": rejected,
        "edition_codes": dict(editions),
        "member_sha": original["member_sha256"],
    }


def _formal_clock(directions, begin, end, pins):
    form = flat.refinement.RELEASE / "form.parquet"
    source = flat.production._doc(form.with_name("manifest.json"), "release_sha", pins)
    path = flat._checked_file(form, source["files"][form.name], pins)
    selected = pd.read_parquet(
        path,
        columns=[
            *KEYS,
            "track_code",
            "distance",
            "finish_order",
            "finish_time",
            "abnormal_code",
        ],
        filters=[
            ("race_date", ">=", begin.isoformat()),
            ("race_date", "<=", end.isoformat()),
            ("track_code", "=", DIRT),
        ],
    )
    has_matched_turn = selected.assign(
        bac_turn=selected.race_id.str[4:6].map(directions)
    )
    rate = has_matched_turn.finish_time / (has_matched_turn.distance / 1000)
    valid = (
        rate.between(44, 96)
        & has_matched_turn.finish_order.ge(1)
        & ~has_matched_turn.abnormal_code.isin((1, 2, 3, 4, 5, 6))
    )
    rows = has_matched_turn.loc[
        valid & has_matched_turn.bac_turn.isin(DIRECTIONS)
    ].copy()
    seconds = rate.loc[rows.index]
    by_race = seconds.groupby(rows.race_id, sort=False)
    merit = by_race.transform("median") - seconds
    enough = by_race.transform("size").ge(3)
    result = flat._order(
        rows.loc[enough, [*KEYS, "distance", "bac_turn"]].assign(
            clock_merit=merit.loc[enough]
        )
    )
    c.require(
        not result.duplicated(KEYS).any() and np.isfinite(result.clock_merit).all(),
        "DIRT_BAC_TURN_FORMAL_CLOCK",
    )
    return result


def _days(series):
    return series.to_numpy(dtype="datetime64[D]").astype(np.int64)


def project(rows, past, directions, *, include_counts=False):
    query = rows.loc[rows.track_code.eq(DIRT), [*KEYS, "distance"]].reset_index(
        drop=True
    )
    query = query.assign(bac_turn=query.race_id.str[4:6].map(directions))
    result = np.full((len(query), 2), np.nan)
    counts = np.zeros((len(query), 2), dtype=int)
    known = query.bac_turn.isin(DIRECTIONS).to_numpy()
    result[known, 1] = 0.0
    day, distance, turn = (
        _days(query.race_date),
        query.distance.to_numpy(float),
        query.bac_turn.to_numpy(float),
    )
    venue = query.race_id.str[4:6].to_numpy()
    trails = {
        key: frame for key, frame in past.groupby("horse_id", sort=False, observed=True)
    }
    for horse, positions in query.groupby(
        "horse_id", sort=False, observed=True
    ).indices.items():
        trail = trails.get(horse)
        usable = positions[known[positions]]
        if trail is None or not len(usable):
            continue
        gap = day[usable, None] - _days(trail.race_date)[None, :]
        eligible = (
            (LAG <= gap)
            & (gap < LAG + WINDOW)
            & (
                np.abs(distance[usable, None] - trail.distance.to_numpy(float)[None, :])
                <= DISTANCE_BAND
            )
            & (venue[usable, None] != trail.race_id.str[4:6].to_numpy()[None, :])
        )
        match = turn[usable, None] == trail.bac_turn.to_numpy(float)[None, :]
        same, opposite = eligible & match, eligible & ~match
        a, b = same.sum(axis=1), opposite.sum(axis=1)
        counts[usable] = np.c_[a, b]
        both = (a > 0) & (b > 0)
        merit = trail.clock_merit.to_numpy(float)
        support = 2 * a[both] * b[both] / (a[both] + b[both])
        contrast = (same[both] @ merit) / a[both] - (opposite[both] @ merit) / b[both]
        result[usable[both], 0] = contrast * support / (support + SHRINK)
        result[usable[both], 1] = support
    data = dict(zip(FEATURES, result.T, strict=True))
    if include_counts:
        data.update(
            turn_same_count=counts[:, 0],
            turn_opposite_count=counts[:, 1],
            audited_bac_turn=turn,
        )
    return flat._order(
        rows.merge(
            query[KEYS].assign(**data), on=KEYS, how="left", validate="one_to_one"
        )
    )


@threadpool_limits.wrap(limits=1)
def audit(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (
            bac,
            jrdb_decode,
            jrdb_models,
            LONG_DATASET,
            v20,
            fitting,
            native,
        )
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    name = "dirt_archive_full.parquet"
    all_rows = table(fitting.OUT / name, source["files"][name], pins)
    cases = flat._order(
        all_rows.loc[
            all_rows.race_date.str[:4].isin(TARGET_AUDIT),
            [*KEYS, "track_code", "distance"],
        ]
    )
    old, old_editions = _read_bac(date(2007, 1, 1), date(2015, 12, 31), pins)
    directions, observations = _fixed_directions(old)
    modern, editions = _read_bac(date(2024, 1, 1), date(2025, 12, 31), pins)
    modern_parity = {}
    for year, rows in modern.groupby(modern.race_date.str[:4]):
        matched = rows.bac_turn.eq(rows.race_id.str[4:6].map(directions))
        modern_parity[year] = {
            "matching_programs": int(matched.sum()),
            "other_programs": int((~matched).sum()),
        }
    native_proof = _native_direction_proof(directions, pins)
    c.require(
        len(directions) == 10
        and all(not x["other_programs"] for x in modern_parity.values())
        and native_proof["matching_dirt_races"] > 0
        and not native_proof["other_dirt_races"],
        "DIRT_BAC_TURN_STATIC_MAP_NOT_PROVED",
    )
    begin, end = date(2021, 12, 1), date(2025, 12, 31)
    past = _formal_clock(directions, begin, end, pins)
    projected = project(cases, past, directions, include_counts=True)
    census = {}
    for year, rows in projected.groupby(projected.race_date.str[:4]):
        known = rows.audited_bac_turn.isin(DIRECTIONS)
        both = rows[FEATURES[0]].notna()
        census[year] = {
            "runners": len(rows),
            "races": rows.race_id.nunique(),
            "known_nonstraight_program_runners": int(known.sum()),
            "known_nonstraight_program_races": rows.loc[known, "race_id"].nunique(),
            "valid_both_turn_history_runners": int(both.sum()),
            "valid_both_turn_history_races": rows.loc[both, "race_id"].nunique(),
            "valid_both_turn_runner_share": float(both.mean()),
            "target_races_by_known_direction": {
                str(int(turn)): group.race_id.nunique()
                for turn, group in rows.loc[known].groupby("audited_bac_turn")
            },
            "same_prior_start_median_when_supported": float(
                rows.loc[both, "turn_same_count"].median()
            )
            if both.any()
            else None,
            "opposite_prior_start_median_when_supported": float(
                rows.loc[both, "turn_opposite_count"].median()
            )
            if both.any()
            else None,
        }
    report = c.seal(
        {
            "diagnostic_for_only": list(TARGET_AUDIT),
            "source_and_definition": "Signed 2007–2015 JRDB BAC certifies invariant physical direction for each dirt venue before any training. Turn 1 right/clockwise, 2 left/counterclockwise. Straight or ambiguous venues are unknown. Exact target venue decides the turn with no retrospective same-race input. Verified dirt SED formal clock data only, race-centered in seconds/km, D−7. Comparable earlier races within 200m, at a different venue to test direction transfer, during trailing 730 days. Harmonic count shrinkage of 4 starts; no target odds or labels read.",
            "initial_audit_blocker": "Restricting historical BAC to edition code 3 yielded no archived records. Captured timely BAC can have code 4. Corrected audit distinguishes documented course geometry from actual recorded original availability.",
            "historical_reconstructed_publication_timestamp": False,
            "eligible_features": list(FEATURES),
            "input_edition_counts": editions,
            "pre_training_original_edition_counts": old_editions,
            "fixed_pre_training_venue_turn": directions,
            "pre_training_venue_original_race_counts": observations,
            "modern_archived_original_parity": modern_parity,
            "actual_09_jst_bac_technical_parity": native_proof,
            "2024_25_support": census,
            "formal_dirt_clock_history_rows": len(past),
            "formal_dirt_clock_history_races": past.race_id.nunique(),
            "tree_fits": 0,
            "source_pins": dict(pins),
        },
        "audit_sha",
    )
    return store.write_json("coverage-audit.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit",))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(audit(args.output), flush=True)
