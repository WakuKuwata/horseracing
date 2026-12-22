"""Check if dirt runner/rider late-clock contrast has sufficient signed support."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.kyi import LAYOUT as KYI
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import native_person_id
from threadpoolctl import threadpool_limits

from . import stable_goal_dirt_new_connection_history as connections
from . import stable_goal_dirt_preparation_interval_audit as prep


c, flat, publisher = prep.c, prep.flat, prep.publisher
KEYS = prep.KEYS
OUT = prep.OUT.with_name("stable-goal-dirt-rider-late-source-audit-20261205-v1")
FIRST, LAST = "2024-01-01", "2025-01-01"
LAG, WINDOW, DISTANCE_BAND, MIN_GROUP = 7, 365, 200, 2
FEATURE = "dirt_same_rider_late_advantage_vs_other_riders"


def _program_riders(rows, source, pins):
    datasets = publisher.long_dataset
    end, begin = (
        date.fromisoformat(rows.race_date.agg(name)) for name in ("max", "min")
    )
    originals, inventory = datasets._inventory(c.ROOT, begin, end)
    c.require(source["archive"] == inventory, "DIRT_RIDER_CLOCK_ARCHIVE_SCOPE")
    index = c.ROOT / inventory["path"]
    flat._checked_file(index, inventory["sha256"], pins)
    flat._checked_file(
        index.with_name("qualification.final.json"),
        inventory["qualification_sha256"],
        pins,
    )
    layout = KYI
    rider = next(field for field in layout.fields if field.name == "jockey_code")
    selected, members, absent = [], {}, []
    for stamp, field in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        ref = datasets._single(originals.get(day, {}), "KYI")
        if ref is None:
            absent.append(stamp)
            continue
        member = datasets._member(c.ROOT, ref, day)
        matched = set(field[KEYS[1:]].itertuples(index=False, name=None))
        records, bad, _ = split_records(member.raw, layout.record_length - 2)
        c.require(records and not bad, "DIRT_RIDER_CLOCK_KYI_PHYSICAL_RECORD")
        for line, _, raw in records:
            key = (
                race_id_from_key(raw[:8].decode("ascii"), file_year=day.year),
                horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=day.year),
                int(raw[8:10]),
            )
            if key in matched:
                name = native_person_id("jockey", decode_field(raw, rider, line))
                selected.append((stamp, *key, name))
        members[stamp] = publisher.morning.reference(member)["member_sha256"]
    people = pd.DataFrame(selected, columns=[*KEYS, "kyi_jockey_id"])
    c.require(
        not people.duplicated(KEYS).any() and end.isoformat() in members,
        "DIRT_RIDER_CLOCK_KYI_RUNNER_KEYS",
    )
    return people, members, absent


def _clock(official, people):
    joined = official.merge(people, on=KEYS, how="left", validate="one_to_one")
    ordinary = joined.abnormal_code.eq(0) | joined.abnormal_code.isna()
    late = pd.to_numeric(joined.last_3f, errors="coerce").where(ordinary)
    late = late.where(late.between(30, 55))
    pace = late.groupby(joined.race_id, sort=False)
    centered = (pace.transform("median") - late).where(pace.transform("count").ge(5))
    paired = joined.jockey_id.notna() & joined.kyi_jockey_id.eq(joined.jockey_id)
    ambiguous = joined.duplicated(["horse_id", "race_date"], keep=False)
    okay = paired & centered.notna() & ~ambiguous
    return joined.loc[okay, [*KEYS, "distance", "jockey_id"]].assign(
        late_clock_advantage=centered[okay]
    ), {
        "formal_dirt_runner_rows": len(official),
        "historical_rows_with_valid_centered_last_3f": int(centered.notna().sum()),
        "historical_rows_with_both_rider_ids": int(
            (joined.jockey_id.notna() & joined.kyi_jockey_id.notna()).sum()
        ),
        "historical_rows_with_matching_formal_and_declared_rider": int(paired.sum()),
        "historical_rows_with_rider_mismatch": int(
            (joined.jockey_id.notna() & joined.kyi_jockey_id.notna() & ~paired).sum()
        ),
        "historical_ambiguous_horse_days_excluded": int(ambiguous.sum()),
        "usable_historical_runner_rows": int(okay.sum()),
    }


def _days(rows):
    return rows.race_date.to_numpy(dtype="datetime64[D]").astype(np.int64)


def _contrast(cards, fact):
    candidates = cards[[*KEYS, "distance", "kyi_jockey_id"]].loc[
        cards.kyi_jockey_id.notna()
    ]
    prior = candidates.merge(
        fact, on="horse_id", validate="many_to_many", suffixes=("", "_prior")
    )
    age = _days(prior) - prior.race_date_prior.to_numpy(dtype="datetime64[D]").astype(
        np.int64
    )
    distance = (prior.distance - prior.distance_prior).abs()
    usable = prior.loc[
        (age >= LAG) & (age <= WINDOW) & distance.le(DISTANCE_BAND)
    ].copy()
    sole = usable.kyi_jockey_id.eq(usable.jockey_id)
    summaries = (
        usable.assign(same_rider=sole)
        .groupby([*KEYS, "same_rider"], sort=False)
        .late_clock_advantage.agg(["mean", "size"])
    )
    counts = (
        summaries["size"]
        .unstack(fill_value=0)
        .reindex(columns=(True, False), fill_value=0)
    )
    averages = summaries["mean"].unstack().reindex(columns=(True, False))
    same, different = counts[True], counts[False]
    n = 2.0 * same * different / (same + different)
    valid = same.ge(MIN_GROUP) & different.ge(MIN_GROUP)
    contrast = (averages[True] - averages[False]) * n / (n + 2.0)
    numeric = contrast.where(valid).rename(FEATURE).reset_index()
    result = cards[KEYS].merge(numeric, on=KEYS, how="left", validate="one_to_one")
    present = result[FEATURE].notna()
    c.require(present.sum() == int(valid.sum()), "DIRT_RIDER_CLOCK_SUPPORT_COUNTS")
    return result, {
        "any_verified_prior_run_in_scope": len(counts),
        "at_least_one_run_with_current_rider": int(same.gt(0).sum()),
        "at_least_two_each_riders": int(valid.sum()),
        "race_count_with_at_least_one_supported_runner": result.loc[
            present, "race_id"
        ].nunique(),
        "race_count_with_at_least_one_third_runners_supported": int(
            present.groupby(result.race_id).mean().ge(1 / 3).sum()
        ),
        "share_of_runner_rows": float(present.mean()),
        "late_contrast_p10_p50_p90_seconds": result.loc[present, FEATURE]
        .quantile([0.1, 0.5, 0.9])
        .tolist(),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    for relative in (
        "scripts/jrdb_archive200/stable_v9_dirt_progression.py",
        "scripts/jrdb_archive200/stable_dirt_context_features.py",
        "scripts/jrdb_archive200/stable_v14_connection_residuals.py",
        "scripts/jrdb_archive200/stable_goal_dirt_new_connection_history.py",
        "scrape/src/horseracing_scrape/jrdb/parity.py",
        "scrape/src/horseracing_scrape/jrdb/layout/kyi.py",
        "scrape/src/horseracing_scrape/jrdb/layout/sed.py",
    ):
        path = c.ROOT / relative
        pins[str(path)] = c.file_sha(path)
    contract = {
        "coverage_period_inclusive_exclusive": [FIRST, LAST],
        "proposed_single_feature": FEATURE,
        "prior_dirt_only_and_date_age_inclusive": [LAG, WINDOW],
        "max_prior_distance_gap_metres": DISTANCE_BAND,
        "minimum_distinct_formal_starts_per_rider_side": MIN_GROUP,
        "summary": "Difference in means of measured prior SED last-3f faster than prior field median, current declared vs other verified riders for same horse. Both groups require at least two valid starts, shrink using n_harmonic/(n_harmonic+2).",
        "previous_families": "Dirt v9 pair tested full-race clock, finish and turn-position terms; dirt context already tested finish merit same vs other; v14 tested outcome residual pairing; v20 is individual jockey or trainer history.",
        "clock_semantics": "Canonical JRDB SED last_3f. JRDB first_3f derives from position outside 1200 m and is outside this hypothesis.",
        "no_target_outcomes_or_scores_opened": True,
        "fitting_allowed": False,
        "definition_source_pins": pins.copy(),
    }
    rule = c.seal(contract, "definition_sha")
    written_plain = store.root / "definition.json"
    if written_plain.is_file():
        c.require(
            c.read(written_plain) == rule, "DIRT_RIDER_CLOCK_FIXED_AUDIT_DEFINITION"
        )
    else:
        store.write_json("definition.json", rule)

    base, long = flat.refinement.RELEASE, connections.peer.LONG
    source = flat.production._doc(base / "manifest.json", "release_sha", pins)
    meta = flat.production._doc(long / "manifest.json", "manifest_sha", pins)
    source_path = flat._checked_file(
        base / "form.parquet", source["files"]["form.parquet"], pins
    )
    prior_first = (date.fromisoformat(FIRST) - timedelta(days=WINDOW)).isoformat()
    prior_max = (date.fromisoformat(LAST) - timedelta(days=LAG + 1)).isoformat()
    formal = pd.read_parquet(
        source_path,
        columns=[
            *KEYS,
            "distance",
            "track_code",
            "jockey_id",
            "last_3f",
            "abnormal_code",
        ],
        filters=[
            ("race_date", ">=", prior_first),
            ("race_date", "<=", prior_max),
            ("track_code", "==", 2),
        ],
    )
    width = meta["years"]["2024"]["files"]
    roster = pd.read_parquet(
        connections.peer._file(long, width, "features", pins),
        columns=[*KEYS, "distance", "track_code", "jockey_id", "entry_status"],
        filters=[("track_code", "==", 2), ("entry_status", "==", "started")],
    )
    c.require(
        not roster.duplicated(KEYS).any()
        and not formal.duplicated(KEYS).any()
        and roster.race_date.between(FIRST, LAST, inclusive="left").all(),
        "DIRT_RIDER_CLOCK_SOURCE_UNIQUE_SCOPE",
    )
    keys = flat._order(pd.concat((formal[KEYS], roster[KEYS])).drop_duplicates(KEYS))
    riders, proof, missing = _program_riders(keys, source, pins)
    clock, census = _clock(formal, riders)
    card = flat._order(roster.merge(riders, on=KEYS, how="left", validate="one_to_one"))
    compared = card.kyi_jockey_id.notna() & card.jockey_id.notna()
    result, coverage = _contrast(card, clock)
    changed, _ = _contrast(card.assign(**connections.parent.ODDS_PROBES), clock)
    pd.testing.assert_frame_equal(result, changed, check_exact=True)
    table = store.write_parquet("input-coverage.parquet", result)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "definition_sha": rule["definition_sha"],
                "source_pins": pins,
                "archival_morning_claim": "Historical dated source reconstruction. Contemporaneous acquisition timestamps were not imputed.",
                "formal_candidate_prior_date_envelope": [prior_first, prior_max],
                "official_form_sha": source["release_sha"],
                "target_race_count": card.race_id.nunique(),
                "target_runner_count": len(card),
                "target_with_raw_kyi_declared_current_rider": int(
                    card.kyi_jockey_id.notna().sum()
                ),
                "target_kyi_and_signed_feature_role_comparison_rows": int(
                    compared.sum()
                ),
                "target_kyi_role_mismatch": int(
                    (compared & card.kyi_jockey_id.ne(card.jockey_id)).sum()
                ),
                "audited_prior": census,
                "supported_target_scope": coverage,
                "KYI_members": proof,
                "missing_KYI_dates": missing,
                "same_day_jra_odds_mutation_bitwise": True,
                "input_only_tape_sha": c.file_sha(table),
                "actual_fits": 0,
                "target_outcomes_scored": False,
                "public_changed": False,
            },
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
