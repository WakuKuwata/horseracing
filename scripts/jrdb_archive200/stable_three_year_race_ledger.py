"""Build a race and starter ledger for a retrospective forecast comparison."""

from __future__ import annotations

import argparse
import datetime as dt
from collections import defaultdict
from pathlib import Path

import pandas as pd
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184.common import file_sha, seal

from . import candidate_sources as sources
from . import long_dataset as archive
from . import morning_dataset as morning

KINDS = {"BAC", "KYI", "SED", "HJC"}
NONSTARTERS = {"cancelled", "excluded"}
KEYS = morning.KEYS
START, END = dt.date(2023, 12, 4), dt.date(2026, 12, 3)
OUT = Path(
    "artifacts/jrdb-morning-dataset/stable-three-year-official-races-20261204-v1"
)


def _recent_members(root, last, since):
    def relevant(record):
        return (
            record["kind"] in KINDS
            and record["day"] is not None
            and since.isoformat() <= record["day"] <= last.isoformat()
            and record["variant"] == "daily"
        )

    groups = defaultdict(lambda: defaultdict(list))
    for _, members in sources.archive_members(
        root, KINDS, lambda _: False, include=relevant
    ):
        for member in members:
            groups[member.day][member.kind].append(member)
    for member in sources.morning_members(root, {"BAC", "KYI"}, lambda _: False):
        if since <= member.day <= last and member.variant == "morning":
            groups[member.day][member.kind].append(member)
    return groups


def _by_race(member, decode=archive._decode):
    grouped = defaultdict(list)
    for record in decode(member):
        rid = race_id_from_key(record.key, file_year=member.day.year)
        if rid is not None:
            grouped[rid].append(record)
    return grouped


def _outcomes(sed, hjc, known, declared):
    for results, variant in sed:
        if len(results) != len({number for _, number in results}):
            continue
        starters = {
            key for key, (status, _) in results.items() if status not in NONSTARTERS
        }
        if not starters or not starters.issubset(known):
            continue
        if any(status == "unknown" for status, _ in results.values()):
            continue
        winners = {number for (_, number), (_, rank) in results.items() if rank == 1}
        if not winners:
            continue
        rank_by_number = {
            number: rank
            for (_, number), (_, rank) in results.items()
            if rank is not None
        }
        for payout in hjc:
            if (
                any(amount < 100 for _, amount in (*payout.win, *payout.place))
                or {number for number, _ in payout.win} != winners
            ):
                continue
            paid = {number for number, _ in payout.place}
            if len(paid) != len(payout.place) or (not paid and declared >= 5):
                continue
            if paid and not any(
                paid
                == {number for number, rank in rank_by_number.items() if rank <= depth}
                for depth in (2, 3)
            ):
                continue
            return results, paid, variant
        if not hjc and variant == "formal_sed" and len(known) == len(results):
            return results, None, variant
    return {}, None, None


def _day_rows(day, members):
    cards, entries, payouts, results = (
        {},
        defaultdict(dict),
        defaultdict(list),
        defaultdict(list),
    )
    morning_cards, morning_entries = set(), defaultdict(set)
    for member in members.get("BAC", ()):
        for rid, (record,) in _by_race(member).items():
            track = (record.track_code, record.distance, record.head_count)
            morning.require(
                rid not in cards or cards[rid][:2] == track[:2], "BAC_TRACK_CONFLICT"
            )
            cards.setdefault(rid, track)
            if member.variant == "morning":
                morning_cards.add(rid)
    for member in members.get("KYI", ()):
        for rid, rows in _by_race(member).items():
            for row in rows:
                horse = horse_id_from_blood_no(row.blood_reg_no, race_year=day.year)
                morning.require(horse is not None, "INVALID_KYI_HORSE_ID")
                key = horse, row.horse_number
                entries[rid].setdefault(key, not row.cancelled)
                if member.variant == "morning" and not row.cancelled:
                    morning_entries[rid].add(key)
    for member in members.get("HJC", ()):
        for rid, (record,) in _by_race(member).items():
            payouts[rid].append(record)
    for member in members.get("SED", ()):
        grouped = defaultdict(dict)
        for (rid, horse, number), outcome in morning.result_rows(member).items():
            grouped[rid][(horse, number)] = outcome
        variant = "formal_sed" if morning.has_formal_details(member) else "basic_sed"
        for rid, rows in grouped.items():
            results[rid].append((rows, variant))

    races, runners = [], []
    for rid in sorted(cards.keys() | entries.keys() | results.keys()):
        track, distance, declared = cards.get(rid, (None, None, None))
        roster = entries[rid]
        official, place, variant = _outcomes(
            sorted(results[rid], key=lambda result: result[1] != "formal_sed"),
            payouts[rid],
            roster,
            declared or len(roster),
        )
        starters = {
            key for key, (status, _) in official.items() if status not in NONSTARTERS
        }
        original_morning = rid in morning_cards and bool(morning_entries[rid])
        if track is None:
            status = "CARD_METADATA_MISSING"
        elif variant is None:
            status = "RESULT_OR_ROSTER_UNVERIFIED"
        elif place is None:
            status = "RANK_SETTLED_PLACE_UNVERIFIED"
        elif not place:
            status = "RANK_SETTLED_NO_PLACE_PAYOUT"
        else:
            status = "SETTLED"
        races.append(
            {
                "race_date": day.isoformat(),
                "race_id": rid,
                "track_code": track,
                "distance": distance,
                "declared_count": declared,
                "started_count": len(starters) if variant else None,
                "settlement_status": status,
                "result_source": variant,
                "saved_morning_card": original_morning,
                "saved_morning_field_matches_result": starters == morning_entries[rid]
                if original_morning and variant
                else None,
                "field_changed_after_card": starters
                != {key for key, active in roster.items() if active}
                if variant
                else None,
                "dead_heat": len(
                    [rank for _, rank in official.values() if rank in (1, 2, 3)]
                )
                != len({rank for _, rank in official.values() if rank in (1, 2, 3)})
                if variant
                else None,
            }
        )
        for horse, number in sorted(
            roster.keys() | official.keys(), key=lambda key: key[::-1]
        ):
            result_status, rank = official.get((horse, number), ("unknown", None))
            starter = (horse, number) in starters
            runners.append(
                {
                    "race_date": day.isoformat(),
                    "race_id": rid,
                    "horse_id": horse,
                    "horse_number": number,
                    "track_code": track,
                    "result_status": result_status,
                    "finish_order": rank,
                    "win": rank == 1 if starter else None,
                    "top2": rank is not None and rank <= 2 if starter else None,
                    "top3": rank is not None and rank <= 3 if starter else None,
                    "place": number in place if starter and place else None,
                    "place_training_eligible": bool(starter and place),
                }
            )
    return races, runners


def build(root, start, end, output):
    inventory, signed = archive._inventory(root, start, end)
    morning.require(inventory, "NO_VERIFIED_JRDB_DAYS")
    recent = _recent_members(root, end, max(start, dt.date(2026, 11, 9)))
    races, runners, member_references = [], [], []
    for day in sorted(inventory.keys() | recent.keys()):
        members = {
            kind: [archive._member(root, ref, day) for ref in refs]
            for kind, refs in inventory.get(day, {}).items()
            if kind in KINDS
        }
        for kind, captures in recent.get(day, {}).items():
            members.setdefault(kind, []).extend(captures)
        day_races, day_runners = _day_rows(day, members)
        races.extend(day_races)
        runners.extend(day_runners)
        member_references.extend(
            morning.reference(member)
            for captures in members.values()
            for member in captures
        )
    race_frame, runner_frame = pd.DataFrame(races), pd.DataFrame(runners)
    for col in ("track_code", "declared_count", "distance", "started_count"):
        race_frame[col] = race_frame[col].astype("Int16")
    for col in ("track_code", "finish_order"):
        runner_frame[col] = runner_frame[col].astype("Int16")
    for col in ("win", "top2", "top3", "place"):
        runner_frame[col] = runner_frame[col].astype("boolean")
    morning.require(not runner_frame.duplicated(KEYS).any(), "DUPLICATE_LEDGER_RUNNER")
    morning.require(not race_frame.duplicated(KEYS[:2]).any(), "DUPLICATE_LEDGER_RACE")
    store = ArtifactStore(output)
    race_path = store.write_parquet("races.parquet", race_frame)
    runner_path = store.write_parquet("runners.parquet", runner_frame)
    source_path = store.write_json("source-members.json", member_references)
    counts = (
        race_frame.groupby(["track_code", "settlement_status"], dropna=False)
        .size()
        .rename("races")
        .reset_index()
    )
    report = {
        "period": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "timezone": "Asia/Tokyo",
        },
        "jrdb_card_union_races": len(race_frame),
        "denominator_basis": "verified_JRDB_card_union_pending_independent_JRA_reconciliation",
        "counts": counts.astype({"track_code": "string"})
        .fillna("unknown")
        .to_dict("records"),
        "source_inventory": signed,
        "files": {
            path.name: file_sha(path) for path in (race_path, runner_path, source_path)
        },
    }
    return store.write_json("report.json", seal(report, "report_sha"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=dt.date.fromisoformat, default=START)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=END)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(build(morning.ROOT, args.start, args.end, args.output.absolute()))


if __name__ == "__main__":
    main()
