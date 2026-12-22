"""Read timestamped JRDB formal results and verify archived rank-only history."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime

from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single

from scripts.jrdb_morning184 import common
from scripts.jrdb_production187 import past

from . import candidate_sources, long_dataset, morning_dataset
from . import stable_three_year_race_ledger as results


def formal_source_receipts(root, cutoff, after, end, *, days=None):
    """Use the actual receipt processing time across both JRDB collectors."""
    folders = root / "artifacts/source-adoption187/formal-sources"
    for path in sorted(folders.glob("*/source.json")):
        day = date.fromisoformat(path.parent.name)
        if not after < day <= end or (days is not None and day not in days):
            continue
        doc = common.sealed(common.read(path), "receipt_sha")
        requested, fetched, ready = (
            datetime.fromisoformat(doc[key])
            for key in ("requested_at", "fetched_at", "processed_at")
        )
        if ready > cutoff:
            continue
        common.require(
            doc["status"] == "CAPTURED_FORMAL_NATIVE_SED"
            and doc["source"] == "jrdb"
            and doc["kind"] == "SED"
            and doc["data_date"] == day.isoformat()
            and doc["schema_sha"] == past.SCHEMA_SHA
            and requested <= fetched <= ready
            and morning_dataset.sed_edition(day, fetched) == "formal"
            and doc["source_url_sha256"] == source_url_sha256(url_single("SED", day)),
            "STABLE_HISTORY_FORMAL_RECEIPT_INVALID",
        )
        archive_path = common.regular(doc["archive_path"])
        member_path = common.regular(doc["member_path"])
        common.require(
            archive_path.is_relative_to(path.parent)
            and member_path.is_relative_to(path.parent)
            and common.file_sha(archive_path) == doc["archive_sha"]
            and common.file_sha(member_path) == doc["member_sha"],
            "STABLE_HISTORY_FORMAL_BYTES_CHANGED",
        )
        raw = past._unpack_sed(archive_path.read_bytes(), doc["archive_name"], day)
        common.require(
            raw == member_path.read_bytes(), "STABLE_HISTORY_FORMAL_MEMBER_CHANGED"
        )
        member = candidate_sources.Member(
            "SED",
            day,
            raw,
            doc["receipt_sha"],
            "formal_capture",
            doc["fetched_at"],
            doc["processed_at"],
            doc["archive_sha"],
        )
        common.require(
            morning_dataset.has_formal_details(member),
            "STABLE_HISTORY_FORMAL_DETAILS_REQUIRED",
        )
        yield member


def _rank_only(day, members, role, ready, **extra):
    races, runners = results._day_rows(day, members)
    eligible = {
        race["race_id"]
        for race in races
        if race["settlement_status"] in {"SETTLED", "RANK_SETTLED_NO_PLACE_PAYOUT"}
    }
    verified = {}
    for runner in runners:
        status = runner["result_status"]
        if runner["race_id"] in eligible and status in {
            "finished",
            "stopped",
            "disqualified",
        }:
            key = tuple(runner[column] for column in morning_dataset.KEYS[1:])
            verified[key] = (status, runner["finish_order"])
    return verified, {
        "data_date": day.isoformat(),
        "history_role": role,
        "races": len(eligible),
        "runners": len(verified),
        "available_at": ready.isoformat(),
        "members": [
            morning_dataset.reference(member)
            for group in members.values()
            for member in group
        ],
        **extra,
    }


def archived_rank_only(root, release, days, cutoff):
    """Keep outcome ranks only when the signed SED agrees with JRDB card and payouts."""
    if not days:
        return {}, []
    inventory, proof = long_dataset._inventory(root, min(days), max(days))
    common.require(proof == release["archive"], "STABLE_HISTORY_GAP_SOURCE_CHANGED")
    ready = datetime.fromisoformat(release["archive_ready_at"])
    common.require(ready <= cutoff, "STABLE_HISTORY_ARCHIVE_NOT_READY")
    prior, evidence = {}, []
    for day in sorted(days):
        refs = inventory.get(day, {})
        members = {
            kind: [
                long_dataset._member(root, ref, day)
                for ref in refs.get(kind, ())
                if datetime.fromisoformat(ref["fetched_at"]) <= cutoff
            ]
            for kind in sorted(results.KINDS)
        }
        if all(members.values()):
            verified, ref = _rank_only(
                day,
                members,
                "verified_archive_rank_only",
                ready,
                qualification_sha256=proof["qualification_sha256"],
            )
            if verified:
                prior[day] = verified
                evidence.append(ref)
    return prior, evidence


def recent_rank_only(root, cutoff, after, end, formal_dates):
    """Use certified basic daily captures when the detailed edition is unavailable."""
    groups = defaultdict(lambda: defaultdict(list))

    def include(record):
        stamp = record.get("day")
        return (
            record["kind"] in results.KINDS
            and record["variant"] == "daily"
            and stamp is not None
            and after.isoformat() < stamp <= end.isoformat()
            and date.fromisoformat(stamp) not in formal_dates
            and datetime.fromisoformat(record["observed_at"]) <= cutoff
        )

    for _, members in candidate_sources.archive_members(
        root, results.KINDS, lambda _: False, include=include
    ):
        for member in members:
            if after < member.day <= end and member.day not in formal_dates:
                groups[member.day][member.kind].append(member)
    needs_cards = {
        day
        for day, slots in groups.items()
        if slots.get("SED")
        and slots.get("HJC")
        and any(not slots.get(kind) for kind in {"BAC", "KYI"})
    }
    if needs_cards:
        for member in candidate_sources.morning_members(
            root, {"BAC", "KYI"}, lambda _: False
        ):
            if (
                member.day in needs_cards
                and morning_dataset.available(member) <= cutoff
            ):
                groups[member.day][member.kind].append(member)
    prior, evidence = {}, []
    for day, slots in sorted(groups.items()):
        picks = {
            kind: morning_dataset.latest_before(slots[kind], cutoff)
            for kind in sorted(results.KINDS)
        }
        if all(picks.values()):
            ready = max(morning_dataset.available(member) for member in picks.values())
            verified, ref = _rank_only(
                day,
                {kind: [member] for kind, member in picks.items()},
                "verified_daily_rank_only",
                ready,
            )
            if verified:
                prior[day] = verified
                evidence.append(ref)
    return prior, evidence
