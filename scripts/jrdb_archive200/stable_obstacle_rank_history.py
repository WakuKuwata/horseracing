"""Supply the signed obstacle rank-only supplement without changing legacy release code."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import stable_history_sources as sources
from . import stable_obstacle_features as legacy

c, raw = legacy.common, legacy.morning


@dataclass(frozen=True)
class ObstacleHistory:
    rows: pd.DataFrame
    legacy_formal_sources: list[dict]
    extra_formal_sources: list[dict]
    rank_only_sources: list[dict]


def _metadata(member, results):
    """Read the SED roster envelope; admit only reconciled status and ranks."""
    original = legacy._history_frame(legacy.sed_history(member))
    positions = {
        tuple(key): (status, finish)
        for *key, status, finish in original[
            [*legacy.KEYS[1:], "result_status", "finish_order"]
        ].itertuples(index=False, name=None)
    }
    values = set(results)
    c.require(values <= positions.keys(), "STABLE_OBSTACLE_RANK_HISTORY_ROSTER_CHANGED")
    for key, (status, finish) in results.items():
        old_status, old_finish = positions[key]
        same = (
            pd.isna(finish)
            and pd.isna(old_finish)
            or pd.notna(finish)
            and pd.notna(old_finish)
            and old_finish == finish
        )
        c.require(
            old_status == status and same,
            "STABLE_OBSTACLE_RANK_HISTORY_OUTCOME_CHANGED",
        )
    keep = pd.MultiIndex.from_frame(original[legacy.KEYS[1:]]).isin(values)
    return original.loc[keep, legacy.HISTORY]


def _recent_members(root, days, cutoff):
    by_id = {}

    def include(row):
        stamp = row.get("day")
        return row["kind"] == "SED" and stamp in days and row["variant"] == "daily"

    for _, members in legacy.candidate_sources.archive_members(
        root, {"SED"}, lambda _: False, include=include
    ):
        for member in members:
            if member.day.isoformat() in days and raw.available(member) <= cutoff:
                by_id[member.source_id] = member
    return by_id


def _basic(root, reference, cutoff, archived, previous):
    frames = []
    original = {
        r["data_date"]: r
        for r in previous
        if r["history_role"] == "verified_archive_rank_only"
    }
    captures = {
        r["data_date"]: r
        for r in previous
        if r["history_role"] == "verified_daily_rank_only"
    }
    members = _recent_members(root, set(captures), cutoff) if captures else {}
    for day, results in sorted(reference.items()):
        stamp = day.isoformat()
        ref = original.get(stamp) or captures.get(stamp)
        (sed,) = [item for item in ref["members"] if item["kind"] == "SED"]
        if stamp in original:
            (source,) = [
                p for p in archived[day]["SED"] if p["sha256"] == sed["member_sha256"]
            ]
            member = legacy.long_dataset._member(root, source, day)
        else:
            member = members.get(sed["source_id"])
        c.require(
            member is not None and raw.reference(member) == sed,
            "STABLE_OBSTACLE_RANK_HISTORY_SOURCE_CHANGED",
        )
        frames.append(_metadata(member, results))
    return frames


def project(root, day, cutoff, frozen_history, *, archive_ready_at=None):
    """Load rank-only SED and formal captures for an explicitly opted-in forecast.

    Keeping the three receipts separate lets clock-specific consumers bind to
    formal originals, and keeps existing installed release digests verifiable.
    """
    root = Path(root).resolve()
    if archive_ready_at is None:
        _, archive_ready_at = legacy._raw_proof(root)
    prefix, old_receipts = legacy.production_history(
        root, day, cutoff, frozen_history, archive_ready_at=archive_ready_at
    )
    end = day - timedelta(days=legacy.LAG_DAYS)
    old_dates = {date.fromisoformat(d) for d in prefix.race_date.unique()}
    newest = [
        m
        for m in sources.formal_source_receipts(root, cutoff, legacy.ARCHIVE_END, end)
        if m.day not in old_dates
    ]
    form_dates = old_dates | {m.day for m in newest}
    read_start = date.fromisoformat(frozen_history.race_date.min())
    read_end = min(end, legacy.ARCHIVE_END)
    if read_start <= read_end:
        archive, proof = legacy.long_dataset._inventory(root, read_start, read_end)
        long_manifest = c.sealed(c.read(legacy.LONG / "manifest.json"), "manifest_sha")
        c.require(
            long_manifest["source_inventory"] == proof,
            "STABLE_OBSTACLE_RANK_HISTORY_INVENTORY",
        )
        gaps = {
            d for d, info in archive.items() if info.get("SED") and d not in form_dates
        }
        original, original_receipts = sources.archived_rank_only(
            root,
            {"archive": proof, "archive_ready_at": archive_ready_at.isoformat()},
            gaps,
            cutoff,
        )
    else:
        archive, original, original_receipts = {}, {}, []
    recent, recent_receipts = sources.recent_rank_only(
        root, cutoff, legacy.ARCHIVE_END, end, form_dates
    )
    provenance = original_receipts + recent_receipts
    amendments = _basic(root, original | recent, cutoff, archive, provenance)
    additions = [legacy._history_frame(legacy.sed_history(m)) for m in newest]
    combined = (
        pd.concat([prefix, *additions, *amendments], ignore_index=True)
        .sort_values(legacy.KEYS, kind="stable")
        .reset_index(drop=True)
    )
    c.require(
        not combined.duplicated(legacy.KEYS).any()
        and combined.race_date.le(end.isoformat()).all()
        and list(combined.columns) == legacy.HISTORY,
        "STABLE_OBSTACLE_RANK_HISTORY_TIME_OR_KEYS",
    )
    return ObstacleHistory(
        combined, old_receipts, [raw.reference(m) for m in newest], provenance
    )
