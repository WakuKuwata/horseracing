"""Which days race, and which races a day is expected to have (research D3, FR-003a / FR-023).

Kind of a day (``open`` / ``closed`` / ``unknown``):

* ``open`` — the DB has races for the day, or a JRDB file of the day exists, or the official
  出馬表 index lists the day;
* candidate days are Saturdays, Sundays and any day the index lists (a Monday holiday appears on
  the index); a weekday the index does not list and the DB / JRDB do not know is ``closed`` —
  quietly (no polling, no notification). This is the 2026-11-16 implementation decision: the
  strict rule ("closed only when an index covering the day omits it") would leave every Monday
  ``unknown`` because the index covers only the current meeting;
* a candidate day without any signal is ``unknown`` (never treated as ``closed``).

Expected races (only for ``open`` days):

* ``calendar`` — the official venue pages agree with the DB's races (venue, race number); the
  races the page shows as cancelled are taken out;
* ``kyi_fallback`` — a past day without a calendar answer: the JRDB KYI's race set equals the DB's
  (two writers' views agree);
* otherwise ``None`` (the stages then never report ``applied``).

The official answer comes from ``scripts/jra_ops.sh calendar D`` (read only) and is cached in
``state.json["calendar"]``: an ``open`` answer is kept, an incomplete one is retried after 2 h.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

from . import JST

RETRY_UNKNOWN = datetime.timedelta(hours=2)
INDEX_KEY = "_index"


@dataclass(frozen=True)
class DayCalendar:
    day: datetime.date
    kind: str  # open | closed | unknown
    expected: frozenset[str] | None
    source: str | None  # calendar | kyi_fallback | None
    reason: str | None  # why expected is None / why unknown


def _pairs(rids) -> set[tuple[str, int]]:
    return {(r[4:6], int(r[10:12])) for r in rids if len(r) == 12 and r.isdigit()}


def is_candidate(day: datetime.date, cache: dict) -> bool:
    if day.weekday() >= 5:
        return True
    idx = cache.get(INDEX_KEY) or {}
    return day.isoformat() in (idx.get("listed_dates") or [])


def judge(
    day: datetime.date,
    *,
    today: datetime.date,
    cache: dict,
    db_races: set[str],
    has_jrdb_files: bool,
    kyi_races: set[str] | None,
) -> DayCalendar:
    entry = cache.get(day.isoformat()) or {}
    listed = bool(entry.get("listed")) and not entry.get("error")
    if not (db_races or has_jrdb_files or listed):
        if not is_candidate(day, cache):
            return DayCalendar(day, "closed", None, None, "not_a_candidate_day")
        return DayCalendar(day, "unknown", None, None, "no_signal")
    if listed:
        venues = entry.get("venues") or {}
        cal = {(v, int(n)) for v, nums in venues.items() for n in nums}
        cancelled = {
            (v, int(n)) for v, nums in (entry.get("cancelled") or {}).items() for n in nums
        }
        if db_races and _pairs(db_races) == cal:
            keep = frozenset(r for r in db_races if (r[4:6], int(r[10:12])) not in cancelled)
            return DayCalendar(day, "open", keep, "calendar", None)
        if not db_races:
            return DayCalendar(day, "open", None, None, "races_not_in_db")
        return DayCalendar(day, "open", None, None, "calendar_mismatch")
    if day < today and db_races and kyi_races and set(kyi_races) == set(db_races):
        return DayCalendar(day, "open", frozenset(db_races), "kyi_fallback", None)
    return DayCalendar(day, "open", None, None, "calendar_unconfirmed")


def needs_fetch(day: datetime.date, *, now: datetime.datetime, cache: dict) -> bool:
    """Ask the official site about ``day``? From D−1 12:00 JST, for today and later only; an
    open answer is final, an incomplete one is asked again after 2 h."""

    local = now.astimezone(JST)
    if day < local.date():
        return False
    if local < datetime.datetime.combine(day - datetime.timedelta(days=1), datetime.time(12, 0),
                                         tzinfo=JST):
        return False
    entry = cache.get(day.isoformat())
    if not entry:
        return True
    if entry.get("listed") and not entry.get("error"):
        return False
    fetched = datetime.datetime.fromisoformat(entry["fetched_at"])
    return now - fetched >= RETRY_UNKNOWN


def record(cache: dict, day: datetime.date, answer: dict, *, now: datetime.datetime) -> None:
    """Store one ``jra-calendar`` answer (the per-day entry and the index span it saw)."""

    cache[day.isoformat()] = {
        "fetched_at": now.isoformat(),
        "listed": bool(answer.get("listed")),
        "venues": answer.get("venues") or {},
        "cancelled": answer.get("cancelled") or {},
        "error": answer.get("error"),
    }
    if answer.get("listed_dates") is not None:
        cache[INDEX_KEY] = {
            "fetched_at": now.isoformat(),
            "listed_dates": list(answer.get("listed_dates") or []),
            "covered_from": answer.get("covered_from"),
            "covered_to": answer.get("covered_to"),
        }


__all__ = ["DayCalendar", "INDEX_KEY", "is_candidate", "judge", "needs_fetch", "record"]
