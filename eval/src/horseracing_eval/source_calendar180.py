"""Pure checks for pinned official calendar evidence; no calendar is inferred.

This module does not fetch, parse an unobserved PDF layout, or read files. The
loader verifies the JSON file's SHA before decoding it. An optional raw_verify
callback can additionally verify each original's bytes. A declared full interval
must enumerate every calendar day, including explicit closed cells from the
source; policy dates and weekdays never fill gaps.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import PurePath
from urllib.parse import urlsplit

from horseracing_eval.source_exclusive180 import CONTRACT_SHA, VERSION, digest

SHA = re.compile(r"[a-f0-9]{64}")
VENUES = {f"{n:02d}" for n in range(1, 11)}


class CalendarNotReady(ValueError):
    """Fixed reason only; an absent original remains unavailable."""


def require(value, reason):
    if not value:
        raise CalendarNotReady(reason)


def _date(value):
    try:
        result = value if type(value) is dt.date else dt.date.fromisoformat(value)
        require(type(result) is dt.date, "CALENDAR_DATE_INVALID")
        return result
    except (ValueError, TypeError):
        raise CalendarNotReady("CALENDAR_DATE_INVALID") from None


def _venues(values):
    require(
        isinstance(values, list)
        and all(isinstance(value, str) for value in values)
        and values == sorted(set(values))
        and set(values) <= VENUES,
        "CALENDAR_VENUES_INVALID",
    )
    return values


def validate_official_calendar_receipt(calendar, *, expected_receipt_sha=None, raw_verify=None):
    """Validate structural/semantic evidence; optional raw_verify receives one raw dict.

    File-SHA verification belongs to the caller because JSON formatting is not a
    semantic digest. With raw_verify=None this checks metadata, not original
    filesystem bytes. A runtime loader must pin the entire receipt file and verify
    its originals before it is approved/embedded into a deployment.
    """
    require(isinstance(calendar, dict), "CALENDAR_RECEIPT_NOT_OBJECT")
    require(
        calendar.get("status") == "OFFICIAL_CALENDAR_VERIFIED"
        and calendar.get("source") == "jra_official"
        and calendar.get("source_contract_version") == VERSION
        and calendar.get("source_contract_sha") == CONTRACT_SHA,
        "OFFICIAL_CALENDAR_NOT_VERIFIED",
    )
    try:
        actual = digest({k: v for k, v in calendar.items() if k != "receipt_sha"})
    except (ValueError, TypeError):
        raise CalendarNotReady("CALENDAR_RECEIPT_INVALID") from None
    require(
        SHA.fullmatch(str(calendar.get("receipt_sha"))) is not None
        and calendar["receipt_sha"] == actual,
        "CALENDAR_RECEIPT_CHANGED",
    )
    if expected_receipt_sha is not None:
        require(
            SHA.fullmatch(str(expected_receipt_sha)) is not None and actual == expected_receipt_sha,
            "CALENDAR_EXTERNAL_PIN_DIFFERS",
        )
    first, last = (
        _date(calendar.get("coverage_from")),
        _date(calendar.get("coverage_through")),
    )
    require(first <= last, "CALENDAR_COVERAGE_INVALID")
    require((last - first).days <= 366 * 2, "CALENDAR_COVERAGE_TOO_LARGE")
    dates = {first + dt.timedelta(days=n) for n in range((last - first).days + 1)}
    raw = calendar.get("raw_files")
    require(isinstance(raw, list) and raw, "CALENDAR_ORIGINALS_REQUIRED")
    raw_keys, raw_shas = set(), set()
    for original in raw:
        require(isinstance(original, dict), "CALENDAR_ORIGINAL_INVALID")
        path = original.get("path")
        require(
            isinstance(path, str)
            and PurePath(path).is_absolute()
            and ".." not in PurePath(path).parts
            and original.get("source") == "jra_official"
            and SHA.fullmatch(str(original.get("sha256"))) is not None,
            "CALENDAR_ORIGINAL_SOURCE_OR_SHA_INVALID",
        )
        key = (path, original["sha256"])
        require(key not in raw_keys, "CALENDAR_ORIGINAL_DUPLICATED")
        raw_keys.add(key)
        raw_shas.add(original["sha256"])
        # Actual failed HTTP bodies must never qualify as calendar originals.
        if "http_status" in original:
            require(original["http_status"] == 200, "CALENDAR_ORIGINAL_HTTP_NOT_SUCCESS")
        if "source_url" in original:
            try:
                url = urlsplit(original["source_url"])
                require(
                    url.scheme == "https"
                    and url.hostname in {"jra.go.jp", "www.jra.go.jp"}
                    and not url.username
                    and not url.password
                    and url.port in (None, 443),
                    "CALENDAR_ORIGINAL_ORIGIN_INVALID",
                )
            except (TypeError, ValueError):
                raise CalendarNotReady("CALENDAR_ORIGINAL_ORIGIN_INVALID") from None
        if raw_verify is not None:
            require(
                callable(raw_verify) and raw_verify(original) is True,
                "CALENDAR_ORIGINAL_BYTES_CHANGED",
            )
    declared = calendar.get("venues_by_day")
    require(isinstance(declared, dict), "CALENDAR_SCHEDULE_REQUIRED")
    schedule = {}
    for day, venues in declared.items():
        parsed = _date(day)
        require(
            day == parsed.isoformat() and parsed in dates,
            "CALENDAR_SCHEDULE_OUTSIDE_COVERAGE",
        )
        _venues(venues)
        require(venues, "CALENDAR_EMPTY_SCHEDULED_DAY")
        schedule[parsed] = venues
    proof = calendar.get("calendar_day_proof")
    require(
        isinstance(proof, dict)
        and proof.get("status") == "COMPLETE"
        and proof.get("basis") == "OFFICIAL_SOURCE_CELLS"
        and proof.get("unknown_days") == [],
        "CALENDAR_COMPLETE_DAY_PROOF_REQUIRED",
    )
    cells = proof.get("days")
    require(isinstance(cells, list), "CALENDAR_COMPLETE_DAY_PROOF_REQUIRED")
    seen = {}
    for cell in cells:
        require(isinstance(cell, dict), "CALENDAR_DAY_CELL_INVALID")
        day = _date(cell.get("day"))
        venues = _venues(cell.get("venues"))
        require(day not in seen and day in dates, "CALENDAR_DAY_CELL_DUPLICATED_OR_OUTSIDE")
        require(
            isinstance(cell.get("raw_sha256"), str)
            and cell["raw_sha256"] in raw_shas
            and isinstance(cell.get("evidence_ref"), str)
            and bool(cell["evidence_ref"].strip()),
            "CALENDAR_DAY_SOURCE_ANCHOR_REQUIRED",
        )
        require(
            cell.get("state") == ("scheduled" if venues else "closed"),
            "CALENDAR_DAY_STATE_INVALID",
        )
        require(venues == schedule.get(day, []), "CALENDAR_SCHEDULE_CELL_DIFFERS")
        seen[day] = venues
    require(
        set(seen) == dates and len(cells) == len(dates),
        "CALENDAR_ALL_DAYS_NOT_EXPLAINED",
    )
    return calendar


def required_history_days(base_through, through, calendar):
    """Return scheduled dates in (base_through, through], refusing uncovered gaps."""
    validate_official_calendar_receipt(calendar)
    base, end = _date(base_through), _date(through)
    require(base <= end, "CALENDAR_HISTORY_INTERVAL_REVERSED")
    if base == end:
        return ()
    require(
        _date(calendar["coverage_from"]) <= base + dt.timedelta(days=1)
        and _date(calendar["coverage_through"]) >= end,
        "CALENDAR_HISTORY_INTERVAL_NOT_COVERED",
    )
    return tuple(
        sorted(_date(day) for day in calendar["venues_by_day"] if base < _date(day) <= end)
    )
