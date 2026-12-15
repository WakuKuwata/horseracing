"""Contract-only invented calendar cells; never saved as actual official evidence."""

from __future__ import annotations

import copy
import datetime as dt

import pytest

from scripts.source_exclusive180 import calendar as C


def calendar():
    first, last = dt.date(2026, 11, 1), dt.date(2026, 12, 31)
    # Invented fixed schedule: weekdays, including a Monday, test actual metadata use.
    schedule = {
        "2026-11-14": ["03", "05", "08"],
        "2026-11-15": ["03", "05", "08"],
        "2026-11-21": ["05", "08"],
        "2026-11-22": ["05", "08"],
        "2026-11-23": ["05", "08"],
        "2026-12-28": ["06"],
    }
    cells = []
    for i in range((last - first).days + 1):
        day = (first + dt.timedelta(days=i)).isoformat()
        venues = schedule.get(day, [])
        cells.append(
            {
                "day": day,
                "venues": venues,
                "state": "scheduled" if venues else "closed",
                "raw_sha256": "a" * 64,
                "evidence_ref": f"invented page 1 cell {day}",
            }
        )
    value = {
        "status": "OFFICIAL_CALENDAR_VERIFIED",
        "source": "jra_official",
        "source_contract_version": C.VERSION,
        "source_contract_sha": C.CONTRACT_SHA,
        "coverage_from": first.isoformat(),
        "coverage_through": last.isoformat(),
        "venues_by_day": schedule,
        "raw_files": [
            {
                "path": "/invented/official-calendar.pdf",
                "sha256": "a" * 64,
                "source": "jra_official",
                "source_url": "https://www.jra.go.jp/keiba/calendar/schedule26_vertical.pdf",
                "http_status": 200,
            }
        ],
        "calendar_day_proof": {
            "status": "COMPLETE",
            "basis": "OFFICIAL_SOURCE_CELLS",
            "unknown_days": [],
            "days": cells,
        },
    }
    return seal(value)


def seal(value):
    value["receipt_sha"] = C.digest(
        {k: v for k, v in value.items() if k != "receipt_sha"}
    )
    return value


def test_structural_full_calendar_and_pinned_original_callback_are_separate():
    value = calendar()
    before = copy.deepcopy(value)
    visited = []
    assert (
        C.validate_official_calendar_receipt(
            value,
            expected_receipt_sha=value["receipt_sha"],
            raw_verify=lambda r: visited.append(r["sha256"]) or True,
        )
        is value
    )
    assert value == before and visited == ["a" * 64]


def test_required_dates_only_use_explicit_source_cells_and_no_fabricated_weekdays():
    value = calendar()
    assert C.required_history_days("2026-11-08", "2026-11-20", value) == (
        dt.date(2026, 11, 14),
        dt.date(2026, 11, 15),
    )
    assert C.required_history_days("2026-11-15", "2026-11-21", value) == (
        dt.date(2026, 11, 21),
    )
    assert C.required_history_days("2026-11-22", "2026-11-23", value) == (
        dt.date(2026, 11, 23),
    )
    assert C.required_history_days("2026-12-27", "2026-12-31", value) == (
        dt.date(2026, 12, 28),
    )
    assert C.required_history_days("2026-11-15", "2026-11-15", value) == ()


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown",
        "missing_cell",
        "duplicate_cell",
        "wrong_venue",
        "outside",
        "source",
        "raw_sha",
        "raw_403",
        "no_anchor",
        "weekday_inference",
        "invalid_venue",
        "nonobject",
        "unhashed",
    ],
)
def test_ambiguous_or_unverified_calendar_refuses(mutation):
    value = calendar()
    if mutation == "unknown":
        value["calendar_day_proof"]["unknown_days"] = ["2026-11-20"]
    elif mutation == "missing_cell":
        value["calendar_day_proof"]["days"].pop()
    elif mutation == "duplicate_cell":
        value["calendar_day_proof"]["days"].append(
            value["calendar_day_proof"]["days"][0]
        )
    elif mutation == "wrong_venue":
        value["venues_by_day"]["2026-11-14"] = ["05"]
    elif mutation == "outside":
        value["venues_by_day"]["2027-01-01"] = ["05"]
    elif mutation == "source":
        value["raw_files"][0]["source"] = "netkeiba"
    elif mutation == "raw_sha":
        value["raw_files"][0]["sha256"] = "unverified"
    elif mutation == "raw_403":
        value["raw_files"][0]["http_status"] = 403
    elif mutation == "no_anchor":
        value["calendar_day_proof"]["days"][0]["raw_sha256"] = "b" * 64
    elif mutation == "weekday_inference":
        value["calendar_day_proof"]["basis"] = "WEEKENDS_ONLY"
    elif mutation == "invalid_venue":
        value["calendar_day_proof"]["days"][0]["venues"] = [{}]
    elif mutation == "nonobject":
        value = []
    else:
        value["venues_by_day"]["2026-11-14"] = ["05"]
    if mutation not in ("nonobject", "unhashed"):
        seal(value)
    with pytest.raises(C.CalendarNotReady):
        C.validate_official_calendar_receipt(value)


def test_external_pin_and_original_bytes_must_match():
    value = calendar()
    with pytest.raises(C.CalendarNotReady, match="CALENDAR_EXTERNAL_PIN_DIFFERS"):
        C.validate_official_calendar_receipt(value, expected_receipt_sha="f" * 64)
    with pytest.raises(C.CalendarNotReady, match="CALENDAR_ORIGINAL_BYTES_CHANGED"):
        C.validate_official_calendar_receipt(value, raw_verify=lambda r: False)


@pytest.mark.parametrize(
    "base,end",
    [
        ("2026-10-29", "2026-11-02"),
        ("2026-12-31", "2027-01-01"),
        ("2026-11-22", "2026-11-21"),
    ],
)
def test_history_window_requires_full_calendar_coverage(base, end):
    with pytest.raises(C.CalendarNotReady):
        C.required_history_days(base, end, calendar())


def test_capture_not_ready_is_rejected_without_network_db_or_fit(monkeypatch):
    value = {"status": "OFFICIAL_CALENDAR_NOT_READY", "reason": "HTTP_403"}

    def forbidden(*a, **k):
        pytest.fail("pure helper attempted IO")

    monkeypatch.setattr("builtins.open", forbidden)
    with pytest.raises(C.CalendarNotReady, match="OFFICIAL_CALENDAR_NOT_VERIFIED"):
        C.validate_official_calendar_receipt(value)
