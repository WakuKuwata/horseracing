"""Only the new observation boundaries; no connection, provider or live data use."""

import copy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "quote_observation_test_subject", Path(__file__).with_name("run.py")
)
Q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(Q)


def test_clock_window_never_calls_equality_crossing_or_post_disagreement_before_both():
    saved, current = "2026-11-08T03:00:00+00:00", "2026-11-08T03:05:00+00:00"
    begin, end = "2026-11-08T02:58:00+00:00", "2026-11-08T02:59:00+00:00"
    host_begin, host_end = "2026-11-08T02:57:59+00:00", "2026-11-08T02:59:01+00:00"
    before = Q.timing(saved, current, begin, end, host_begin, host_end)
    assert before["phase"] == "BEFORE_BOTH_POSTS"
    assert before["seconds_remaining_saved_at_close"] == 59
    assert before["seconds_remaining_current_at_close"] == 359
    equality = Q.timing(saved, current, begin, saved, host_begin, saved)
    assert equality["phase"] != "BEFORE_BOTH_POSTS"
    shifted = Q.timing(
        saved, "2026-11-08T02:58:30+00:00", begin, end, host_begin, host_end
    )
    assert shifted["phase"] == "WINDOW_CROSSES_AT_LEAST_ONE_POST"
    assert shifted["seconds_remaining_current_at_close"] < 0
    after = Q.timing(
        saved,
        current,
        "2026-11-08T03:06:00+00:00",
        "2026-11-08T03:06:01+00:00",
        "2026-11-08T03:05:59+00:00",
        "2026-11-08T03:06:02+00:00",
    )
    assert after["phase"] != "BEFORE_BOTH_POSTS"
    assert (
        after["minutes_remaining_saved"] < 0 and after["minutes_remaining_current"] < 0
    )
    unknown = Q.timing(saved, None, begin, end, host_begin, host_end)
    assert (
        unknown["phase"] == "UNKNOWN_POST_TIME"
        and unknown["minutes_remaining_current"] is None
    )


def test_count_metadata_keeps_empty_complete_overflow_and_partial_distinct():
    assert Q.pool_cap([], 649) == {
        "returned_rows": 0,
        "scoped_total": 0,
        "complete": True,
        "overflow": False,
    }
    complete = Q.pool_cap([{"scoped_total": 2}, {"scoped_total": 2}], 2)
    assert complete["complete"] and not complete["overflow"]
    overflow = Q.pool_cap([{"scoped_total": 3}, {"scoped_total": 3}], 2)
    assert (
        not overflow["complete"]
        and overflow["overflow"]
        and overflow["scoped_total"] == 3
    )
    partial = Q.pool_cap([{"scoped_total": 2}], 2)
    assert not partial["complete"] and not partial["overflow"]
    with pytest.raises(ValueError, match="inconsistent_scoped_total"):
        Q.pool_cap([{"scoped_total": 2}, {"scoped_total": 3}], 2)


def test_field_drift_is_reported_without_rewriting_saved_or_current_entries():
    saved = [
        {"horse_id": "h1", "horse_number": 1, "entry_status": "started"},
        {"horse_id": "h2", "horse_number": 2, "entry_status": "started"},
    ]
    changed = copy.deepcopy(saved)
    changed[1]["entry_status"] = "cancelled"
    original_saved, original_current = copy.deepcopy(saved), copy.deepcopy(changed)
    same = Q.field_comparison(saved, saved)
    assert (
        same["same_ID_number_status_multiset"]
        and same["same_started_ID_number_status_multiset"]
    )
    drift = Q.field_comparison(saved, changed)
    assert (
        not drift["same_ID_number_status_multiset"]
        and not drift["same_started_ID_number_status_multiset"]
    )
    assert drift["original_forecast_registration_selection_rewritten"] is False
    assert saved == original_saved and changed == original_current
    duplicate = Q.field_comparison(
        saved,
        saved + [{"horse_id": "h1", "horse_number": 3, "entry_status": "started"}],
    )
    assert duplicate["current_duplicate_horse_ID"]
