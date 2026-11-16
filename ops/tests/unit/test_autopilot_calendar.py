"""180 T022: day kinds, expected race sets and the calendar cache (research D3)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot import calendar as cal

from .autopilot_fixtures import SAT, t

MON = datetime.date(2026, 11, 23)
TUE = datetime.date(2026, 11, 24)
R1, R2 = f"{SAT.year}05050101", f"{SAT.year}05050102"


def _cache(day, venues, *, listed=True, error=None, cancelled=None, listed_dates=None):
    return {
        day.isoformat(): {"fetched_at": t(day, 12, plus=-1).isoformat(), "listed": listed,
                          "venues": venues, "cancelled": cancelled or {}, "error": error},
        cal.INDEX_KEY: {"listed_dates": listed_dates or [day.isoformat()]},
    }


def test_calendar_matching_the_db_confirms_the_set_and_drops_cancelled_races():
    c = _cache(SAT, {"05": [1, 2]}, cancelled={"05": [2]})
    d = cal.judge(SAT, today=SAT, cache=c, db_races={R1, R2}, has_jrdb_files=True, kyi_races=None)
    assert d.kind == "open" and d.expected == {R1} and d.source == "calendar"


def test_mismatch_and_races_not_in_db_leave_the_set_unknown():
    c = _cache(SAT, {"05": [1, 2, 3]})
    d = cal.judge(SAT, today=SAT, cache=c, db_races={R1, R2}, has_jrdb_files=True, kyi_races=None)
    assert d.expected is None and d.reason == "calendar_mismatch"
    d = cal.judge(SAT, today=SAT, cache=c, db_races=set(), has_jrdb_files=False, kyi_races=None)
    assert d.kind == "open" and d.reason == "races_not_in_db"


def test_db_races_without_the_index_are_open_but_unconfirmed():
    d = cal.judge(SAT, today=SAT, cache={}, db_races={R1}, has_jrdb_files=True, kyi_races={R1})
    assert d.kind == "open" and d.expected is None and d.reason == "calendar_unconfirmed"


def test_past_day_kyi_fallback():
    d = cal.judge(SAT, today=SAT + datetime.timedelta(days=3), cache={}, db_races={R1, R2},
                  has_jrdb_files=True, kyi_races={R1, R2})
    assert d.expected == {R1, R2} and d.source == "kyi_fallback"
    d = cal.judge(SAT, today=SAT + datetime.timedelta(days=3), cache={}, db_races={R1, R2},
                  has_jrdb_files=True, kyi_races={R1})
    assert d.expected is None


def test_candidates_weekends_and_listed_days():
    assert cal.judge(SAT, today=SAT, cache={}, db_races=set(), has_jrdb_files=False,
                     kyi_races=None).kind == "unknown"  # a Saturday without a signal
    d = cal.judge(TUE, today=TUE, cache={}, db_races=set(), has_jrdb_files=False, kyi_races=None)
    assert d.kind == "closed" and d.reason == "not_a_candidate_day"
    listed_mon = {cal.INDEX_KEY: {"listed_dates": [MON.isoformat()]}}
    assert cal.is_candidate(MON, listed_mon) and not cal.is_candidate(MON, {})


def test_needs_fetch_from_the_day_before_noon_and_retry_after_two_hours():
    assert not cal.needs_fetch(SAT, now=t(SAT, 11, 59, plus=-1), cache={})
    assert cal.needs_fetch(SAT, now=t(SAT, 12, plus=-1), cache={})
    assert not cal.needs_fetch(SAT, now=t(SAT, 9, plus=1), cache={})  # past day
    ok = _cache(SAT, {"05": [1]})
    assert not cal.needs_fetch(SAT, now=t(SAT, 9), cache=ok)  # open is final
    bad = _cache(SAT, {}, error="venue 08: ValueError")
    assert not cal.needs_fetch(SAT, now=t(SAT, 13, plus=-1), cache=bad)
    assert cal.needs_fetch(SAT, now=t(SAT, 14, plus=-1), cache=bad)


def test_record_keeps_the_answer_and_the_index_span():
    cache: dict = {}
    cal.record(cache, SAT, {"listed": True, "venues": {"05": [1]}, "listed_dates": ["2026-11-21"],
                            "covered_from": "2026-11-21", "covered_to": "2026-11-22"},
               now=t(SAT, 15, plus=-1))
    assert cache["2026-11-21"]["venues"] == {"05": [1]}
    assert cache[cal.INDEX_KEY]["covered_to"] == "2026-11-22"
