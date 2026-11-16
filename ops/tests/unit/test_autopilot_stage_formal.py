"""180 T046: formal F1〜F6; the start equals ``files.sed_edition``'s formal boundary."""

from __future__ import annotations

import datetime

import pytest
from horseracing_scrape.jrdb.files import sed_edition

from horseracing_ops.autopilot import JST
from horseracing_ops.autopilot.stages import formal, formal_from

from .autopilot_fixtures import SAT, ctx, dc, ev, fv, races, t

R = races(SAT, 2)
ALL = set(R)
A = min(ALL)
FETCH = ("jrdb_ops.sh", "fetch", SAT.isoformat(), "--kinds", "SED", "SRB")
WRITE = ("jrdb_ops.sh", "results", SAT.isoformat(), "--profile", "current")


@pytest.mark.parametrize(
    "day",
    [datetime.date(2026, 11, 21), datetime.date(2026, 11, 22), datetime.date(2026, 11, 23)],
)  # Saturday, Sunday, a Monday holiday
def test_formal_from_matches_the_edition_rule(day):
    start = formal_from(day)
    assert start.astimezone(JST).weekday() == 3 and start.hour == 16
    assert sed_edition(day, start) == "formal"
    assert sed_edition(day, start - datetime.timedelta(seconds=1)) == "sokuho"


def test_f1_not_before_thursday_1600():
    thu = formal_from(SAT)
    v = formal(ev(SAT, R), dc(SAT, ALL), ctx(thu - datetime.timedelta(minutes=1)))
    assert v.reason == "not_yet"  # 11:30 publication is NOT fetched before 16:00


def test_f2_held():
    e = ev(SAT, R, files={"SRB": [fv("SRB", "held", edition="formal")]})
    v = formal(e, dc(SAT, ALL), ctx(formal_from(SAT)))
    assert (v.state, v.reason) == ("blocked", "held_present")


def test_f4_fetch_then_f6_write():
    assert formal(ev(SAT, R), dc(SAT, ALL), ctx(formal_from(SAT))).action.argv == FETCH
    e = ev(SAT, R, files={"SED": [fv("SED", "fetched", edition="formal",
                                     fetched_at=formal_from(SAT))]})
    assert formal(e, dc(SAT, ALL), ctx(formal_from(SAT))).action.argv == WRITE


def test_f5_pending_over_24h_blocks():
    at = formal_from(SAT)
    latest = fv("SED", "partially_applied", applied=ALL - {A}, pending={A}, edition="formal",
                fetched_at=at)
    e = ev(SAT, R, files={"SED": [latest]})
    assert formal(e, dc(SAT, ALL), ctx(at + datetime.timedelta(hours=2))).action.argv == WRITE
    v = formal(e, dc(SAT, ALL), ctx(at + datetime.timedelta(hours=25)))
    assert (v.state, v.reason) == ("blocked", "awaiting_official_results") and v.notify


def test_f3_applied_and_recheck_for_seven_days():
    at = formal_from(SAT)
    cur = fv("SED", "applied", applied=ALL, edition="formal", fetched_at=at)
    e = ev(SAT, R, files={"SED": [cur]})
    v = formal(e, dc(SAT, ALL), ctx(at + datetime.timedelta(hours=4)))
    assert v.state == "applied" and v.action.recheck
    assert formal(e, dc(SAT, ALL), ctx(at + datetime.timedelta(days=8))).action is None


def test_unknown_expected_set():
    v = formal(ev(SAT, R), dc(SAT, None, reason="calendar_unconfirmed"), ctx(t(SAT, 17, plus=5)))
    assert v.state == "unknown"
