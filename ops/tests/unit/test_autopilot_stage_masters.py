"""180 T048: masters M1〜M3 (file date = delivery Thursday + 2; fetch only — tasks T049 note)."""

from __future__ import annotations

import datetime

from horseracing_ops.autopilot.stages import masters, masters_file_day

from .autopilot_fixtures import ctx, t

THU = datetime.date(2026, 11, 19)
FD = datetime.date(2026, 11, 21)


def test_file_day_is_the_saturday():
    assert masters_file_day(THU) == FD


def test_m1_m2_m3():
    assert masters(THU, {}, ctx(t(THU, 16, 29))).reason == "not_yet"
    v = masters(THU, {"KZA": True, "CZA": False}, ctx(t(THU, 16, 30)))
    assert v.day == FD and v.action.argv == ("jrdb_ops.sh", "fetch", FD.isoformat(), "--kinds",
                                             "KZA", "CZA")
    assert masters(THU, {"KZA": True, "CZA": True}, ctx(t(THU, 17))).state == "applied"


def test_not_published_until_file_day_noon_notifies():
    att = {f"{FD}/masters": {"outcome": "waiting", "reason_code": "not_published",
                             "last_at": t(FD, 11, 50).isoformat()}}
    v = masters(THU, {}, ctx(t(FD, 12), attempts=att))
    assert v.reason == "not_published" and v.notify
    v = masters(THU, {}, ctx(t(THU, 17), attempts={f"{FD}/masters": {
        "outcome": "waiting", "reason_code": "not_published",
        "last_at": t(THU, 16, 55).isoformat()}}))
    assert not v.notify
