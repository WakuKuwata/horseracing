"""Candidate exports enforce release time without mixing versions of a race."""

import datetime as dt
import hashlib

from scripts.jrdb_archive200 import candidate_layout, candidates
from scripts.jrdb_archive200.candidate_sources import Member

DAY = dt.date(2024, 1, 5)


def row(kind, number, **values):
    data = bytearray(b" " * (candidate_layout.LAYOUTS[kind].record_length - 2))
    data[:10] = f"05241101{number:02}".encode()
    if kind in {"KYI", "SED"}:
        data[10:18] = f"21{number:06}".encode()
    if kind == "SED":
        data[18:26] = b"20240105"
    fields = {f.name: f for f in candidate_layout.FIELDS[kind]}
    for name, value in values.items():
        field = fields[name]
        data[field.slice] = value.encode().ljust(field.length, b" ")
    return bytes(data) + b"\r\n"


def put(db, kind, name, variant, time, *rows):
    raw = b"".join(rows)
    candidates.ingest(
        db,
        Member(
            kind, DAY, raw, name, variant, time, time, hashlib.sha256(raw).hexdigest()
        ),
    )


def test_past_prices_and_morning_codes_are_separate(tmp_path):
    db = candidates.connect(tmp_path / "candidate", writable=True)
    put(db, "SED", "archive", "legacy", None, row("SED", 1, odds10_place="2.4"))
    put(
        db,
        "SED",
        "formal",
        "daily",
        "2024-01-11T17:00:00+09:00",
        row("SED", 1, odds10_place="2.5"),
    )
    put(
        db,
        "KYI",
        "am",
        "morning",
        "2024-01-05T08:00:00+09:00",
        row("KYI", 1, hoof_code="03", body_type=" 0", prediction_marks=" 1"),
    )
    target = dt.datetime.fromisoformat("2024-01-05T10:00:00+09:00")
    assert candidates.frame(db, "SED", DAY, DAY, target).empty
    assert candidates.frame(db, "SED", DAY, DAY).odds10_place.tolist() == [2.4]
    later = dt.datetime.fromisoformat("2024-01-12T10:00:00+09:00")
    assert candidates.frame(db, "SED", DAY, DAY, later).odds10_place.tolist() == [2.5]
    expected = candidates.frame(db, "KYI", DAY, DAY, target).iloc[0]
    assert expected.hoof_code == "03"
    assert expected.body_type == " 0" + " " * 22
    assert expected.prediction_marks == " 1" + " " * 5


def test_tyb_as_of_is_race_scoped_and_binds_kyi_horse(tmp_path):
    db = candidates.connect(tmp_path / "candidate", writable=True)
    put(
        db,
        "KYI",
        "am",
        "morning",
        "2024-01-05T08:00:00+09:00",
        row("KYI", 1),
        row("KYI", 2),
    )
    put(
        db,
        "TYB",
        "first",
        "intraday",
        "2024-01-05T13:49:00+09:00",
        row("TYB", 1, post_time="1400", gear_change="0"),
        row("TYB", 2, post_time="1400", gear_change="1"),
    )
    put(
        db,
        "TYB",
        "second",
        "intraday",
        "2024-01-05T13:54:00+09:00",
        row("TYB", 1, post_time="1400", gear_change="2"),
        row("TYB", 2, post_time="1400", gear_change="0"),
    )
    put(
        db,
        "TYB",
        "late",
        "intraday",
        "2024-01-05T14:01:00+09:00",
        row("TYB", 1, post_time="1400", gear_change="1"),
    )
    put(
        db,
        "TYB",
        "final",
        "daily",
        "2024-01-05T17:00:00+09:00",
        row("TYB", 1, post_time="1400", gear_change="1"),
    )
    frame = candidates.frame(
        db, "TYB", DAY, DAY, dt.datetime.fromisoformat("2024-01-05T13:51:00+09:00")
    )
    assert frame.source_id.tolist() == ["first", "first"]
    assert frame.horse_id.tolist() == ["2021000001", "2021000002"]
    assert frame.gear_change.tolist() == [0, 1]
    later = dt.datetime.fromisoformat("2024-01-05T18:00:00+09:00")
    assert candidates.frame(db, "TYB", DAY, DAY, later).source_id.tolist() == [
        "second",
        "second",
    ]
    assert candidates.frame(db, "TYB", DAY, DAY, later, materialized=True).empty
    assert candidates.frame(db, "TYB", DAY, DAY).source_id.tolist() == ["final"]
