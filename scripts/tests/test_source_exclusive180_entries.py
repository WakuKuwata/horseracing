"""Synthetic raw files and SQLite only; no member HTTP or user database access."""

from __future__ import annotations

from dataclasses import replace
import datetime as dt
import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import Session

from horseracing_db.models.core import Horse, Jockey, Race, RaceHorse, Trainer
from horseracing_db.models.provenance import (
    RaceFieldProvenance,
    RaceHorseFieldProvenance,
)
from horseracing_scrape.jrdb.layout import layout_for
from scripts.source_exclusive180 import entries as E

DAY = dt.date(2026, 11, 21)
NOW = dt.datetime(2026, 11, 20, 20, tzinfo=E.JST)
RID = "202605050101"
HID = "2023100001"
ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / "config/source-exclusive180.json").read_bytes())


def record(kind, values):
    layout = layout_for(kind)
    raw = bytearray(b" " * layout.data_length)
    fields = {f.name: f for f in layout.fields}
    for key, value in values.items():
        f = fields[key]
        if value is None:
            continue
        if f.codec == "yyyymmdd":
            text = value.strftime("%Y%m%d")
        elif f.codec == "hhmm":
            text = value.strftime("%H%M")
        elif f.codec == "flag":
            text = "1" if value else "0"
        elif f.type in {"9", "Z"} and f.codec != "code":
            text = str(int(value * f.scale)).zfill(f.length)
        else:
            text = str(value)
        raw[f.slice] = text.encode("cp932").ljust(f.length, b" ")
    return bytes(raw) + b"\r\n"


@pytest.fixture
def bundle(tmp_path):
    key = dict(venue="05", yy=26, kai=5, day_hex="1", r=1)
    raw = {
        "BAC": record(
            "BAC",
            {
                **key,
                "race_date": DAY,
                "post_time": dt.time(10),
                "head_count": 2,
                "race_name": "合成試験",
                "distance": 1600,
                "track_code": 1,
            },
        ),
        "KYI": b"".join(
            record(
                "KYI",
                {
                    **key,
                    "horse_number": n,
                    "blood_reg_no": f"2310000{n}",
                    "horse_name": f"合成馬{n}",
                    "jockey_code": "00123",
                    "trainer_code": "00456",
                    "jockey_name": "合成騎手",
                    "trainer_name": "合成調教師",
                    "frame": 1,
                    "carried_weight": 55,
                    "cancelled": False,
                    "sex_code": 1,
                },
            )
            for n in (1, 2)
        ),
        "UKC": b"".join(
            record(
                "UKC",
                {
                    "blood_reg_no": f"2310000{n}",
                    "horse_name": f"合成馬{n}",
                    "birth_date": dt.date(2023, 4, 1),
                    "sex_code": 1,
                    "sire_name": "合成父",
                    "sire_line_code": "1104",
                    "damsire_line_code": "1102",
                    "data_date": DAY,
                },
            )
            for n in (1, 2)
        ),
    }
    files = {}
    for kind, value in raw.items():
        files[kind] = tmp_path / f"{kind}261121.txt"
        files[kind].write_bytes(value)
    return E.decode_native_entries(
        files=files,
        approved_shas={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
        day=DAY,
    )


@pytest.fixture
def session():
    engine = create_engine("sqlite://")

    # Preserve production constraints; synthetic SQLite lacks the PostgreSQL ~ operator.
    @event.listens_for(engine, "connect")
    def setup(dbapi, _):
        dbapi.create_function("regexp", 2, lambda pattern, value: True)
        dbapi.create_function("now", 0, lambda: "2026-11-20 20:00:00")
        dbapi.execute("PRAGMA foreign_keys=ON")

    tables = [
        Race,
        Horse,
        Jockey,
        Trainer,
        RaceHorse,
        RaceFieldProvenance,
        RaceHorseFieldProvenance,
    ]
    with engine.begin() as con:
        con.exec_driver_sql(
            "CREATE TABLE ingestion_jobs (ingestion_job_id TEXT PRIMARY KEY)"
        )
        for model in tables:
            from sqlalchemy.schema import CreateTable

            sql = str(CreateTable(model.__table__).compile(engine)).replace(
                "race_id ~ '^[0-9]{12}$'", "race_id REGEXP '^[0-9]{12}$'"
            )
            con.exec_driver_sql(sql)
        for name in E.GUARD_TABLES:
            con.exec_driver_sql(f"CREATE TABLE {name} (race_id TEXT)")

    @event.listens_for(engine, "before_cursor_execute")
    def forbidden(_conn, _cursor, statement, _params, _context, _many):
        assert "id_mappings" not in statement.lower(), "legacy ID map accessed"

    with Session(engine) as value:
        yield value
    engine.dispose()


def write(session, bundle, **extra):
    return E.write_native_entries(
        session,
        bundle,
        policy=POLICY,
        day=DAY,
        write_profile="current",
        observed_at=NOW,
        now=NOW,
        **extra,
    )


def test_native_create_without_alias_vocabulary_or_network(
    session, bundle, monkeypatch
):
    from horseracing_scrape.jra import alias
    from horseracing_scrape.jrdb import upsert_jrdb, vocab

    def forbidden(*args, **kwargs):
        pytest.fail("forbidden dependency")

    monkeypatch.setattr(alias, "resolve_horses", forbidden)
    monkeypatch.setattr(alias, "resolve_person", forbidden)
    monkeypatch.setattr(upsert_jrdb, "load_person_map", forbidden)
    monkeypatch.setattr(upsert_jrdb, "bloodline_for", forbidden)
    for name in dir(vocab):
        if name.startswith(("load_", "translate_")):
            monkeypatch.setattr(vocab, name, forbidden)
    monkeypatch.setattr(vocab, "translator_or_none", forbidden)
    monkeypatch.setattr(vocab, "Translator", forbidden)
    import socket

    monkeypatch.setattr(socket, "create_connection", forbidden)
    receipt = write(session, bundle)
    assert receipt["status"] == "STAGED" and receipt["entries"] == 2
    assert receipt["requests_sent"] == 0 and not receipt["legacy_mapping_dependency"]
    rh = session.get(RaceHorse, (RID, HID))
    assert rh.jockey_id == "jrdb:jockey:00123" and rh.trainer_id == "jrdb:trainer:00456"
    assert rh.running_style is None
    assert session.get(Horse, HID).sire_line == "1104"
    assert receipt["native_rows"][0]["sire_line"] == "1104"
    from horseracing_live.source_exclusive180 import JRDB_COLUMNS

    assert set(JRDB_COLUMNS).issubset(receipt["native_rows"][0])
    assert not receipt["historical_point_in_time_proven"]


def test_existing_horse_is_only_canonical_fk_and_not_feature_source(session, bundle):
    session.add(
        Horse(
            horse_id=HID,
            horse_name="過去名",
            data_source="netkeiba",
            sire_line="旧分類",
        )
    )
    session.commit()
    receipt = write(session, bundle)
    assert session.get(Horse, HID).sire_line == "旧分類"
    assert session.get(Horse, HID).horse_name == "過去名"
    assert receipt["native_rows"][0]["sire_line"] == "1104"


def test_exact_native_whole_field_can_update_and_cancellation_is_not_undone(
    session, bundle
):
    write(session, bundle)
    session.get(RaceHorse, (RID, HID)).entry_status = "cancelled"
    session.commit()
    receipt = write(session, bundle)
    assert receipt["entries"] == 2
    assert session.get(RaceHorse, (RID, HID)).entry_status == "cancelled"
    assert session.scalar(select(func.count()).select_from(RaceHorse)) == 2


@pytest.mark.parametrize("table", E.GUARD_TABLES)
def test_fixed_judgements_and_results_refuse_all_writes(session, bundle, table):
    from sqlalchemy import text

    session.execute(text(f"INSERT INTO {table} (race_id) VALUES (:r)"), {"r": RID})
    session.commit()
    with pytest.raises(E.EntryNotReady, match="FIXED_DECISION_OR_RESULT_EXISTS"):
        write(session, bundle)
    assert session.scalar(select(func.count()).select_from(Race)) == 0


@pytest.mark.parametrize(
    "change,reason",
    [
        ("legacy_id", "EXISTING_WHOLE_FIELD_CONFLICT"),
        ("legacy_person", "EXISTING_PERSON_CROSSWALK_REQUIRED"),
        ("source", "EXISTING_NATIVE_RACE_PROOF_REQUIRED"),
        ("partial", "EXISTING_WHOLE_FIELD_CONFLICT"),
        ("legacy_style", "EXISTING_LEGACY_STYLE_REFUSED"),
    ],
)
def test_existing_legacy_or_partial_field_is_never_rekeyed(
    session, bundle, change, reason
):
    write(session, bundle)
    rh = session.get(RaceHorse, (RID, HID))
    if change == "legacy_id":
        session.delete(rh)
        session.flush()
        session.add(Horse(horse_id="nk:123", data_source="netkeiba"))
        session.flush()
        session.add(RaceHorse(race_id=RID, horse_id="nk:123", horse_number=1))
    elif change == "legacy_person":
        session.add(Jockey(jockey_id="01234"))
        session.flush()
        rh.jockey_id = "01234"
    elif change == "source":
        session.get(RaceFieldProvenance, (RID, "race_static")).source = "netkeiba"
    elif change == "partial":
        session.delete(rh)
    elif change == "legacy_style":
        rh.running_style = "逃げ"
    session.commit()
    with pytest.raises(E.EntryNotReady, match=reason):
        write(session, bundle)
    assert not session.new and not session.dirty


@pytest.mark.parametrize(
    "alter,reason",
    [
        ("sha", "APPROVED_SHA_MISMATCH"),
        ("profile", "CANONICAL_DECODE_REQUIRED"),
        ("filename", "RAW_KIND_OR_DAY_MISMATCH"),
    ],
)
def test_approved_bytes_profile_and_day_are_revalidated(session, bundle, alter, reason):
    if alter == "profile":
        bundle = replace(bundle, profile="current")
    else:
        item = bundle.files[0]
        item = (
            replace(item, raw=item.raw + b"x")
            if alter == "sha"
            else replace(item, name="BAC261120.txt")
        )
        bundle = replace(bundle, files=(item, *bundle.files[1:]))
    with pytest.raises(E.EntryNotReady, match=reason):
        write(session, bundle)
    assert session.scalar(select(func.count()).select_from(Race)) == 0


@pytest.mark.parametrize(
    "now,reason",
    [
        (dt.datetime(2026, 11, 22, 8, tzinfo=E.JST), "PAST_DAY_REFUSED"),
        (dt.datetime(2026, 11, 21, 10, tzinfo=E.JST), "RACE_ALREADY_STARTED"),
    ],
)
def test_past_or_started_races_refuse_before_writes(session, bundle, now, reason):
    with pytest.raises(E.EntryNotReady, match=reason):
        E.write_native_entries(
            session,
            bundle,
            policy=POLICY,
            day=DAY,
            write_profile="current",
            observed_at=NOW,
            now=now,
        )
    assert session.scalar(select(func.count()).select_from(Race)) == 0


def test_invalid_policy_and_dirty_session_refuse(session, bundle):
    bad = {**POLICY, "netkeiba_enabled": True}
    with pytest.raises(E.EntryNotReady, match="SOURCE_POLICY_NOT_EXCLUSIVE"):
        E.write_native_entries(
            session,
            bundle,
            policy=bad,
            day=DAY,
            write_profile="current",
            observed_at=NOW,
            now=NOW,
        )
    session.add(Horse(horse_id="2023100009"))
    with pytest.raises(E.EntryNotReady, match="CLEAN_SESSION_REQUIRED"):
        write(session, bundle)


def test_today_before_post_is_allowed(session, bundle):
    now = dt.datetime(2026, 11, 21, 9, tzinfo=E.JST)
    receipt = E.write_native_entries(
        session,
        bundle,
        policy=POLICY,
        day=DAY,
        write_profile="jrdb_canonical",
        observed_at=NOW,
        now=now,
    )
    assert receipt["status"] == "STAGED"


def test_official_changes_post_weight_and_cancellation_take_priority(session, bundle):
    write(session, bundle)
    session.add(Jockey(jockey_id="jrdb:jockey:00999", jockey_name="公式変更後"))
    session.flush()
    rh = session.get(RaceHorse, (RID, HID))
    rh.jockey_id, rh.weight, rh.entry_status = "jrdb:jockey:00999", 500, "excluded"
    session.get(Race, RID).post_time = dt.datetime(2026, 11, 21, 10, 10, tzinfo=E.JST)
    session.get(RaceFieldProvenance, (RID, "post_time")).source = "jra_official"
    for group in ("jockey", "entry_status"):
        session.get(RaceHorseFieldProvenance, (RID, HID, group)).source = "jra_official"
    session.add(
        RaceHorseFieldProvenance(
            race_id=RID,
            horse_id=HID,
            field_group="body_weight",
            source="jra_official",
            observed_at=NOW,
        )
    )
    session.commit()
    receipt = write(session, bundle)
    assert rh.jockey_id == "jrdb:jockey:00999" and rh.weight == 500
    assert rh.entry_status == "excluded"
    assert session.get(RaceFieldProvenance, (RID, "post_time")).source == "jra_official"
    assert (
        session.get(RaceHorseFieldProvenance, (RID, HID, "jockey")).source
        == "jra_official"
    )
    assert receipt["native_rows"][0]["jockey_id"] == "jrdb:jockey:00123"


def test_stale_native_observation_is_refused(session, bundle):
    write(session, bundle)
    session.get(RaceFieldProvenance, (RID, "race_static")).observed_at = (
        NOW + dt.timedelta(minutes=1)
    )
    session.commit()
    with pytest.raises(E.EntryNotReady, match="STALE_RAW_OBSERVATION_REFUSED"):
        write(session, bundle)


def test_incomplete_raw_whole_field_refuses_without_writes(session, bundle):
    from horseracing_scrape.jrdb.decode import split_records

    items = []
    for f in bundle.files:
        if f.kind == "KYI":
            raw = split_records(f.raw, layout_for("KYI").data_length)[0][0][2] + b"\r\n"
            f = replace(f, raw=raw, sha256=hashlib.sha256(raw).hexdigest())
        items.append(f)
    with pytest.raises(E.EntryNotReady, match="CANONICAL_WHOLE_FIELD_REQUIRED"):
        write(session, replace(bundle, files=tuple(items)))
    assert session.scalar(select(func.count()).select_from(Race)) == 0


def test_decoder_errors_are_fixed_typed_reason_codes(session, bundle):
    bad = bundle.files[0]
    raw = b"bad\r\n"
    bad = replace(bad, raw=raw, sha256=hashlib.sha256(raw).hexdigest())
    with pytest.raises(E.EntryNotReady, match="^CANONICAL_RAW_DECODE_FAILED$"):
        write(session, replace(bundle, files=(bad, *bundle.files[1:])))
