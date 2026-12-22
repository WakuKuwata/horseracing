"""The research namespace bridge follows the existing scoped official-ID rule."""

from __future__ import annotations

import datetime as dt
import uuid

import pandas as pd
import pytest
from horseracing_db.models import Horse, IdMapping, RaceHorse
from horseracing_scrape.jrdb.layout import layout_for
from horseracing_training.jrdb_feature_cycle179.records import identity_sha, sha256_bytes
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from horseracing_live.jrdb_shadow_identity179 import (
    IdentityRefused,
    apply_identity_bridge,
    build_identity_bridge,
    decode_selected_kyi,
)

RID, X, Y = "202605050101", "2023100001", "2023100002"
DAY = "2026-10-31"
NOW = dt.datetime(2026, 11, 15, tzinfo=dt.UTC)


def raw_source(*, cancelled=False, duplicate=False):
    layout = layout_for("KYI")
    records = []
    for n, hid, name in [(1, X, "テストイチ"), (2, Y, "テストニ")]:
        line = bytearray(b" " * layout.data_length)
        line[:8] = b"05265101"
        for field_name, value in {
            "horse_number": f"{n:02d}",
            "blood_reg_no": hid[2:],
            "horse_name": name,
            "cancelled": "1" if cancelled and n == 2 else "0",
        }.items():
            field = layout.field(field_name)
            line[field.slice] = value.encode("cp932").ljust(field.length, b" ")
        records.append(bytes(line) + b"\r\n")
    raw = b"".join(records + ([records[0]] if duplicate else []))
    member = {
        "kind": "KYI",
        "filename_date": DAY,
        "member_sha256": sha256_bytes(raw),
        "source_stage": "LOCAL_IMPORT",
        "edition": "imported",
    }
    member["member_receipt_id"] = identity_sha(member)
    return raw, member


def source(**kwargs):
    raw, member = raw_source(**kwargs)
    return decode_selected_kyi(
        raw,
        member,
        selected_member_sha=sha256_bytes(raw),
        expected_receipt_sha=identity_sha(member),
    )


def morning(ids=(X, "nk:" + Y)):
    return pd.DataFrame(
        {
            "race_id": [RID, RID],
            "horse_id": list(ids),
            "horse_number": [1, 2],
            "race_date": [DAY, DAY],
        }
    )


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    for table in (Horse.__table__, RaceHorse.__table__, IdMapping.__table__):
        table.create(engine)
    timestamp = dt.datetime(2026, 10, 30, tzinfo=dt.UTC)
    with Session(engine) as session:
        session.add_all(
            [
                Horse(
                    horse_id=X, horse_name="テストイチ", created_at=timestamp, updated_at=timestamp
                ),
                Horse(
                    horse_id="nk:" + Y,
                    horse_name="テストニ",
                    created_at=timestamp,
                    updated_at=timestamp,
                ),
                RaceHorse(
                    race_id=RID,
                    horse_id=X,
                    horse_number=1,
                    entry_status="started",
                    created_at=timestamp,
                    updated_at=timestamp,
                ),
                RaceHorse(
                    race_id=RID,
                    horse_id="nk:" + Y,
                    horse_number=2,
                    entry_status="started",
                    created_at=timestamp,
                    updated_at=timestamp,
                ),
            ]
        )
        session.commit()
    yield engine
    engine.dispose()


def readonly(engine):
    connection = engine.connect()
    connection.exec_driver_sql("PRAGMA query_only=ON")
    return Session(bind=connection, autoflush=False)


def build(session, src=None, base=None, quote=None):
    return build_identity_bridge(
        session,
        source=src or source(),
        morning_rows=morning() if base is None else base,
        race_id=RID,
        quote=quote,
        clock=lambda: NOW,
    )


def test_scope_rule_bridge_is_read_only_and_original_observations_unchanged(db):
    statements = []
    event.listen(
        db,
        "before_cursor_execute",
        lambda conn, cursor, statement, params, ctx, many: statements.append(statement),
    )
    with readonly(db) as session:
        bridge = build(session)
        assert bridge["verified"] is True and bridge["aliased_rows"] == 1
        assert bridge["temporal_evidence"] == "RETROSPECTIVE_IDENTITY_CHECK"
        assert bridge["source_availability_verified"] is False
        assert all(
            statement.lstrip().split()[0].upper() in {"SELECT", "PRAGMA", "BEGIN"}
            for statement in statements
        )
        observations = pd.DataFrame(
            {
                "race_id": [RID, RID],
                "horse_id": [X, Y],
                "horse_number": [1, 2],
                "kind": ["KYI", "CYB"],
                "selected_kyi_member_sha": [source().member_sha] * 2,
                "member_sha256": [source().member_sha, "c" * 64],
            }
        )
        original = observations.copy(deep=True)
        linked = apply_identity_bridge(
            observations, bridge, expected_bridge_sha=bridge["bridge_sha"]
        )
        assert linked.horse_id.tolist() == [X, "nk:" + Y]
        assert linked.canonical_horse_id.tolist() == [X, Y]
        pd.testing.assert_frame_equal(observations, original)
        assert linked.identity_bridge_sha.eq(bridge["bridge_sha"]).all()


@pytest.mark.parametrize("status", ["mapped", "conflict", "rejected"])
def test_decided_alias_mapping_refused(db, status):
    with Session(db) as session:
        session.add(
            IdMapping(
                id_mapping_id=uuid.uuid4(),
                entity_type="horse",
                source="netkeiba",
                source_id=Y,
                mapping_status=status,
                created_at=NOW,
                updated_at=NOW,
            )
        )
        session.commit()
    with readonly(db) as session:
        with pytest.raises(IdentityRefused):
            build(session)


def test_both_master_ids_or_wrong_name_refused(db):
    with Session(db) as session:
        session.add(Horse(horse_id=Y, horse_name="テストニ", created_at=NOW, updated_at=NOW))
        session.commit()
    with readonly(db) as session:
        with pytest.raises(IdentityRefused, match="alias_both_ids_exist"):
            build(session)


def test_name_and_full_field_and_number_mismatches_refused(db):
    with Session(db) as session:
        session.get(Horse, "nk:" + Y).horse_name = "別の名前"
        session.commit()
    with readonly(db) as session:
        with pytest.raises(IdentityRefused, match="alias_name_mismatch"):
            build(session)
    with readonly(db) as session:
        with pytest.raises(IdentityRefused, match="MORNING_FIELD_INCOMPLETE"):
            build(session, base=morning().iloc[:1])
    with readonly(db) as session:
        wrong = morning()
        wrong.loc[1, "horse_number"] = 3
        with pytest.raises(IdentityRefused, match="MORNING_FIELD_MISMATCH"):
            build(session, base=wrong)


def test_cancelled_identity_can_be_recorded_but_cannot_enter_a_quote(db):
    with Session(db) as session:
        session.get(RaceHorse, (RID, "nk:" + Y)).entry_status = "cancelled"
        session.commit()
    with readonly(db) as session:
        bridge = build(session, src=source(cancelled=True))
        assert bridge["cancelled_or_excluded_rows"] == 1
    q = {
        "race_id": RID,
        "field": morning().drop(columns=["race_id", "race_date"]).to_dict("records"),
    }
    with readonly(db) as session:
        with pytest.raises(IdentityRefused, match="NONSTARTER_IN_QUOTE"):
            build(session, src=source(cancelled=True), quote=q)


def test_changed_receipt_raw_source_duplicate_identity_and_writable_session_refused(db):
    raw, member = raw_source()
    with pytest.raises(IdentityRefused, match="RECEIPT_CHANGED"):
        decode_selected_kyi(
            raw, member, selected_member_sha=sha256_bytes(raw), expected_receipt_sha="a" * 64
        )
    with pytest.raises(IdentityRefused, match="MEMBER_CHANGED"):
        decode_selected_kyi(
            raw + b"\n",
            member,
            selected_member_sha=sha256_bytes(raw),
            expected_receipt_sha=identity_sha(member),
        )
    with pytest.raises(IdentityRefused, match="AMBIGUOUS_KYI_IDENTITY"):
        source(duplicate=True)
    with Session(db, autoflush=False) as session:
        with pytest.raises(IdentityRefused, match="READ_ONLY_REQUIRED"):
            build(session)


def test_observation_wrong_selected_source_or_canonical_id_and_bridge_tampering_refused(db):
    with readonly(db) as session:
        bridge = build(session)
    obs = pd.DataFrame(
        {
            "race_id": [RID],
            "horse_id": [Y],
            "horse_number": [2],
            "kind": ["CYB"],
            "selected_kyi_member_sha": [source().member_sha],
        }
    )
    for column, value, reason in [
        ("horse_id", X, "OBSERVATION_IDENTITY_MISMATCH"),
        ("selected_kyi_member_sha", "a" * 64, "OBSERVATION_SOURCE_MISMATCH"),
    ]:
        wrong = obs.copy()
        wrong.loc[0, column] = value
        with pytest.raises(IdentityRefused, match=reason):
            apply_identity_bridge(wrong, bridge, expected_bridge_sha=bridge["bridge_sha"])
    changed = dict(bridge, aliased_rows=99)
    with pytest.raises(IdentityRefused, match="BRIDGE_CHANGED"):
        apply_identity_bridge(obs, changed, expected_bridge_sha=bridge["bridge_sha"])


def test_canonical_plain_id_still_requires_consistent_master_name(db):
    with Session(db) as session:
        session.get(Horse, X).horse_name = "別の馬"
        session.commit()
    with readonly(db) as session:
        with pytest.raises(IdentityRefused, match="alias_name_mismatch"):
            build(session)


def test_quote_key_mismatch_and_duplicate_morning_field_refused(db):
    q = {
        "race_id": RID,
        "field": [{"horse_id": X, "horse_number": 1}, {"horse_id": Y, "horse_number": 2}],
    }
    with readonly(db) as session:
        with pytest.raises(IdentityRefused, match="QUOTE_FIELD_MISMATCH"):
            build(session, quote=q)
    with readonly(db) as session:
        duplicated = pd.concat([morning(), morning().iloc[:1]], ignore_index=True)
        with pytest.raises(IdentityRefused, match="AMBIGUOUS_FIELD"):
            build(session, base=duplicated)


def test_read_committed_postgresql_snapshot_refused():
    from types import SimpleNamespace
    from horseracing_live.jrdb_shadow_identity179 import _readonly_snapshot

    class Connection:
        dialect = SimpleNamespace(name="postgresql")

        def execute(self, statement):
            value = "on" if "read_only" in str(statement) else "read committed"
            return SimpleNamespace(scalar_one=lambda: value)

    session = SimpleNamespace(new=[], dirty=[], deleted=[], connection=lambda: Connection())
    with pytest.raises(IdentityRefused, match="REPEATABLE_READ_REQUIRED"):
        _readonly_snapshot(session)


def test_pending_write_session_is_refused_before_any_query(db):
    with readonly(db) as session:
        session.add(
            Horse(horse_id="2023109999", horse_name="未保存", created_at=NOW, updated_at=NOW)
        )
        with pytest.raises(IdentityRefused, match="DIRTY_SESSION"):
            build(session)


@pytest.mark.parametrize("member_sha", [None, "a" * 64])
def test_other_or_missing_kyi_member_is_not_approved_by_matching_selected_pointer(db, member_sha):
    with readonly(db) as session:
        bridge = build(session)
    obs = pd.DataFrame(
        {
            "race_id": [RID],
            "horse_id": [X],
            "horse_number": [1],
            "kind": ["KYI"],
            "selected_kyi_member_sha": [source().member_sha],
            "member_sha256": [member_sha],
        }
    )
    with pytest.raises(IdentityRefused, match="OBSERVATION_KYI_MEMBER_MISMATCH"):
        apply_identity_bridge(obs, bridge, expected_bridge_sha=bridge["bridge_sha"])


def test_boolean_horse_number_is_not_treated_as_integer_one(db):
    with readonly(db) as session:
        bridge = build(session)
    obs = pd.DataFrame(
        {
            "race_id": [RID],
            "horse_id": [X],
            "horse_number": [True],
            "kind": ["CYB"],
            "selected_kyi_member_sha": [source().member_sha],
        }
    )
    with pytest.raises(IdentityRefused, match="OBSERVATION_FIELD_MISMATCH"):
        apply_identity_bridge(obs, bridge, expected_bridge_sha=bridge["bridge_sha"])
