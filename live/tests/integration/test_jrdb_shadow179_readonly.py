"""SQLite isolation verifies read-only behavior without a service or provider request."""

from __future__ import annotations

import json
import socket
import uuid

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import OperationalError

from horseracing_live.jrdb_feature_shadow179 import load_quote_snapshots
from horseracing_training.jrdb_feature_cycle179.shadow_io import load_settlement_rows

from tests._jrdb_shadow179_synth import quote


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("shadow read-only integration must not access the network")

    monkeypatch.setattr(socket.socket, "connect", deny)


@pytest.fixture
def quote_engine():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE races (race_id TEXT PRIMARY KEY, race_date DATE)"))
        conn.execute(
            text("""CREATE TABLE decision_quotes (
            decision_quote_id TEXT PRIMARY KEY, race_id TEXT,
            captured_at DATETIME, official_at DATETIME, post_time DATETIME,
            ensemble_version TEXT, features_sha256 TEXT,
            ensemble_manifest_sha256 TEXT, field JSON, pred JSON
        )""")
        )
        for statement in (
            "CREATE TABLE race_horses (race_id TEXT, horse_id TEXT, horse_number INTEGER, entry_status TEXT)",
            "CREATE TABLE race_results (race_id TEXT, horse_id TEXT, finish_order INTEGER, result_status TEXT)",
            "CREATE TABLE official_win_payouts (race_id TEXT, horse_number INTEGER, payout_yen INTEGER)",
        ):
            conn.execute(text(statement))
        q = quote()
        conn.execute(
            text("INSERT INTO races VALUES (:id, :day)"),
            {"id": q["race_id"], "day": q["race_date"]},
        )
        conn.execute(
            text("""INSERT INTO decision_quotes VALUES
            (:id, :race, :captured, :official, :post, :version, :features, :model, :field, :pred)
        """),
            {
                "id": uuid.UUID(int=1).hex,
                "race": q["race_id"],
                "captured": q["captured_at"].replace("Z", "+00:00"),
                "official": q["official_at"].replace("Z", "+00:00"),
                "post": q["post_time"].replace("Z", "+00:00"),
                "version": q["ensemble_version"],
                "features": q["features_sha256"],
                "model": "a" * 64,
                "field": json.dumps(q["field"]),
                "pred": json.dumps(q["pred"]),
            },
        )
        for number in (1, 2):
            values = {"race": q["race_id"], "horse": f"202110000{number}", "number": number}
            conn.execute(
                text("INSERT INTO race_horses VALUES (:race, :horse, :number, 'started')"), values
            )
            conn.execute(
                text("INSERT INTO race_results VALUES (:race, :horse, 1, 'finished')"), values
            )
        conn.execute(
            text("INSERT INTO official_win_payouts VALUES (:race, 1, 150)"), {"race": q["race_id"]}
        )
    yield engine
    engine.dispose()


def test_quote_snapshot_select_is_date_bounded_and_preserves_original(quote_engine):
    statements = []

    @event.listens_for(quote_engine, "before_cursor_execute")
    def track(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement.strip())

    with quote_engine.connect() as conn:
        before = conn.execute(text("SELECT * FROM decision_quotes")).all()
    rows = load_quote_snapshots(quote_engine, "2026-11-08")
    assert len(rows) == 1 and rows[0]["race_id"] == quote()["race_id"]
    assert rows[0]["field"] == quote()["field"]
    assert load_quote_snapshots(quote_engine, "2026-11-09") == []
    with quote_engine.connect() as conn:
        after = conn.execute(text("SELECT * FROM decision_quotes")).all()
    assert before == after
    assert all(s.upper().startswith(("SELECT", "PRAGMA")) for s in statements)
    quoted_selects = [s for s in statements if "JOIN races" in s]
    assert len(quoted_selects) == 2
    assert all("WHERE races.race_date" in s for s in quoted_selects)


def test_sqlite_query_only_actually_prevents_writes(quote_engine):
    load_quote_snapshots(quote_engine, "2026-11-08")
    with quote_engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA query_only").scalar_one() == 1
        with pytest.raises(OperationalError, match="readonly"):
            conn.execute(text("DELETE FROM decision_quotes"))
        assert conn.execute(text("SELECT count(*) FROM decision_quotes")).scalar_one() == 1


def test_settlement_read_preserves_original_quote_and_missing_dead_heat_payout(quote_engine):
    with quote_engine.connect() as conn:
        before = conn.execute(text("SELECT * FROM decision_quotes")).all()
    rows = load_settlement_rows(quote_engine, [quote()["race_id"]])
    assert len(rows) == 2
    assert rows.finish_order.tolist() == [1, 1]
    assert float(rows.loc[rows.horse_number.eq(1), "official_payout_yen"].iloc[0]) == 150
    assert rows.loc[rows.horse_number.eq(2), "official_payout_yen"].isna().all()
    assert not any("odds" in name for name in rows)
    assert load_settlement_rows(quote_engine, ["not-a-race"]).empty
    with quote_engine.connect() as conn:
        assert conn.execute(text("SELECT * FROM decision_quotes")).all() == before
        assert conn.exec_driver_sql("PRAGMA query_only").scalar_one() == 1
        with pytest.raises(OperationalError, match="readonly"):
            conn.execute(text("DELETE FROM official_win_payouts"))
