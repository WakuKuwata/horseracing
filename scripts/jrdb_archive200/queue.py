"""Local, restartable queue for the JRDB raw archive."""

import datetime as dt
import json
import sqlite3


SCHEMA = """
CREATE TABLE IF NOT EXISTS targets (
    url TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    variant TEXT NOT NULL,
    day TEXT,
    year INTEGER,
    last_attempt TEXT,
    last_success TEXT,
    outcome TEXT,
    receipt_sha TEXT
);
CREATE TABLE IF NOT EXISTS attempts (
    request_id INTEGER PRIMARY KEY,
    url TEXT NOT NULL,
    slot TEXT UNIQUE,
    started TEXT NOT NULL,
    context TEXT NOT NULL,
    outcome TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS attempt_started ON attempts(started);
CREATE TABLE IF NOT EXISTS control (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS year_pack_gaps (
    url TEXT PRIMARY KEY REFERENCES targets(url),
    pack_sha TEXT NOT NULL
);
"""


def connect(path):
    connection = sqlite3.connect(path, timeout=2)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def add(connection, targets):
    connection.executemany(
        "INSERT OR IGNORE INTO targets(url,kind,variant,day,year) VALUES (?,?,?,?,?)",
        (
            (t.url, t.kind, t.variant, t.day.isoformat() if t.day else None, t.year)
            for t in targets
        ),
    )


def begin(connection, target, now, *, slot, context):
    with connection:
        add(connection, [target])
        request = connection.execute(
            "INSERT INTO attempts(url,slot,started,context,outcome) VALUES (?,?,?,?,'STARTED')",
            (target.url, slot, now.isoformat(), json.dumps(context, sort_keys=True)),
        )
        connection.execute(
            "UPDATE targets SET last_attempt=?, outcome='STARTED' WHERE url=?",
            (now.isoformat(), target.url),
        )
    return request.lastrowid


def finish(connection, request_id, target, outcome, *, receipt_sha=None):
    with connection:
        connection.execute(
            "UPDATE attempts SET outcome=? WHERE request_id=?", (outcome, request_id)
        )
        connection.execute(
            "UPDATE targets SET outcome=? WHERE url=?", (outcome, target.url)
        )
        if receipt_sha is not None:
            connection.execute(
                "UPDATE targets SET last_success=last_attempt, receipt_sha=? WHERE url=?",
                (receipt_sha, target.url),
            )


def set_stop(connection, reason):
    with connection:
        connection.execute(
            "INSERT OR REPLACE INTO control VALUES ('stopped',?)", (reason,)
        )


def stopped(connection):
    row = connection.execute(
        "SELECT value FROM control WHERE name='stopped'"
    ).fetchone()
    return row[0] if row else None


def attempted_today(connection, now):
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return connection.execute(
        "SELECT count(*) FROM attempts WHERE started>=?", (midnight.isoformat(),)
    ).fetchone()[0]


def slot_attempted(connection, slot):
    return (
        connection.execute("SELECT 1 FROM attempts WHERE slot=?", (slot,)).fetchone()
        is not None
    )


def summary(connection):
    rows = connection.execute(
        "SELECT variant, count(*) AS listed, count(last_success) AS captured "
        "FROM targets GROUP BY variant ORDER BY variant"
    )
    return {
        r["variant"]: {"listed": r["listed"], "captured": r["captured"]} for r in rows
    }


def age(row, now, column="last_attempt"):
    stamp = row[column]
    return (now - dt.datetime.fromisoformat(stamp)) if stamp else dt.timedelta.max
