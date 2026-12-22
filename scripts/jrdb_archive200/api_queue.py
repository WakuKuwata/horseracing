"""Private API collection queue. Only request parameters and audit references live here."""

from contextlib import closing
import datetime as dt
import json
import sqlite3

from horseracing_training.jrdb_feature_cycle179.records import identity_sha

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, endpoint TEXT NOT NULL, scope TEXT NOT NULL,
    start_day TEXT, end_day TEXT, body TEXT NOT NULL, slot TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING', row_count INTEGER, last_attempt TEXT,
    next_at TEXT, receipt_sha TEXT
);
CREATE INDEX IF NOT EXISTS jobs_pick ON jobs(status,scope,slot,next_at);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id INTEGER PRIMARY KEY, job_id TEXT NOT NULL, started TEXT NOT NULL,
    status TEXT NOT NULL, receipt_sha TEXT
);
CREATE INDEX IF NOT EXISTS attempts_started ON attempts(started);
CREATE TABLE IF NOT EXISTS control (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def connect(path):
    connection = sqlite3.connect(path, timeout=3)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return closing(connection)


def add(conn, endpoint, scope, body, slot, *, start=None, end=None):
    descriptor = (
        endpoint,
        scope,
        body,
        slot,
        str(start) if start else None,
        str(end) if end else None,
    )
    job_id = identity_sha(descriptor)
    conn.execute(
        "INSERT OR IGNORE INTO jobs(job_id,endpoint,scope,start_day,end_day,body,slot) "
        "VALUES (?,?,?,?,?,?,?)",
        (
            job_id,
            endpoint,
            scope,
            descriptor[4],
            descriptor[5],
            json.dumps(body, sort_keys=True),
            slot,
        ),
    )
    return job_id


def get_control(conn, name):
    row = conn.execute("SELECT value FROM control WHERE name=?", (name,)).fetchone()
    return json.loads(row[0]) if row else None


def set_control(conn, name, value):
    conn.execute(
        "INSERT OR REPLACE INTO control VALUES (?,?)", (name, json.dumps(value))
    )


def reserve(conn, job, now):
    now_text = now.isoformat()
    with conn:
        attempt = conn.execute(
            "INSERT INTO attempts(job_id,started,status) VALUES (?,?,'STARTED')",
            (job["job_id"], now_text),
        ).lastrowid
        conn.execute(
            "UPDATE jobs SET status='STARTED',last_attempt=? WHERE job_id=?",
            (now_text, job["job_id"]),
        )
    return attempt


def finish(conn, job, attempt, status, receipt=None, *, retry_at=None):
    sha = receipt["receipt_sha"] if receipt else None
    rows = receipt["row_count"] if receipt else None
    observed_status = receipt["status"] if receipt else status
    conn.execute(
        "UPDATE attempts SET status=?,receipt_sha=? WHERE attempt_id=?",
        (observed_status, sha, attempt),
    )
    conn.execute(
        "UPDATE jobs SET status=?, receipt_sha=?, row_count=?, next_at=? WHERE job_id=?",
        (status, sha, rows, retry_at.isoformat() if retry_at else None, job["job_id"]),
    )


def recover(conn, now):
    old = (now - dt.timedelta(minutes=15)).isoformat()
    conn.execute(
        "UPDATE attempts SET status='INTERRUPTED' WHERE status='STARTED' AND started<?",
        (old,),
    )
    conn.execute(
        "UPDATE jobs SET status='PENDING' WHERE status='STARTED' AND last_attempt<?",
        (old,),
    )


def attempts_today(conn, now):
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    return tuple(
        conn.execute(
            "SELECT count(*), max(started) FROM attempts WHERE started>=?", (midnight,)
        ).fetchone()
    )


def counts(conn):
    return {
        r[0]: r[1]
        for r in conn.execute("SELECT status,count(*) FROM jobs GROUP BY status")
    }
