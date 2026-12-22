"""Index saved candidate inputs and export matched races without network access."""

import argparse
from contextlib import closing
import datetime as dt
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from scripts.jrdb_morning184 import common

from . import candidate_layout as layout

ROOT = common.ROOT
BASE = ROOT / "artifacts/jrdb-candidates"
JST = dt.timezone(dt.timedelta(hours=9))
FORMAT_VERSION = 1
KINDS = set(layout.FIELDS) | {"JRA_QUOTE"}
QUOTE_FIELDS = {
    "offset_minutes": "INTEGER",
    "official_at": "TEXT",
    "quote_observed_at": "TEXT",
    "scheduled_post_at": "TEXT",
    "entry_status": "TEXT",
    "win_odds": "REAL",
    "place_low": "REAL",
    "place_high": "REAL",
}


def stamp(value):
    value = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("CANDIDATE_AWARE_CLOCK_REQUIRED")
    return value.astimezone(dt.UTC).isoformat(timespec="microseconds")


def columns(kind):
    if kind == "JRA_QUOTE":
        return QUOTE_FIELDS
    return {f.name: layout.sql_type(f) for f in layout.FIELDS[kind]}


def initialize(db):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == FORMAT_VERSION:
        return
    if version:
        raise ValueError("CANDIDATE_SCHEMA_VERSION_MISMATCH")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS versions (
            kind TEXT NOT NULL, day TEXT NOT NULL, member_sha TEXT NOT NULL,
            rows INTEGER NOT NULL, rejected INTEGER NOT NULL,
            outside_jra INTEGER NOT NULL, field_errors TEXT NOT NULL,
            PRIMARY KEY (kind, day, member_sha)
        ) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS sources (
            source_id TEXT PRIMARY KEY, kind TEXT NOT NULL, day TEXT NOT NULL,
            member_sha TEXT NOT NULL, variant TEXT NOT NULL, raw_sha TEXT NOT NULL,
            acquired_at TEXT, available_at TEXT, projected_at TEXT NOT NULL,
            FOREIGN KEY (kind, day, member_sha) REFERENCES versions(kind, day, member_sha)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS sources_by_kind_day ON sources(kind, day, member_sha);
        CREATE TABLE IF NOT EXISTS scanned (source_id TEXT PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS failures (
            source_id TEXT PRIMARY KEY, kind TEXT NOT NULL, day TEXT NOT NULL, reason TEXT NOT NULL
        ) WITHOUT ROWID;
    """)
    for kind in sorted(KINDS):
        definition = ", ".join(
            f"{name} {dtype}" for name, dtype in columns(kind).items()
        )
        db.execute(f"""CREATE TABLE IF NOT EXISTS rows_{kind} (
            day TEXT NOT NULL, member_sha TEXT NOT NULL, race_id TEXT NOT NULL,
            horse_number INTEGER NOT NULL, horse_id TEXT, line_number INTEGER NOT NULL,
            {definition}, PRIMARY KEY(day, member_sha, race_id, horse_number)
        ) WITHOUT ROWID""")
    db.execute(f"PRAGMA user_version={FORMAT_VERSION}")
    db.commit()


def connect(base, *, writable=False):
    path = base / "inputs.sqlite3"
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("CANDIDATE_OUTPUT_SYMLINK")
    if not writable:
        return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    base.mkdir(mode=0o700, exist_ok=True)
    if base.stat().st_mode & 0o077 or base.stat().st_uid != os.getuid():
        raise ValueError("CANDIDATE_OUTPUT_NOT_PRIVATE")
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    initialize(db)
    return db


def decode_quote(member):
    doc = common.sealed(json.loads(member.raw), "quote_sha")
    race_id = doc["race_id"]
    if (
        doc["schema_version"] != "jra-official-win-place-snapshot-v1"
        or doc["source"] != "jra_official"
        or doc["kind"] != "win_place_odds"
        or doc["race_date"] != member.day.isoformat()
        or not re.fullmatch(r"[0-9]{12}", race_id)
        or not stamp(doc["official_at"])
        <= stamp(doc["observed_at"])
        < stamp(doc["scheduled_post_at"])
    ):
        raise ValueError("CANDIDATE_QUOTE_IDENTITY")
    rows = []
    for line, row in enumerate(doc["rows"], 1):
        horse = int(row["horse_number"])
        horse_id = row["horse_id"]
        values = row["values"]
        if not 1 <= horse <= 18 or not re.fullmatch(r"[0-9]{10}", horse_id):
            raise ValueError("CANDIDATE_QUOTE_HORSE_IDENTITY")
        rows.append(
            (
                race_id,
                horse,
                horse_id,
                line,
                doc["nominal_offset_minutes"],
                stamp(doc["official_at"]),
                stamp(doc["observed_at"]),
                stamp(doc["scheduled_post_at"]),
                values["entry_status"],
                values["win_odds"],
                values["place_low"],
                values["place_high"],
            )
        )
    if len({row[1] for row in rows}) != len(rows) or len(
        {row[2] for row in rows}
    ) != len(rows):
        raise ValueError("CANDIDATE_QUOTE_DUPLICATE_HORSE")
    return rows, 0, 0, {}


def quote_members(root, seen):
    from .candidate_sources import Member

    path = root / "artifacts/source-exclusive180/service"
    for source in sorted(path.glob("*/automatic184/*/official-win-place-odds.json")):
        if any(p.is_symlink() for p in (source, *source.parents)):
            raise ValueError("CANDIDATE_QUOTE_SYMLINK")
        raw = source.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        doc = common.sealed(json.loads(raw), "quote_sha")
        day = dt.date.fromisoformat(source.parents[2].name)
        receipt = source.with_name("compute-receipt.json")
        if not receipt.is_file():
            continue  # capture can precede its bound receipt during an in-flight run
        source_id = "official:" + sha
        if seen(source_id):
            continue
        proof = common.sealed(common.read(receipt), "receipt_sha")
        ref = proof["official_win_place_snapshot"]
        if (
            ref["status"] != "CAPTURED"
            or ref["path"] != str(source)
            or ref["file_sha"] != sha
            or ref["quote_sha"] != doc["quote_sha"]
            or (proof["race_date"], proof["race_id"])
            != (doc["race_date"], doc["race_id"])
        ):
            raise ValueError("CANDIDATE_QUOTE_RECEIPT_DIFFERS")
        yield Member(
            "JRA_QUOTE",
            day,
            raw,
            source_id,
            "official",
            doc["observed_at"],
            ref["available_at"],
            sha,
        )


def ingest(db, member):
    kind = member.kind
    day = member.day.isoformat()
    sha = hashlib.sha256(member.raw).hexdigest()
    try:
        acquired = stamp(member.acquired_at) if member.acquired_at else None
        available = stamp(member.available_at) if member.available_at else None
        if bool(acquired) != bool(available) or (acquired and acquired > available):
            raise ValueError("CANDIDATE_SOURCE_TIME_ORDER")
        if available and available > stamp(dt.datetime.now(dt.UTC)):
            raise ValueError("CANDIDATE_SOURCE_IN_FUTURE")
        with db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT 1 FROM versions WHERE kind=? AND day=? AND member_sha=?",
                (kind, day, sha),
            ).fetchone()
            if not existing:
                if kind == "JRA_QUOTE":
                    rows, rejected, outside, field_errors = decode_quote(member)
                else:
                    rows, rejected, outside, field_errors = layout.decode_member(
                        kind, member.day, member.raw
                    )
                if not rows:
                    raise ValueError("CANDIDATE_NO_SUPPORTED_JRA_ROWS")
                db.execute(
                    "INSERT INTO versions VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        kind,
                        day,
                        sha,
                        len(rows),
                        rejected,
                        outside,
                        json.dumps(field_errors, sort_keys=True),
                    ),
                )
                slots = ", ".join("?" for _ in range(6 + len(columns(kind))))
                db.executemany(
                    f"INSERT INTO rows_{kind} VALUES ({slots})",
                    ((day, sha, *row) for row in rows),
                )
            db.execute(
                "INSERT OR IGNORE INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    member.source_id,
                    kind,
                    day,
                    sha,
                    member.variant,
                    member.raw_sha256,
                    acquired,
                    available,
                    stamp(dt.datetime.now(dt.UTC)),
                ),
            )
    except (ValueError, KeyError, TypeError, sqlite3.IntegrityError) as exc:
        reason = (
            str(exc)
            if re.fullmatch(r"CANDIDATE_[A-Z0-9_]+", str(exc))
            else type(exc).__name__
        )
        with db:
            db.execute(
                "INSERT OR IGNORE INTO failures VALUES (?, ?, ?, ?)",
                (member.source_id, kind, day, reason),
            )


def sync(db, root, *, backfill=False):
    from . import candidate_sources

    known = {
        row[0]
        for row in db.execute(
            "SELECT source_id FROM sources UNION SELECT source_id FROM failures UNION SELECT source_id FROM scanned"
        )
    }
    seen = known.__contains__

    def add(members):
        for member in members:
            if not seen(member.source_id):
                ingest(db, member)
                known.add(member.source_id)

    kinds = set(layout.FIELDS)
    add(candidate_sources.morning_members(root, kinds, seen, historical=backfill))
    add(quote_members(root, seen))
    for source_id, members in candidate_sources.archive_members(root, kinds, seen):
        try:
            add(members)
        except candidate_sources.CandidateSourceError as error:
            if str(error) == "CANDIDATE_LZH_DECODER_UNAVAILABLE":
                raise
            # A saved error page or corrupt package must not stall later receipts.
            with db:
                db.execute(
                    "INSERT OR IGNORE INTO failures VALUES (?, 'PACKAGE', '', ?)",
                    (source_id, str(error)),
                )
            continue
        with db:
            db.execute("INSERT OR IGNORE INTO scanned VALUES (?)", (source_id,))
    if backfill:
        add(candidate_sources.legacy_members(root, kinds, seen))


def status(db):
    return {
        "coverage": [
            dict(
                zip(
                    (
                        "kind",
                        "year",
                        "days",
                        "versions",
                        "version_rows",
                        "rejected_rows",
                    ),
                    row,
                )
            )
            for row in db.execute("""
                SELECT kind, substr(day, 1, 4), count(DISTINCT day), count(*), sum(rows), sum(rejected)
                FROM versions GROUP BY 1, 2 ORDER BY 1, 2
            """)
        ],
        "source_types": [
            dict(zip(("kind", "variant", "receipts", "with_time"), row))
            for row in db.execute("""
            SELECT kind, variant, count(*), count(available_at) FROM sources GROUP BY 1, 2
        """)
        ],
        "invalid_members": dict(
            db.execute("SELECT kind, count(*) FROM failures GROUP BY 1")
        ),
    }


def selection(kind, start, end, cutoff=None, *, materialized=False):
    """Select one whole version per race. For earliest results use only earlier dates."""
    if kind not in KINDS or start > end or (materialized and cutoff is None):
        raise ValueError("CANDIDATE_INVALID_QUERY")
    params = [kind, start.isoformat(), end.isoformat()]
    predicate = "s.kind=? AND s.day BETWEEN ? AND ?"
    if cutoff:
        deadline = stamp(cutoff)
        predicate += """ AND s.available_at <= ?
                         AND v.rejected = 0"""
        params.append(deadline)
        if materialized:
            predicate += " AND s.projected_at <= ?"
            params.append(deadline)
        if kind in layout.POST_RACE:
            predicate += " AND s.day < ? AND s.variant IN ('daily', 'morning')"
            params.append(cutoff.astimezone(JST).date().isoformat())
        if kind == "TYB":
            predicate += (
                " AND s.variant IN ('intraday', 'venue_e', 'venue_w', 'venue_l')"
            )
            predicate += " AND datetime(s.available_at) < datetime(r.day || 'T' || r.post_time || '+09:00')"
        if kind == "JRA_QUOTE":
            predicate += " AND s.available_at < r.scheduled_post_at"
    elif kind == "TYB":
        predicate += " AND s.variant IN ('archive', 'daily', 'legacy')"
    priority = (
        """CASE s.variant WHEN 'legacy' THEN 0 WHEN 'morning' THEN 1
               WHEN 'daily' THEN 2 WHEN 'archive' THEN 3 ELSE 4 END,"""
        if not cutoff
        else ""
    )
    # Different releases of the same day's cumulative TYB must never merge horse by horse.
    extras = {
        "JRA_QUOTE": ", offset_minutes, scheduled_post_at",
        "TYB": ", post_time",
    }.get(kind, "")
    sql = f"""
        WITH picked AS (
            SELECT r.day, r.race_id, r.member_sha, s.source_id,
                   row_number() OVER (
                       PARTITION BY r.day, r.race_id {
        ", r.offset_minutes" if kind == "JRA_QUOTE" and not cutoff else ""
    }
                       ORDER BY {priority} s.available_at DESC, s.source_id
                   ) AS rank
            FROM (SELECT DISTINCT day, race_id, member_sha {extras}
                  FROM rows_{kind} WHERE day BETWEEN ? AND ?
                  {
        (
            "GROUP BY day, race_id, member_sha HAVING count(DISTINCT post_time)=1 "
            "AND count(post_time)=count(*)"
        )
        if kind == "TYB" and cutoff
        else ""
    }) r
            JOIN sources s ON s.day=r.day AND s.member_sha=r.member_sha
            JOIN versions v ON v.kind=s.kind AND v.day=s.day AND v.member_sha=s.member_sha
            WHERE {predicate}
        )
        SELECT r.*, s.variant AS source_variant, s.raw_sha, s.source_id,
               s.acquired_at, s.available_at, s.projected_at, v.rejected AS member_rejected_rows
        FROM picked p
        JOIN sources s ON p.source_id=s.source_id
        JOIN versions v ON v.kind=s.kind AND v.day=s.day AND v.member_sha=s.member_sha
        JOIN rows_{
        kind
    } r ON r.day=p.day AND r.member_sha=p.member_sha AND r.race_id=p.race_id
        WHERE p.rank=1
        ORDER BY r.day, r.race_id, r.horse_number
    """
    return sql, (start.isoformat(), end.isoformat(), *params)


def frame(db, kind, start, end, cutoff=None, *, materialized=False):
    import pandas as pd

    with db:
        db.execute("BEGIN")
        query, params = selection(kind, start, end, cutoff, materialized=materialized)
        result = pd.read_sql_query(query, db, params=params)
        if kind in {"TYB", "CHA", "CYB"} and not result.empty:
            keys = ["day", "race_id", "horse_number"]
            query, params = selection(
                "KYI", start, end, cutoff, materialized=materialized
            )
            roster = pd.read_sql_query(query, db, params=params)[
                keys + ["horse_id", "member_sha"]
            ]
            roster = roster.rename(columns={"member_sha": "identity_kyi_member_sha"})
            result = result.drop(columns="horse_id").merge(
                roster, how="left", on=keys, validate="one_to_one"
            )
    return result


def export_parquet(db, args):
    result = frame(
        db, args.kind, args.start, args.end, args.as_of, materialized=args.materialized
    )
    target = args.output.absolute()
    if any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError("CANDIDATE_EXPORT_SYMLINK")
    with tempfile.NamedTemporaryFile(dir=target.parent) as stream:
        result.to_parquet(stream.name, index=False)
        os.link(stream.name, target)  # publish complete output, create-only
    return {"kind": args.kind, "rows": len(result), "path": str(target)}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=lambda p: Path(p).absolute(), default=BASE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sync")
    commands.add_parser("backfill")
    commands.add_parser("status")
    export = commands.add_parser("export")
    export.add_argument("--kind", required=True, choices=sorted(KINDS))
    export.add_argument(
        "--from", dest="start", required=True, type=dt.date.fromisoformat
    )
    export.add_argument(
        "--through", dest="end", required=True, type=dt.date.fromisoformat
    )
    export.add_argument("--as-of", type=dt.datetime.fromisoformat)
    export.add_argument("--materialized", action="store_true")
    export.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    writable = args.command in {"sync", "backfill"}
    with closing(connect(args.base, writable=writable)) as db:
        if writable:
            sync(db, ROOT, backfill=(args.command == "backfill"))
        result = export_parquet(db, args) if args.command == "export" else status(db)
        if writable:
            common.write(
                args.base / "latest.json",
                {"updated_at": stamp(dt.datetime.now(dt.UTC)), **result},
            )
    if args.command != "sync":
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    elif args.base == BASE:
        for name, module in (
            ("sk-kyi-conformation217", "jrdb_kyi_conformation217"),
            ("sk-10am-asymmetric-forward", "jrdb_market_floor_forward"),
            ("sk-expected-payout-forward", "jrdb_expected_payout_forward"),
            ("sk-10am-annual15-forward", "jrdb_annual15_forward"),
            ("sk-10am-clock-residual-forward", "jrdb_clock_residual_forward"),
        ):
            base = ROOT / "artifacts" / name
            if not (base / "registration.json").is_file():
                continue
            try:
                import_module(f"scripts.{module}").tick()
            except Exception as exc:
                common.write(
                    base / "last-error.json",
                    {
                        "status": "SHADOW_CHECK_FAILED",
                        "reason": common.safe_reason(exc),
                        "observed_at": stamp(dt.datetime.now(dt.UTC)),
                    },
                )


if __name__ == "__main__":
    main()
