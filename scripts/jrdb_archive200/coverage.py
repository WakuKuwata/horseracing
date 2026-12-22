"""Read-only annual inventory; observed storage is not historical PIT or completeness.

No downloader, queue writer or racing-data writer is imported by this module.
URLs, API request bodies and member text are never included in its report.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-archive200"
KINDS = (
    "BAC",
    "KYI",
    "KYH",
    "KYG",
    "UKC",
    "KZA",
    "KSA",
    "CZA",
    "CSA",
    "TYB",
    "HJC",
    "SED",
    "SEC",
    "SRB",
    "SKB",
    "OZ",
    "OW",
    "OU",
    "OT",
    "OV",
    "CYB",
    "CHA",
    "KAB",
    "MZA",
    "MSA",
)
MEMBER_ROOTS = (
    ROOT / "artifacts/jrdb-feature-cycle179",
    ROOT / "artifacts/jrdb-refresh193/capture",
)
MEMBER_NAME = re.compile(r"([A-Z]{2,8})([0-9]{6})(?:\.[a-f0-9]{12,64})?\.txt", re.I)
SHA = re.compile(r"[a-f0-9]{64}")
PACK_MAX_MEMBERS = 10_000
PACK_MAX_MEMBER_BYTES = 128 * 1024**2
PACK_MAX_TOTAL_BYTES = 2 * 1024**3


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("COVERAGE_SYMLINK_REFUSED")
    return path


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("COVERAGE_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    return json.loads(safe(path).read_bytes(), object_pairs_hook=unique)


@contextmanager
def readonly_sqlite(path):
    path = safe(path)
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        yield connection
    finally:
        connection.rollback()
        connection.close()


def _sql_rows(path, sql):
    if path is None or not Path(path).exists():
        return [], {
            "status": "NOT_PRESENT",
            "path": str(Path(path).absolute()) if path else None,
        }
    with readonly_sqlite(path) as connection:
        rows = [dict(r) for r in connection.execute(sql)]
    for row in rows:
        if "url" in row:
            row["source_url_sha256"] = hashlib.sha256(
                row.pop("url").encode()
            ).hexdigest()
    return rows, {
        "status": "READ_ONLY_TRANSACTION_SNAPSHOT",
        "path": str(Path(path).absolute()),
        "selected_rows": len(rows),
        "selected_rows_sha": digest(rows),
    }


def load_database_rows(profile_path):
    """Existing explicit profile and read-only binding; no DSN is returned/logged."""
    from sqlalchemy import text
    from scripts.source_exclusive180 import manual
    from scripts.source_exclusive180.service import bound_session

    profile = manual.read_profile(profile_path)
    with bound_session(profile, read_only=True) as session:
        if session.execute(text("SHOW transaction_read_only")).scalar_one() != "on":
            raise ValueError("COVERAGE_READ_ONLY_DATABASE_REQUIRED")
        selected = session.execute(
            text(
                "SELECT kind,data_date,variant,sha256,size_bytes,record_length,status,published_at,fetched_at FROM jrdb_files ORDER BY kind,data_date,variant,sha256"
            )
        ).mappings()
        rows = [
            {
                k: v.isoformat() if isinstance(v, (dt.date, dt.datetime)) else v
                for k, v in r.items()
            }
            for r in selected
        ]
    return rows


def _day(value):
    try:
        return dt.date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        return None


def _legacy(root, verify_bytes):
    records, issues = [], Counter()
    root = safe(root)
    if not root.exists():
        return records, issues
    for path in sorted(root.rglob("*.txt")):
        relative = path.relative_to(root)
        if len(relative.parts) != 3:
            continue
        try:
            safe(path)
            kind, folder, _ = relative.parts
            match = MEMBER_NAME.fullmatch(path.name)
            day = dt.datetime.strptime(folder, "%Y%m%d").date().isoformat()
            if (
                not match
                or match[1].upper() != kind
                or match[2] != day[2:].replace("-", "")
            ):
                issues["filename_directory_mismatch"] += 1
                continue
            info = path.stat()
            records.append(
                {
                    "kind": kind,
                    "day": day,
                    "year": int(day[:4]),
                    "size_bytes": info.st_size,
                    "sha256": sha(path) if verify_bytes else None,
                }
            )
        except (OSError, ValueError):
            issues["unreadable_or_invalid_member"] += 1
    return records, issues


def _members(roots, verify_bytes):
    records, issues, seen = [], Counter(), set()
    for root in roots:
        if not Path(root).exists():
            continue
        safe(root)
        for path in sorted(Path(root).rglob("member-*.json")):
            try:
                record = read(path)
                identity = record.get("member_receipt_id")
                if identity != digest(
                    {k: v for k, v in record.items() if k != "member_receipt_id"}
                ):
                    raise ValueError("COVERAGE_MEMBER_SEAL_INVALID")
                day, code = _day(record.get("filename_date")), record.get("kind")
                blob_sha = record.get("member_sha256")
                if (
                    not day
                    or not isinstance(code, str)
                    or not SHA.fullmatch(str(blob_sha))
                ):
                    raise ValueError("COVERAGE_MEMBER_IDENTITY_INVALID")
                blob = safe(path.parent.parent / "blobs/sha256" / blob_sha)
                if not blob.is_file():
                    issues["receipt_without_local_blob"] += 1
                    continue
                if verify_bytes and sha(blob) != blob_sha:
                    raise ValueError("COVERAGE_MEMBER_BLOB_CHANGED")
                key = (code, day, blob_sha)
                if key not in seen:
                    seen.add(key)
                    records.append(
                        {
                            "kind": code,
                            "day": day,
                            "year": int(day[:4]),
                            "sha256": blob_sha,
                            "source_stage": record.get("source_stage", "UNKNOWN"),
                            "acquired_at": record.get("fetched_at"),
                            "receipt_sha": identity,
                        }
                    )
            except (OSError, ValueError, KeyError, TypeError):
                issues["invalid_member_receipt"] += 1
    return records, issues


def _raw_receipts(root, verify_bytes):
    records, issues = [], Counter()
    folder = safe(Path(root) / "receipts")
    if not folder.exists():
        return records, issues
    for path in sorted(folder.glob("*.json")):
        try:
            record = read(path)
            if record.get("receipt_sha") != digest(
                {k: v for k, v in record.items() if k != "receipt_sha"}
            ):
                raise ValueError("COVERAGE_RAW_RECEIPT_INVALID")
            blob = safe(record["raw_path"])
            if not blob.is_relative_to(safe(root)) or not blob.is_file():
                raise ValueError("COVERAGE_RAW_BLOB_MISSING")
            if verify_bytes and sha(blob) != record["raw_sha256"]:
                raise ValueError("COVERAGE_RAW_BLOB_CHANGED")
            records.append(
                {
                    k: record.get(k)
                    for k in (
                        "kind",
                        "variant",
                        "day",
                        "year",
                        "receipt_sha",
                        "raw_sha256",
                        "bytes",
                        "acquired_at",
                        "observed_at",
                        "source_url_sha256",
                        "raw_path",
                        "name",
                        "version_sha",
                        "last_modified",
                    )
                }
            )
        except (OSError, ValueError, KeyError, TypeError):
            issues["invalid_raw_receipt"] += 1
    return records, issues


def _member_identity(name, year):
    """Filename identity only; no date/field semantics are invented from content."""
    if (
        not isinstance(name, str)
        or any(ord(c) < 32 for c in name)
        or "\\" in name
        or ":" in name
        or name.startswith("/")
    ):
        return None, "UNSAFE_MEMBER_PATH"
    parts = name.split("/")
    if any(part in {".", "..", ""} for part in parts):
        return None, "UNSAFE_MEMBER_PATH"
    match = MEMBER_NAME.fullmatch(parts[-1])
    if not match:
        return None, "UNCLASSIFIED_MEMBER_NAME"
    code, stamp = match.groups()
    yy = int(stamp[:2])
    base = year - year % 100 + yy
    actual_year = min((base - 100, base, base + 100), key=lambda y: abs(y - year))
    try:
        day = dt.date(actual_year, int(stamp[2:4]), int(stamp[4:])).isoformat()
    except ValueError:
        return None, "INVALID_MEMBER_DATE"
    if actual_year != year:
        return None, "MEMBER_OUTSIDE_REQUESTED_YEAR"
    return {"kind": code.upper(), "day": day, "year": actual_year}, None


def _inspect_pack(path, requested_year, requested_day=None):
    """Read bounded ZIP/LZH members in memory/streams; write no extracted files."""
    result = {
        "status": "NOT_INVENTORIED",
        "format": None,
        "members": [],
        "rejected_members": {},
        "member_identity_basis": "ARCHIVE_MEMBER_BASENAME_KIND_AND_CALENDAR_DATE",
        "content_date_semantics_proven": False,
        "complete_year_proven": False,
    }
    reasons = Counter()
    try:
        with path.open("rb") as stream:
            magic = stream.read(8)
        if zipfile.is_zipfile(path):
            result["format"] = "ZIP"
            packed = zipfile.ZipFile(path)
            result["decoder"] = {"module": "zipfile", "file_sha": sha(zipfile.__file__)}
        elif len(magic) >= 7 and magic[2:5] in {b"-lh", b"-lz"} and magic[6:7] == b"-":
            result["format"] = "LZH"
            try:
                import lhafile
            except ImportError:
                result["status"] = "LZH_DECODER_UNAVAILABLE"
                return result
            packed = lhafile.Lhafile(str(path))
            result["decoder"] = {"module": "lhafile", "file_sha": sha(lhafile.__file__)}
        else:
            result["status"] = "ARCHIVE_FORMAT_UNCONFIRMED"
            return result
        try:
            entries = packed.infolist()
            if (
                len(entries) > PACK_MAX_MEMBERS
                or sum(e.file_size for e in entries) > PACK_MAX_TOTAL_BYTES
                or any(
                    e.file_size < 0 or e.file_size > PACK_MAX_MEMBER_BYTES
                    for e in entries
                )
            ):
                raise ValueError("PACK_SIZE_LIMIT")
            names = [e.filename for e in entries]
            if len(names) != len(set(names)):
                raise ValueError("PACK_DUPLICATE_MEMBER_NAME")
            for entry in entries:
                name = entry.filename
                if name.endswith("/"):
                    continue
                if result["format"] == "ZIP" and (
                    entry.flag_bits & 1 or stat.S_ISLNK(entry.external_attr >> 16)
                ):
                    reasons["ENCRYPTED_OR_SYMLINK_MEMBER"] += 1
                    continue
                identity, reason = _member_identity(name, requested_year)
                if (
                    identity
                    and requested_day is not None
                    and identity["day"] != requested_day
                ):
                    identity, reason = None, "MEMBER_OUTSIDE_REQUESTED_DAY"
                if reason:
                    reasons[reason] += 1
                    continue
                hasher, size, lines = hashlib.sha256(), 0, 0
                if result["format"] == "ZIP":
                    with packed.open(entry) as member:
                        while chunk := member.read(1024**2):
                            size += len(chunk)
                            if size > PACK_MAX_MEMBER_BYTES:
                                raise ValueError("PACK_MEMBER_SIZE_LIMIT")
                            hasher.update(chunk)
                            lines += chunk.count(b"\n")
                else:
                    chunk = packed.read(name)
                    size = len(chunk)
                    if size > PACK_MAX_MEMBER_BYTES:
                        raise ValueError("PACK_MEMBER_SIZE_LIMIT")
                    hasher.update(chunk)
                    lines = chunk.count(b"\n")
                if size != entry.file_size:
                    raise ValueError("PACK_MEMBER_LENGTH_CHANGED")
                result["members"].append(
                    {
                        **identity,
                        "member_sha256": hasher.hexdigest(),
                        "member_name_sha256": hashlib.sha256(name.encode()).hexdigest(),
                        "bytes": size,
                        "newline_count": lines,
                        "record_layout_validated": False,
                    }
                )
            result["status"] = (
                "MEMBERS_INVENTORIED"
                if not reasons
                else "MEMBERS_INVENTORIED_WITH_REJECTIONS"
            )
            result["entry_count"] = len(entries)
            result["rejected_members"] = dict(reasons)
            return result
        finally:
            close = getattr(packed, "close", None)
            if close:
                close()
            elif getattr(packed, "fp", None) is not None:
                packed.fp.close()
    except Exception as error:
        # Neither decoder exception text nor private member names are published.
        return {
            **result,
            "status": "ARCHIVE_INVENTORY_FAILED",
            "error_type": type(error).__name__,
            "members": [],
            "rejected_members": dict(reasons),
        }


def _pack_inventory(raw):
    sources = defaultdict(list)
    for receipt in raw:
        if (
            receipt["variant"] in {"archive", "daily"}
            and type(receipt.get("year")) is int
        ):
            sources[
                (
                    receipt["raw_sha256"],
                    receipt["year"],
                    receipt["variant"],
                    receipt["day"],
                )
            ].append(receipt)
    packages, members = [], []
    for (blob_sha, year, variant, day), observations in sorted(sources.items()):
        first = observations[0]
        path = safe(first["raw_path"])
        if sha(path) != blob_sha:
            packages.append(
                {
                    "status": "ARCHIVE_CAS_SHA_MISMATCH",
                    "raw_sha256": blob_sha,
                    "requested_year": year,
                    "source_variant": variant,
                    "source_pack_kinds": sorted({r["kind"] for r in observations}),
                    "members": [],
                    "complete_year_proven": False,
                }
            )
            continue
        inventory = _inspect_pack(path, year, day if variant == "daily" else None)
        package = {
            **inventory,
            "raw_sha256": blob_sha,
            "raw_path": str(path),
            "raw_bytes": path.stat().st_size,
            "requested_year": year,
            "requested_day": day,
            "source_variant": variant,
            "source_pack_kinds": sorted({r["kind"] for r in observations}),
            "receipt_shas": sorted(r["receipt_sha"] for r in observations),
            "source_url_shas": sorted({r["source_url_sha256"] for r in observations}),
            "first_acquired_at": min(r["acquired_at"] for r in observations),
            "last_acquired_at": max(r["acquired_at"] for r in observations),
            "raw_cas_bytes_verified": True,
            "source_type": "YEAR_PACK_OBSERVED_NOW_HISTORICAL_REVISED"
            if variant == "archive"
            else "DIRECT_DAILY_DELIVERY_OBSERVED_NOW",
            "historical_point_in_time_proven": False,
        }
        packages.append(package)
        for member in inventory["members"]:
            members.append(
                {
                    **member,
                    "source_pack_sha256": blob_sha,
                    "source_pack_kinds": package["source_pack_kinds"],
                    "source_format": inventory["format"],
                    "source_variant": variant,
                }
            )
    return packages, members


def _range(days):
    days = sorted(set(d for d in days if d))
    return {
        "first_day": days[0] if days else None,
        "last_day": days[-1] if days else None,
        "distinct_days": len(days),
    }


def _contained_summary(rows):
    days = {r["day"] for r in rows}
    return {
        "distinct_kind_day_sha_versions": len(
            {(r["kind"], r["day"], r["member_sha256"]) for r in rows}
        ),
        "source_pack_shas": sorted({r["source_pack_sha256"] for r in rows}),
        "source_pack_kinds": sorted({k for r in rows for k in r["source_pack_kinds"]}),
        "formats": dict(Counter(r["source_format"] for r in rows)),
        "days": sorted(days),
        **_range(days),
        "date_basis": "ARCHIVE_MEMBER_FILENAME_ONLY",
        "record_layout_validated": False,
        "complete_year_proven": False,
    }


def _api_summary(jobs):
    groups = defaultdict(list)
    for job in jobs:
        scope = job["scope"]
        start, end = _day(job.get("start_day")), _day(job.get("end_day"))
        year = (
            int(start[:4])
            if scope == "history" and start and end and start[:4] == end[:4]
            else None
        )
        groups[(job["endpoint"], scope, year)].append(job)
    return [
        {
            "endpoint": endpoint,
            "scope": scope,
            "year": year,
            "planned_jobs": len(rows),
            "statuses": dict(Counter(r["status"] for r in rows)),
            "complete_jobs": sum(r["status"] == "COMPLETE" for r in rows),
            "reported_rows_complete_jobs": sum(
                r["row_count"]
                for r in rows
                if r["status"] == "COMPLETE" and type(r.get("row_count")) is int
            ),
            "complete_job_intervals": [
                {
                    "start_day": r.get("start_day"),
                    "end_day": r.get("end_day"),
                    "row_count": r.get("row_count"),
                }
                for r in rows
                if r["status"] == "COMPLETE"
            ],
            "historical_point_in_time_proven": False,
            "year_rows_allocation_proven": year is not None,
            "missing_or_unsupported": "UNKNOWN",
        }
        for (endpoint, scope, year), rows in sorted(
            groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2] or 0)
        )
    ]


def _api_documented_baseline(observed, jobs):
    from .api_catalog import HISTORY

    observed = observed.astimezone(dt.timezone(dt.timedelta(hours=9)))

    def year_status(endpoint, year):
        rows = [
            r
            for r in jobs
            if r["endpoint"] == endpoint
            and r["scope"] == "history"
            and str(r.get("start_day", ""))[:4] == str(year)
            and str(r.get("end_day", ""))[:4] == str(year)
        ]
        complete = [r for r in rows if r["status"] == "COMPLETE"]
        return {
            "status": "OBSERVED_PERIOD_CAPTURES_NOT_FULL_YEAR"
            if complete
            else "NO_API_CAPTURE",
            "planned_jobs": len(rows),
            "complete_jobs": len(complete),
            "reported_rows_complete_jobs": sum(
                r["row_count"] for r in complete if type(r.get("row_count")) is int
            ),
            "availability_unverified": True,
        }

    return [
        {
            "endpoint": endpoint,
            "scope": "history",
            "documented_first_date": spec.first_date.isoformat(),
            "first_date_basis": spec.first_date_basis,
            "documentation_url": spec.documentation_url,
            "documented_max_range_days": spec.max_range_days,
            "documented_response_limit": spec.limit,
            "planning_window_days": spec.span_days,
            "planning_window_basis": spec.span_basis,
            "expected_baseline_by_year": [
                {
                    "year": year,
                    "from": max(spec.first_date, dt.date(year, 1, 1)).isoformat(),
                    "through": min(observed.date(), dt.date(year, 12, 31)).isoformat(),
                    "basis": "DOCUMENTED_QUERY_COVERAGE_NOT_OBSERVED_ROWS",
                    **year_status(endpoint, year),
                }
                for year in range(spec.first_date.year, observed.year + 1)
            ],
            "jobs_materialized_by_this_report": False,
            "account_access_proven": False,
            "nonempty_or_complete_year_proven": False,
        }
        for endpoint, spec in sorted(HISTORY.items())
    ]


def build_report(
    *,
    legacy_root=ROOT / "artifacts/jrdb",
    archive_root=BASE / "raw",
    catalog_db=BASE / "catalog.sqlite3",
    api_db=BASE / "api-jobs.sqlite3",
    member_roots=MEMBER_ROOTS,
    jrdb_rows=None,
    database_profile=None,
    verify_bytes=False,
    api_enabled=False,
    as_of=None,
):
    observed = as_of or dt.datetime.now(dt.UTC)
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise ValueError("COVERAGE_AWARE_TIMESTAMP_REQUIRED")
    legacy, legacy_issues = _legacy(legacy_root, verify_bytes)
    members, member_issues = _members(member_roots, verify_bytes)
    raw, raw_issues = _raw_receipts(archive_root, verify_bytes)
    packages, pack_members = _pack_inventory(raw)
    queue_rows, catalog_proof = _sql_rows(
        catalog_db,
        "SELECT url,kind,variant,day,year,last_attempt,last_success,outcome,receipt_sha FROM targets ORDER BY kind,variant,year,day,url",
    )
    jobs, api_proof = _sql_rows(
        api_db,
        "SELECT job_id,endpoint,scope,start_day,end_day,status,row_count,last_attempt,receipt_sha FROM jobs ORDER BY endpoint,scope,start_day,end_day,job_id",
    )
    if jrdb_rows is None:
        jrdb_rows = load_database_rows(database_profile) if database_profile else []
        database_status = (
            "READ_ONLY_JRDB_FILES_QUERY" if database_profile else "NOT_REQUESTED"
        )
    else:
        database_status = "PROVIDED_JRDB_FILES_METADATA"
    db = []
    for item in jrdb_rows:
        day = _day(item.get("data_date"))
        if day:
            db.append({**item, "day": day, "year": int(day[:4])})
    keys = {
        (r["kind"], r["year"])
        for source in (legacy, members, raw, db, queue_rows, pack_members)
        for r in source
        if r.get("year") is not None and r.get("variant") != "index"
    }
    annual = []
    for kind, year in sorted(keys):

        def select(rows):
            return [r for r in rows if r.get("kind") == kind and r.get("year") == year]

        physical, research, captures, registered, advertised, contained = map(
            select, (legacy, members, raw, db, queue_rows, pack_members)
        )
        advertised = [r for r in advertised if r["variant"] != "index"]
        daily = [r for r in advertised if r["variant"] == "daily"]
        archives = [r for r in advertised if r["variant"] == "archive"]
        local_days = {r["day"] for r in physical + research}
        year_contained = [r for r in contained if r["source_variant"] == "archive"]
        direct_contained = [r for r in contained if r["source_variant"] == "daily"]
        pack_days = {r["day"] for r in year_contained}
        direct_days = {r["day"] for r in direct_contained}
        advertised_days = {r["day"] for r in daily if r["day"]}
        by_variant = {
            variant: {
                "advertised_targets": len(rows),
                "targets_with_successful_capture": sum(
                    bool(r["last_success"]) for r in rows
                ),
                "advertised_not_yet_captured": sum(not r["last_success"] for r in rows),
                "outcomes": dict(
                    Counter(r["outcome"] or "QUEUED_NOT_ATTEMPTED" for r in rows)
                ),
            }
            for variant in sorted({r["variant"] for r in advertised})
            if (rows := [r for r in advertised if r["variant"] == variant])
        }
        annual.append(
            {
                "kind": kind,
                "year": year,
                "legacy_physical_members": {
                    "paths": len(physical),
                    "bytes": sum(r["size_bytes"] for r in physical),
                    **_range(r["day"] for r in physical),
                },
                "research_member_originals": {
                    "distinct_kind_day_sha_versions": len(research),
                    "source_stages": dict(Counter(r["source_stage"] for r in research)),
                    **_range(r["day"] for r in research),
                },
                "local_member_delivery_days": _range(
                    local_days | pack_days | direct_days
                ),
                "jrdb_files": {
                    "registered_versions": len(registered),
                    "statuses": dict(Counter(r["status"] for r in registered)),
                    "variants": dict(Counter(r["variant"] for r in registered)),
                    **_range(r["day"] for r in registered),
                },
                "archive200_raw_payloads": {
                    "response_receipts": len(captures),
                    "distinct_response_bytes": len({r["raw_sha256"] for r in captures}),
                    "variants": dict(Counter(r["variant"] for r in captures)),
                    "contains_verified_per_family_day_members": bool(contained),
                },
                "annual_pack_payloads_saved": len(
                    {r["raw_sha256"] for r in captures if r["variant"] == "archive"}
                ),
                "year_pack_contained_members": _contained_summary(year_contained),
                "direct_daily_contained_members": _contained_summary(direct_contained),
                "year_pack_missing_advertised_daily_dates": sorted(
                    advertised_days - pack_days
                ),
                "advertised_targets": by_variant,
                "advertised_daily_dates_without_local_extracted_member": sorted(
                    advertised_days - local_days
                ),
                "advertised_daily_dates_without_local_member_bytes": sorted(
                    advertised_days - local_days - pack_days - direct_days
                ),
                "advertised_daily_distinct_dates": len(advertised_days),
                "advertised_year_pack_targets": len(archives),
                "complete_year_proven": False,
                "unsupported_or_never_published": "UNKNOWN",
                "historical_point_in_time_proven": False,
            }
        )
    kinds = sorted(set(KINDS) | {r["kind"] for r in annual})
    summary = []
    for kind in kinds:
        rows = [r for r in annual if r["kind"] == kind]
        stored = [
            r
            for r in rows
            if r["legacy_physical_members"]["paths"]
            or r["research_member_originals"]["distinct_kind_day_sha_versions"]
            or r["archive200_raw_payloads"]["response_receipts"]
            or r["year_pack_contained_members"]["distinct_kind_day_sha_versions"]
            or r["direct_daily_contained_members"]["distinct_kind_day_sha_versions"]
        ]
        summary.append(
            {
                "kind": kind,
                "observed_years": [r["year"] for r in rows],
                "years_with_local_raw_or_member": [r["year"] for r in stored],
                "legacy_paths": sum(
                    r["legacy_physical_members"]["paths"] for r in rows
                ),
                "research_member_versions": sum(
                    r["research_member_originals"]["distinct_kind_day_sha_versions"]
                    for r in rows
                ),
                "raw200_response_receipts": sum(
                    r["archive200_raw_payloads"]["response_receipts"] for r in rows
                ),
                "year_packs_saved": sum(r["annual_pack_payloads_saved"] for r in rows),
                "pack_member_versions": sum(
                    r["year_pack_contained_members"]["distinct_kind_day_sha_versions"]
                    for r in rows
                ),
                "direct_daily_member_versions": sum(
                    r["direct_daily_contained_members"][
                        "distinct_kind_day_sha_versions"
                    ]
                    for r in rows
                ),
                "status": "LOCAL_DATA_OBSERVED"
                if stored
                else "ADVERTISED_NOT_SAVED"
                if rows
                else "NO_EVIDENCE_IN_AUDITED_SOURCES",
                "complete_years": [],
            }
        )
    body = {
        "schema_version": "jrdb-annual-coverage200-v2",
        "status": "READ_ONLY_INVENTORY",
        "current_collection_scope": "MEMBER_SITE_ONLY"
        if not api_enabled
        else "MEMBER_SITE_AND_API",
        "observed_at": observed.astimezone(dt.UTC).isoformat(),
        "snapshot_consistency": "PER_SOURCE_READ_ONLY_SNAPSHOTS_NOT_GLOBAL_ATOMIC",
        "annual": annual,
        "kind_summary": summary,
        "annual_pack_inventory": [
            p for p in packages if p["source_variant"] == "archive"
        ],
        "daily_delivery_inventory": [
            p for p in packages if p["source_variant"] == "daily"
        ],
        "api": {
            "enabled_in_current_scope": api_enabled,
            "current_scope_status": "IN_SCOPE"
            if api_enabled
            else "DISABLED_NOT_APPLICABLE_MEMBER_SITE_ONLY",
            "past_attempts_preserved": True,
            "source": api_proof,
            "jobs": len(jobs),
            "statuses": dict(Counter(r["status"] for r in jobs)),
            "endpoint_scope_year": _api_summary(jobs),
            "documented_history_baseline": _api_documented_baseline(observed, jobs),
            "authorization_or_catalog_completeness_proven": False,
        },
        "sources": {
            "legacy_root": str(Path(legacy_root).absolute()),
            "research_receipt_roots": [str(Path(p).absolute()) for p in member_roots],
            "raw_root": str(Path(archive_root).absolute()),
            "catalog": catalog_proof,
            "jrdb_files": {
                "status": database_status,
                "registered_versions": len(db),
                "selected_rows_sha": digest(db),
            },
            "raw200_metadata_indexes": sum(r["variant"] == "index" for r in raw),
            "advertised_metadata_indexes": sum(
                r["variant"] == "index" for r in queue_rows
            ),
            "issues": {
                "legacy": dict(legacy_issues),
                "research": dict(member_issues),
                "raw200": dict(raw_issues),
            },
            "member_bytes_rehashed": verify_bytes,
            "archive200_bytes_rehashed": verify_bytes,
        },
        "interpretation": [
            "Counts describe observed local files, receipts, registered metadata or advertised targets; they are different units and must not be summed as unique files.",
            "Advertised not yet captured counts exact queue targets only. Existing extracted members do not prove that an advertised ZIP/version was acquired.",
            "Saved year-pack member hashes and valid basename dates are inventoried without extracting files. These filename dates are not proof of record semantics or complete calendar-year coverage.",
            "HTTP404, EMPTY_RESPONSE, no local file and absent catalog entry do not prove unsupported years or data never published.",
            "Current/master API captures are not history coverage; multi-year API job row_count cannot be allocated to individual years.",
            "Recently acquired revised historical data does not prove historical pre-race availability; no historical PIT or training readiness is asserted.",
        ],
        "producer": {"path": str(Path(__file__).resolve()), "file_sha": sha(__file__)},
        "HTTP_requests": 0,
        "business_writes": 0,
        "new_fits": 0,
    }
    return {**body, "report_sha": digest(body)}


def markdown(report):
    lines = [
        "# JRDB 保存状況",
        "",
        "会員サイトの既存原本・配信キュー・年度パックを別単位で集計。完全年度・学習可能性・過去の発走前利用可能性は未証明。",
        "",
        "| 種別 | 保存を確認した年度 | 既存ファイル | 研究原本の版 | 新収集の応答原本 | 保存年度パック | パック内原本の版 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["kind_summary"]:
        years = row["years_with_local_raw_or_member"]
        years = f"{min(years)}–{max(years)} ({len(years)}年度)" if years else "未確認"
        lines.append(
            f"| {row['kind']} | {years} | {row['legacy_paths']} | {row['research_member_versions']} | {row['raw200_response_receipts']} | {row['year_packs_saved']} | {row['pack_member_versions']} |"
        )
    lines.extend(
        [
            "",
            "年度間に欠落があり得るため、詳細年度一覧はJSONの annual を参照。APIは scope=history/current/master を分離し、EMPTY_RESPONSEや404を未提供と断定しない。",
            "",
        ]
    )
    lines.extend(
        [
            "## 保存年度パックの実内容",
            "",
            "圧縮原本のSHAを照合し、ZIP/LZH内のファイル名の日付と実バイトのSHAを検査。未展開・レコード定義未検証。開催日数との一致だけでは完全年度と判定しない。",
            "",
            "| 配信パック種別 | 年度 | 形式 | 内容検査 | 確認した種別とファイル数 |",
            "|---|---:|---|---|---|",
        ]
    )
    for pack in report["annual_pack_inventory"]:
        kinds = Counter(r["kind"] for r in pack["members"])
        lines.append(
            f"| {','.join(pack['source_pack_kinds'])} | {pack['requested_year']} | {pack.get('format') or '未確認'} | {pack['status']} | {', '.join(f'{k}:{n}' for k, n in sorted(kinds.items())) or '未確認'} |"
        )
    lines.append("")
    if not report["api"]["enabled_in_current_scope"]:
        lines.extend(
            [
                f"APIは利用者指定により停止・今回の収集対象外。過去のジョブ{report['api']['jobs']}件の記録はJSONに保持。API未取得年度を会員サイト収集の不足件数には加算しない。",
                "",
            ]
        )
        return "\n".join(lines)
    lines.extend(
        [
            "## API履歴の公表範囲と保存状況",
            "",
            "公表された照会下限であり、会員権限・各年の実データ提供や欠損なしを証明しない。current/masterは年度履歴に含めない。",
            "",
            "| endpoint | 公表照会下限 | 対象最終年 | 完了ジョブ | 未保存年度 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for spec in report["api"]["documented_history_baseline"]:
        years = spec["expected_baseline_by_year"]
        lines.append(
            f"| {spec['endpoint']} | {spec['documented_first_date']} | {years[-1]['year'] if years else '—'} | {sum(y['complete_jobs'] for y in years)} | {sum(y['status'] == 'NO_API_CAPTURE' for y in years)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_document(raw, out):
    out = safe(out)
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".coverage-", dir=out.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, out)
        directory = os.open(out.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return out


def write_report(report, out):
    return _write_document(
        json.dumps(
            report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        ).encode()
        + b"\n",
        out,
    )


def write_markdown(report, out):
    return _write_document(markdown(report).encode(), out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "coverage.json")
    parser.add_argument("--database-profile", type=Path)
    parser.add_argument("--verify-bytes", action="store_true")
    parser.add_argument("--api-in-scope", action="store_true")
    args = parser.parse_args()
    report = build_report(
        database_profile=args.database_profile,
        verify_bytes=args.verify_bytes,
        api_enabled=args.api_in_scope,
    )
    path = write_report(report, args.out)
    write_markdown(report, args.out.with_suffix(".md"))
    print(
        json.dumps(
            {
                "status": report["status"],
                "report_file_sha": sha(path),
                "annual_rows": len(report["annual"]),
                "kinds": len(report["kind_summary"]),
                "api_jobs": report["api"]["jobs"],
            }
        )
    )


if __name__ == "__main__":
    main()
