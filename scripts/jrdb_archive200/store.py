"""Private immutable HTTP payloads, independent of decoders and business writers.

The store accepts only response bytes and hashed source identities. It neither
fetches nor classifies a result as formal, and metadata HTML remains opaque.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

VERSION = "jrdb-private-raw200-v1"
SHA = re.compile(r"[a-f0-9]{64}")
VARIANTS = {"index", "archive", "daily", "intraday", "venue_e", "venue_w", "venue_l"}


class ArchiveStoreError(ValueError):
    """Only fixed local codes; private data never enters exception messages."""


def require(value, reason):
    if not value:
        raise ArchiveStoreError(reason)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def timestamp(value):
    try:
        value = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
        require(
            isinstance(value, dt.datetime)
            and value.tzinfo is not None
            and value.utcoffset() is not None,
            "RAW200_AWARE_TIMESTAMP_REQUIRED",
        )
        return value.astimezone(dt.UTC).isoformat()
    except (TypeError, ValueError, OverflowError):
        raise ArchiveStoreError("RAW200_AWARE_TIMESTAMP_REQUIRED") from None


def regular_tree(path):
    require(
        not any(p.is_symlink() for p in (path, *path.parents)), "RAW200_SYMLINK_REFUSED"
    )


def target_identity(target):
    require(
        isinstance(target, dict)
        and set(target)
        <= {"kind", "variant", "day", "data_date", "year", "source_url_sha"},
        "RAW200_TARGET_FIELDS_INVALID",
    )
    kind, variant = target.get("kind"), target.get("variant")
    require(
        isinstance(kind, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{1,19}", kind),
        "RAW200_KIND_INVALID",
    )
    require(variant in VARIANTS, "RAW200_VARIANT_INVALID")
    day = target.get("day", target.get("data_date"))
    if "day" in target and "data_date" in target:
        require(target["day"] == target["data_date"], "RAW200_DAY_CONFLICT")
    if day is not None:
        try:
            day = day if type(day) is dt.date else dt.date.fromisoformat(day)
        except (TypeError, ValueError):
            raise ArchiveStoreError("RAW200_DAY_INVALID") from None
        require(type(day) is dt.date, "RAW200_DAY_INVALID")
    year = target.get("year")
    require(
        year is None or type(year) is int and 1900 <= year <= 2199,
        "RAW200_YEAR_INVALID",
    )
    require(day is None or year is None or day.year == year, "RAW200_YEAR_DAY_CONFLICT")
    if variant == "archive":
        require(year is not None and day is None, "RAW200_ARCHIVE_YEAR_REQUIRED")
    elif variant != "index":
        require(day is not None, "RAW200_DELIVERY_DAY_REQUIRED")
    source = target.get("source_url_sha")
    require(source is None or SHA.fullmatch(str(source)), "RAW200_SOURCE_SHA_INVALID")
    return {
        "kind": kind,
        "variant": variant,
        "day": day.isoformat() if day else None,
        "year": year if year is not None else day.year if day else None,
    }


class ArchiveStore:
    def __init__(self, root):
        original = Path(root).expanduser()
        require(original.is_absolute(), "RAW200_ABSOLUTE_ROOT_REQUIRED")
        regular_tree(original)
        require(not original.exists() or original.is_dir(), "RAW200_DIRECTORY_REQUIRED")
        self.root = original.absolute()
        self.store = ArtifactStore(self.root)
        regular_tree(self.root)

    @contextmanager
    def _lock(self):
        regular_tree(self.root)
        path = self.root / ".archive-store.lock"
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            require(
                stat.S_ISREG(info.st_mode)
                and info.st_nlink == 1
                and info.st_uid == os.getuid()
                and stat.S_IMODE(info.st_mode) == 0o600,
                "RAW200_LOCK_INVALID",
            )
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _check_file(self, path):
        regular_tree(path)
        require(
            path.is_relative_to(self.root) and path.is_file(),
            "RAW200_PRIVATE_FILE_REQUIRED",
        )
        info = path.stat()
        require(
            info.st_uid == os.getuid()
            and info.st_nlink == 1
            and stat.S_IMODE(info.st_mode) == 0o600,
            "RAW200_PRIVATE_MODE_REQUIRED",
        )
        return path.read_bytes()

    def put_response(self, target, response, observed_clock):
        identity = target_identity(target)
        raw = response.raw
        require(type(raw) is bytes, "RAW200_BYTES_REQUIRED")
        source = response.url_sha256
        require(
            isinstance(source, str) and SHA.fullmatch(source),
            "RAW200_SOURCE_SHA_INVALID",
        )
        require(
            target.get("source_url_sha") in (None, source), "RAW200_SOURCE_SHA_CONFLICT"
        )
        response_name = response.name
        directory_index = identity["variant"] == "index" and response_name == ""
        name = "index.html" if directory_index else response_name
        require(
            isinstance(name, str)
            and re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", name)
            and name not in {".", ".."},
            "RAW200_FILENAME_INVALID",
        )
        acquired = timestamp(response.fetched_at)
        observed = timestamp(
            observed_clock() if callable(observed_clock) else observed_clock
        )
        require(
            dt.datetime.fromisoformat(acquired) <= dt.datetime.fromisoformat(observed),
            "RAW200_OBSERVATION_BEFORE_ACQUISITION",
        )
        last_modified = getattr(response, "last_modified", None)
        declared_length = getattr(response, "content_length", None)
        require(
            declared_length is None
            or type(declared_length) is int
            and declared_length >= 0,
            "RAW200_CONTENT_LENGTH_INVALID",
        )
        raw_sha = hashlib.sha256(raw).hexdigest()
        body = {
            "schema_version": VERSION,
            "status": "RAW_CAPTURED",
            "target": identity,
            **identity,
            "target_sha": digest(identity),
            "source_url_sha256": source,
            "raw_sha256": raw_sha,
            "raw_path": str(self.root / "blobs/sha256" / raw_sha),
            "bytes": len(raw),
            "name": name,
            "response_name": response_name,
            "name_basis": "DERIVED_DIRECTORY_INDEX"
            if directory_index
            else "RESPONSE_BASENAME",
            "acquired_at": acquired,
            "fetched_at": acquired,
            "observed_at": observed,
            "last_modified": timestamp(last_modified)
            if last_modified is not None
            else None,
            "http_content_length": declared_length,
            "version_sha": digest({"target": identity, "raw_sha256": raw_sha}),
            "edition": "UNCLASSIFIED_RAW",
            "publication_time_proven": False,
            "decoded": False,
            "business_applied": False,
        }
        record = {**body, "receipt_sha": digest(body)}
        relative = Path("receipts") / (record["receipt_sha"] + ".json")
        with self._lock():
            require(self.store.put_blob(raw) == raw_sha, "RAW200_CAS_SHA_INVALID")
            self._check_file(Path(body["raw_path"]))
            path = self.store.write_json(relative, record)
            receipt_raw = self._check_file(path)
            require(json.loads(receipt_raw) == record, "RAW200_RECEIPT_CHANGED")
        return {
            **record,
            "receipt_path": str(path),
            "receipt_file_sha": hashlib.sha256(receipt_raw).hexdigest(),
        }

    def receipts(self):
        """Read and verify the immutable inventory; never infer absent deliveries."""
        regular_tree(self.root)
        lock = self.root / ".archive-store.lock"
        regular_tree(lock)
        if lock.exists():
            fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                info = os.fstat(fd)
                require(
                    stat.S_ISREG(info.st_mode)
                    and info.st_nlink == 1
                    and info.st_uid == os.getuid()
                    and stat.S_IMODE(info.st_mode) == 0o600,
                    "RAW200_LOCK_INVALID",
                )
                fcntl.flock(fd, fcntl.LOCK_SH)
                return self._receipts()
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
        return self._receipts()

    def _receipts(self):
        folder = self.root / "receipts"
        regular_tree(folder)
        records = []
        if not folder.exists():
            return records
        for path in sorted(folder.glob("*.json")):
            raw = self._check_file(path)
            record = self.store.read_json(path)
            require(
                record.get("schema_version") == VERSION
                and record.get("receipt_sha")
                == digest({k: v for k, v in record.items() if k != "receipt_sha"})
                and path.name == record["receipt_sha"] + ".json",
                "RAW200_RECEIPT_INVALID",
            )
            require(
                target_identity(record["target"]) == record["target"]
                and digest(record["target"]) == record["target_sha"],
                "RAW200_RECEIPT_TARGET_INVALID",
            )
            require(
                record["raw_path"]
                == str(self.root / "blobs/sha256" / record["raw_sha256"])
                and record["version_sha"]
                == digest(
                    {"target": record["target"], "raw_sha256": record["raw_sha256"]}
                ),
                "RAW200_RECEIPT_BLOB_BINDING_INVALID",
            )
            blob = self._check_file(Path(record["raw_path"]))
            require(
                hashlib.sha256(blob).hexdigest() == record["raw_sha256"]
                and len(blob) == record["bytes"],
                "RAW200_BLOB_CHANGED",
            )
            records.append(
                {
                    **record,
                    "receipt_path": str(path),
                    "receipt_file_sha": hashlib.sha256(raw).hexdigest(),
                }
            )
        return records

    def coverage(self):
        """Content-free observed coverage; not a claim of catalog completeness."""
        records = self.receipts()
        by_kind = defaultdict(list)
        for record in records:
            by_kind[record["kind"]].append(record)
        return {
            "schema_version": VERSION,
            "status": "OBSERVED_RAW_COVERAGE",
            "receipts": len(records),
            "unique_blobs": len({r["raw_sha256"] for r in records}),
            "unique_targets": len({r["target_sha"] for r in records}),
            "bytes_unique": sum(
                {r["raw_sha256"]: r["bytes"] for r in records}.values()
            ),
            "catalog_completeness_proven": False,
            "by_kind": {
                kind: {
                    "receipts": len(rows),
                    "unique_targets": len({r["target_sha"] for r in rows}),
                    "versions": len({r["version_sha"] for r in rows}),
                    "variants": dict(Counter(r["variant"] for r in rows)),
                    "first_acquired_at": min(r["acquired_at"] for r in rows),
                    "last_acquired_at": max(r["acquired_at"] for r in rows),
                    "days": sorted({r["day"] for r in rows if r["day"] is not None}),
                }
                for kind, rows in sorted(by_kind.items())
            },
        }
