"""Read saved JRDB originals for an offline candidate projection.

The adapters do not fetch, extract files, open a database, or instantiate a store
that can create directories. Recorded acquisition/readiness timestamps describe
these captures, never an inferred historical publication time.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
import datetime as dt
import hashlib
from pathlib import Path
import re
import stat
import zipfile

from horseracing_scrape.jrdb.research179.receipts import digest as research_digest

from . import coverage
from .store import VERSION, digest, target_identity, timestamp

SHA = re.compile(r"[a-f0-9]{64}")
VENUE_NAME = re.compile(r"TYB_([EWL])\.txt", re.I)


@dataclass(frozen=True)
class Member:
    kind: str
    day: dt.date
    raw: bytes
    source_id: str
    variant: str
    acquired_at: str | None
    available_at: str | None
    raw_sha256: str


class CandidateSourceError(ValueError):
    """Fixed local reasons only; no supplier values or filenames are exposed."""


def _require(value, reason):
    if not value:
        raise CandidateSourceError(reason)


def _safe(path):
    path = Path(path).absolute()
    _require(".." not in path.parts, "CANDIDATE_SOURCE_PATH_INVALID")
    try:
        return coverage.safe(path)
    except (OSError, ValueError):
        raise CandidateSourceError("CANDIDATE_SOURCE_PATH_INVALID") from None


def _regular(path):
    path = _safe(path)
    _require(path.is_file(), "CANDIDATE_SOURCE_FILE_REQUIRED")
    return path


def _read(path):
    try:
        value = coverage.read(_regular(path))
        _require(isinstance(value, dict), "CANDIDATE_SOURCE_JSON_OBJECT_REQUIRED")
        return value
    except (OSError, ValueError, TypeError):
        raise CandidateSourceError("CANDIDATE_SOURCE_JSON_INVALID") from None


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _sealed(value, field, *, research=False):
    _require(
        SHA.fullmatch(str(value.get(field))) is not None,
        "CANDIDATE_SOURCE_SEAL_REQUIRED",
    )
    try:
        actual = (research_digest if research else digest)(
            {k: v for k, v in value.items() if k != field}
        )
    except (ValueError, TypeError):
        raise CandidateSourceError("CANDIDATE_SOURCE_SEAL_INVALID") from None
    _require(value[field] == actual, "CANDIDATE_SOURCE_SEAL_CHANGED")
    return value


def _time(value):
    try:
        return timestamp(value)
    except (ValueError, TypeError):
        raise CandidateSourceError("CANDIDATE_SOURCE_TIMESTAMP_INVALID") from None


def _blob(path, expected):
    _require(SHA.fullmatch(str(expected)) is not None, "CANDIDATE_SOURCE_SHA_REQUIRED")
    path = _regular(path)
    _require(
        path.stat().st_size <= coverage.PACK_MAX_TOTAL_BYTES,
        "CANDIDATE_SOURCE_SIZE_LIMIT",
    )
    _require(coverage.sha(path) == expected, "CANDIDATE_SOURCE_BYTES_CHANGED")
    return path


def _identity(name, year, day=None, *, venue=None):
    if venue is not None:
        match = VENUE_NAME.fullmatch(name)
        if match is not None:
            _require(
                match[1].lower() == venue.removeprefix("venue_") and day is not None,
                "CANDIDATE_VENUE_IDENTITY_CHANGED",
            )
            return "TYB", day
    identity, reason = coverage._member_identity(name, year)
    if reason == "UNCLASSIFIED_MEMBER_NAME":
        return None
    _require(identity is not None, "CANDIDATE_MEMBER_IDENTITY_INVALID")
    actual_day = dt.date.fromisoformat(identity["day"])
    _require(day is None or day == actual_day, "CANDIDATE_MEMBER_DAY_CHANGED")
    return identity["kind"], actual_day


def _read_pack(path, *, year, day, kinds, names=None, venue=None):
    """Yield bounded members without materializing a whole annual pack in memory."""
    path = _regular(path)
    with path.open("rb") as stream:
        magic = stream.read(8)
    is_zip = zipfile.is_zipfile(path)
    if is_zip:
        packed = zipfile.ZipFile(path)
    else:
        _require(
            len(magic) >= 7 and magic[2:5] in {b"-lh", b"-lz"} and magic[6:7] == b"-",
            "CANDIDATE_ARCHIVE_FORMAT_INVALID",
        )
        try:
            import lhafile
        except ImportError:
            raise CandidateSourceError("CANDIDATE_LZH_DECODER_UNAVAILABLE") from None
        packed = lhafile.Lhafile(str(path))
    try:
        entries = packed.infolist()
        _require(
            len(entries) <= coverage.PACK_MAX_MEMBERS
            and sum(e.file_size for e in entries) <= coverage.PACK_MAX_TOTAL_BYTES
            and all(0 <= e.file_size <= coverage.PACK_MAX_MEMBER_BYTES for e in entries)
            and len({e.filename for e in entries}) == len(entries),
            "CANDIDATE_ARCHIVE_BOUNDS_OR_DUPLICATES_INVALID",
        )
        for entry in entries:
            name = entry.filename
            if name.endswith("/"):
                continue
            # Even irrelevant entries cannot conceal a traversal or a link.
            _require(
                isinstance(name, str)
                and not name.startswith("/")
                and not any(x in {"", ".", ".."} for x in name.split("/"))
                and "\\" not in name
                and ":" not in name
                and not any(ord(c) < 32 for c in name),
                "CANDIDATE_ARCHIVE_MEMBER_PATH_INVALID",
            )
            if is_zip:
                _require(
                    not entry.flag_bits & 1
                    and not stat.S_ISLNK(entry.external_attr >> 16),
                    "CANDIDATE_ARCHIVE_MEMBER_UNSUPPORTED",
                )
            if names is not None and name not in names:
                continue
            identity = _identity(name, year, day, venue=venue)
            if identity is None or identity[0] not in kinds:
                continue
            if is_zip:
                with packed.open(entry) as stream:
                    raw = stream.read(coverage.PACK_MAX_MEMBER_BYTES + 1)
            else:
                raw = packed.read(name)
            _require(
                len(raw) == entry.file_size
                and len(raw) <= coverage.PACK_MAX_MEMBER_BYTES,
                "CANDIDATE_ARCHIVE_MEMBER_LENGTH_CHANGED",
            )
            yield name, identity[0], identity[1], raw
    finally:
        close = getattr(packed, "close", None)
        if close:
            close()
        elif getattr(packed, "fp", None) is not None:
            packed.fp.close()


def _pack_contents(path, *, year, day, kinds, names=None, venue=None):
    try:
        yield from _read_pack(
            path, year=year, day=day, kinds=kinds, names=names, venue=venue
        )
    except CandidateSourceError:
        raise
    except Exception:
        raise CandidateSourceError("CANDIDATE_ARCHIVE_READ_FAILED") from None


def legacy_members(
    root: Path, kinds: set[str], seen: Callable[[str], bool]
) -> Iterator[Member]:
    """Saved text proves bytes and filename day, with no acquisition timestamp."""
    folder = _safe(Path(root) / "artifacts/jrdb")
    if not folder.exists():
        return
    emitted = set()
    for kind in sorted(kinds):
        for path in sorted(folder.glob(f"{kind}/*/*.txt")):
            _regular(path)
            parts = path.relative_to(folder).parts
            _require(len(parts) == 3, "CANDIDATE_LEGACY_PATH_INVALID")
            try:
                day = dt.datetime.strptime(parts[1], "%Y%m%d").date()
            except ValueError:
                raise CandidateSourceError("CANDIDATE_LEGACY_DAY_INVALID") from None
            identity = _identity(path.name, day.year, day)
            _require(identity == (kind, day), "CANDIDATE_LEGACY_IDENTITY_CHANGED")
            _require(
                path.stat().st_size <= coverage.PACK_MAX_MEMBER_BYTES,
                "CANDIDATE_SOURCE_SIZE_LIMIT",
            )
            raw = path.read_bytes()
            raw_sha = _sha(raw)
            source_id = digest(
                {
                    "source": "legacy",
                    "kind": kind,
                    "day": day.isoformat(),
                    "member_sha256": raw_sha,
                }
            )
            if source_id in emitted or seen(source_id):
                continue
            emitted.add(source_id)
            yield Member(kind, day, raw, source_id, "legacy", None, None, raw_sha)


def _collector_roots(root, historical):
    base = _safe(Path(root) / "artifacts/jrdb-morning184/runs")
    if base.exists():
        for path in sorted(base.glob("*/morning/collector"), reverse=True):
            _safe(path)
            yield path
    if not historical:
        return
    for relative in (
        "artifacts/jrdb-refresh193/capture",
        "artifacts/jrdb-feature-cycle179",
    ):
        path = _safe(Path(root) / relative)
        if path.exists():
            yield path


def morning_members(
    root: Path,
    kinds: set[str],
    seen: Callable[[str], bool],
    *,
    historical: bool = False,
    collector: Path | None = None,
) -> Iterator[Member]:
    """Verify collector parents and member bytes; preserve actual receipt times."""
    emitted = set()
    collectors = _collector_roots(root, historical) if collector is None else (_safe(collector),)
    for collector in collectors:
        groups = defaultdict(dict)
        for path in sorted(collector.rglob("member-*.json")):
            if path.parent.name != "receipts":
                continue
            member = _sealed(_read(path), "member_receipt_id", research=True)
            source_id = member["member_receipt_id"]
            if (
                member.get("kind") not in kinds
                or member.get("parent_archive_receipt_id") is None
            ):
                continue
            if source_id in emitted or seen(source_id):
                continue
            _require(
                path.name == f"member-{source_id}.json",
                "CANDIDATE_COLLECTOR_RECEIPT_PATH_CHANGED",
            )
            parent_id = member["parent_archive_receipt_id"]
            _require(
                SHA.fullmatch(str(parent_id)) is not None,
                "CANDIDATE_COLLECTOR_PARENT_REQUIRED",
            )
            parent_path = path.parent / f"archive-{parent_id}.json"
            name = member.get("member_name")
            _require(
                isinstance(name, str) and Path(name).name == name and "\\" not in name,
                "CANDIDATE_COLLECTOR_MEMBER_NAME_INVALID",
            )
            previous = groups[parent_path].get(name)
            _require(
                previous is None or previous == member,
                "CANDIDATE_COLLECTOR_MEMBER_AMBIGUOUS",
            )
            groups[parent_path][name] = member
        for parent_path, members in groups.items():
            parent = _sealed(_read(parent_path), "receipt_id", research=True)
            variant = parent.get("requested_variant")
            _require(
                parent.get("status") == "CAPTURED" and variant in {"daily", "archive"},
                "CANDIDATE_COLLECTOR_PARENT_INVALID",
            )
            acquired, available = (
                _time(parent["fetched_at"]),
                _time(parent["processing_completed_at"]),
            )
            requested = _time(parent["requested_at"])
            _require(
                requested <= acquired <= available,
                "CANDIDATE_COLLECTOR_TIMING_REVERSED",
            )
            day = (
                dt.date.fromisoformat(parent["requested_date"])
                if variant == "daily"
                else None
            )
            year = day.year if day else parent["requested_year"]
            _require(
                type(year) is int and 1900 <= year <= 2199,
                "CANDIDATE_COLLECTOR_YEAR_REQUIRED",
            )
            store_root = parent_path.parent.parent
            packed = _blob(
                store_root / "blobs/sha256" / parent["archive_sha256"],
                parent["archive_sha256"],
            )
            found = set()
            for name, kind, member_day, raw in _pack_contents(
                packed, year=year, day=day, kinds=kinds, names=set(members)
            ):
                member = members[name]
                _require(
                    member.get("kind") == kind
                    and member.get("filename_date") == member_day.isoformat()
                    and member.get("archive_sha256") == parent["archive_sha256"]
                    and member.get("edition")
                    == member.get("requested_variant")
                    == variant
                    and member.get("source_stage") == parent.get("source_stage")
                    and member.get("target_match") is True
                    and member.get("requested_kind")
                    == parent.get("requested_kind")
                    == kind
                    and member.get("requested_date") == parent.get("requested_date")
                    and member.get("requested_year") == parent.get("requested_year")
                    and _time(member.get("fetched_at")) == acquired
                    and _time(member.get("ready_at")) == available
                    and _sha(raw) == member.get("member_sha256"),
                    "CANDIDATE_COLLECTOR_MEMBER_BINDING_CHANGED",
                )
                saved = _blob(
                    store_root / "blobs/sha256" / member["member_sha256"],
                    member["member_sha256"],
                )
                _require(
                    saved.read_bytes() == raw,
                    "CANDIDATE_COLLECTOR_MEMBER_BYTES_CHANGED",
                )
                found.add(name)
                source_id = member["member_receipt_id"]
                if source_id not in emitted:
                    emitted.add(source_id)
                    yield Member(
                        kind,
                        member_day,
                        raw,
                        source_id,
                        "morning" if variant == "daily" else "archive",
                        acquired,
                        available,
                        parent["archive_sha256"],
                    )
            _require(found == set(members), "CANDIDATE_COLLECTOR_MEMBER_NOT_IN_PARENT")


def _raw_receipt(root, path):
    record = _sealed(_read(path), "receipt_sha")
    _require(
        record.get("schema_version") == VERSION
        and record.get("status") == "RAW_CAPTURED"
        and path.name == record["receipt_sha"] + ".json",
        "CANDIDATE_RAW_RECEIPT_INVALID",
    )
    identity = target_identity(record["target"])
    _require(
        identity == record["target"]
        and all(record.get(k) == v for k, v in identity.items())
        and record.get("target_sha") == digest(identity)
        and record.get("version_sha")
        == digest({"target": identity, "raw_sha256": record["raw_sha256"]})
        and record.get("raw_path") == str(root / "blobs/sha256" / record["raw_sha256"]),
        "CANDIDATE_RAW_TARGET_OR_BLOB_BINDING_CHANGED",
    )
    return record


def _archive_contents(root, record, kinds):
    acquired, available = _time(record["acquired_at"]), _time(record["observed_at"])
    _require(acquired <= available, "CANDIDATE_RAW_TIMING_REVERSED")
    path = _blob(root / "blobs/sha256" / record["raw_sha256"], record["raw_sha256"])
    _require(path.stat().st_size == record.get("bytes"), "CANDIDATE_RAW_SIZE_CHANGED")
    variant = record["variant"]
    day = dt.date.fromisoformat(record["day"]) if record["day"] else None
    if str(record.get("name", "")).lower().endswith(".txt"):
        _require(
            variant in {"venue_e", "venue_w", "venue_l"} and day is not None,
            "CANDIDATE_BARE_TEXT_VARIANT_INVALID",
        )
        identity = _identity(record["name"], day.year, day, venue=variant)
        _require(
            identity is not None and identity[0] == record["kind"],
            "CANDIDATE_VENUE_KIND_CHANGED",
        )
        entries = [(record["name"], identity[0], identity[1], path.read_bytes())]
    else:
        entries = _pack_contents(
            path,
            year=record["year"],
            day=day,
            kinds=kinds,
            venue=variant if variant.startswith("venue_") else None,
        )
    for name, kind, member_day, raw in entries:
        if kind not in kinds:
            continue
        source_id = digest(
            {
                "receipt_sha": record["receipt_sha"],
                "member_name_sha256": _sha(name.encode()),
                "member_sha256": _sha(raw),
            }
        )
        yield Member(
            kind,
            member_day,
            raw,
            source_id,
            variant,
            acquired,
            available,
            record["raw_sha256"],
        )


def archive_members(
    root: Path,
    kinds: set[str],
    seen: Callable[[str], bool],
    *,
    include: Callable[[dict], bool] | None = None,
) -> Iterator[tuple[str, Iterator[Member]]]:
    """One outer receipt key is marked only after all its lazy members succeed."""
    folder = _safe(Path(root) / "artifacts/jrdb-archive200/raw")
    if not (folder / "receipts").exists():
        return
    for path in sorted((folder / "receipts").glob("*.json")):
        record = _raw_receipt(folder, path)
        if record["variant"] == "index" or seen(record["receipt_sha"]):
            continue
        if include is not None and not include(record):
            continue
        yield record["receipt_sha"], _archive_contents(folder, record, kinds)
