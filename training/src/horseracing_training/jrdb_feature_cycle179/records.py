"""Versioned research identities. No business database or network dependency."""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import re
from enum import StrEnum
from typing import Any


class ContractError(ValueError):
    """Input cannot be represented by the frozen research contract."""


class EvidenceClass(StrEnum):
    ORIGINAL_OBSERVED = "ORIGINAL_OBSERVED"
    ORIGINAL_PUBLICATION_PROVEN = "ORIGINAL_PUBLICATION_PROVEN"
    HISTORICAL_REVISED = "HISTORICAL_REVISED"
    UNKNOWN = "UNKNOWN"


class MissingReason(StrEnum):
    NOT_INTRODUCED = "NOT_INTRODUCED"
    KNOWN_ABSENCE = "KNOWN_ABSENCE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"
    NOT_FETCHED = "NOT_FETCHED"
    DELAYED = "DELAYED"
    INVALID = "INVALID"
    JOIN_UNRESOLVED = "JOIN_UNRESOLVED"


class ExperimentState(StrEnum):
    DRAFT = "DRAFT"
    REGISTERED = "REGISTERED"
    DATA_NOT_READY = "DATA_NOT_READY"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    SCREEN_STOP = "SCREEN_STOP"
    CONFIRM = "CONFIRM"
    SHADOW = "SHADOW"
    REJECT = "REJECT"
    INCOMPARABLE = "INCOMPARABLE"


def aware_utc(value: dt.datetime | str) -> dt.datetime:
    try:
        parsed = (
            dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
            if isinstance(value, str)
            else value
        )
        if (
            not isinstance(parsed, dt.datetime)
            or parsed.tzinfo is None
            or parsed.utcoffset() is None
        ):
            raise ContractError("timezone-aware datetime required")
        return parsed.astimezone(dt.UTC)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ContractError("invalid timezone-aware datetime") from exc


def _json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_value(dataclasses.asdict(value))
    if isinstance(value, dt.datetime):
        return aware_utc(value).isoformat().replace("+00:00", "Z")
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise ContractError("JSON object keys must be strings")
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if hasattr(value, "ndim") and hasattr(value, "tolist") and value.ndim > 0:
        return _json_value(value.tolist())
    if hasattr(value, "item"):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError("non-finite value in canonical JSON")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ContractError("unsupported canonical value type")


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def identity_sha(value: Any) -> str:
    return sha256_bytes(canonical_json(value))


def canonical_frame_sha(frame) -> str:
    import pandas as pd

    def cell(value):
        if isinstance(value, dict):
            return {key: cell(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cell(item) for item in value]
        if hasattr(value, "ndim") and hasattr(value, "tolist") and value.ndim > 0:
            return cell(value.tolist())
        missing = pd.isna(value)
        if not isinstance(missing, bool) and getattr(missing, "ndim", 0) != 0:
            raise ContractError("unsupported nonscalar frame value")
        return None if missing else value

    if any(not isinstance(c, str) for c in frame.columns) or frame.columns.duplicated().any():
        raise ContractError("distinct string frame columns required")
    keys = [k for k in ("race_id", "horse_number", "horse_id") if k in frame]
    ordered = frame.sort_values(keys, kind="stable") if keys else frame
    columns = sorted(str(c) for c in ordered.columns)
    rows = [[cell(v) for v in row] for row in ordered[columns].itertuples(index=False, name=None)]
    return identity_sha({"columns": columns, "rows": rows})


def require_sha(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ContractError("sha256 identifier required")
    return value


@dataclasses.dataclass(frozen=True)
class ArchiveReceipt:
    receipt_id: str
    archive_sha256: str
    source_url_sha256: str
    fetched_at: str
    status: str = "FETCHED"

    def __post_init__(self):
        require_sha(self.archive_sha256)
        require_sha(self.source_url_sha256)
        aware_utc(self.fetched_at)


@dataclasses.dataclass(frozen=True)
class MemberReceipt:
    member_receipt_id: str
    parent_archive_receipt_id: str | None
    archive_sha256: str | None
    member_sha256: str
    member_name: str
    kind: str
    filename_date: str

    def __post_init__(self):
        require_sha(self.member_sha256)
        if self.archive_sha256 is not None:
            require_sha(self.archive_sha256)
        dt.date.fromisoformat(self.filename_date)
        if "/" in self.member_name or "\\" in self.member_name:
            raise ContractError("member name must be a basename")


@dataclasses.dataclass(frozen=True)
class DecodedRow:
    member_sha256: str
    record_number: int
    layout_sha: str
    race_id: str
    horse_number: int

    def __post_init__(self):
        require_sha(self.member_sha256)
        require_sha(self.layout_sha)
        if (
            not re.fullmatch(r"\d{12}", self.race_id)
            or not 1 <= self.horse_number <= 99
            or self.record_number < 1
        ):
            raise ContractError("invalid complete race/horse key")

    @property
    def decoded_row_id(self):
        return identity_sha([self.member_sha256, self.record_number, self.layout_sha])


@dataclasses.dataclass(frozen=True)
class ObservationBinding:
    member_receipt_id: str
    decoded_row_id: str
    selected_kyi_member_sha: str
    horse_id: str
    observed_at: str
    ready_at: str
    evidence_class: EvidenceClass = EvidenceClass.UNKNOWN
    publication_evidence_id: str | None = None

    def __post_init__(self):
        require_sha(self.decoded_row_id)
        require_sha(self.selected_kyi_member_sha)
        if aware_utc(self.ready_at) < aware_utc(self.observed_at):
            raise ContractError("processing cannot finish before observation")
        EvidenceClass(self.evidence_class)

    @property
    def observation_id(self):
        return identity_sha(
            [
                self.member_receipt_id,
                self.decoded_row_id,
                self.selected_kyi_member_sha,
                self.publication_evidence_id,
            ]
        )
