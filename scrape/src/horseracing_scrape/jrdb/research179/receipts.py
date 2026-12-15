"""JSON-compatible, immutable provenance identifiers; no training-package dependency."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import PurePath


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _timestamp(value):
    if value is None:
        return None
    parsed = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return parsed.astimezone(dt.UTC).isoformat()


def make_archive_receipt(
    raw: bytes,
    *,
    source_url_sha256: str,
    fetched_at,
    requested_at=None,
    processing_completed_at=None,
    last_modified=None,
    policy_sha=None,
    requested_variant="unknown",
    source_stage=None,
    requested_kind=None,
    requested_date=None,
    requested_year=None,
):
    if requested_variant not in {"archive", "daily", "unknown"}:
        raise ValueError("unknown requested variant")
    expected_stage = {"archive": "YEARLY_ARCHIVE", "daily": "SINGLE_FILE", "unknown": "UNKNOWN"}[
        requested_variant
    ]
    if source_stage is not None and source_stage != expected_stage:
        raise ValueError("source stage and requested variant disagree")
    payload = {
        "archive_sha256": hashlib.sha256(raw).hexdigest(),
        "source_url_sha256": source_url_sha256,
        "requested_at": _timestamp(requested_at or fetched_at),
        "fetched_at": _timestamp(fetched_at),
        "processing_completed_at": _timestamp(processing_completed_at or fetched_at),
        "last_modified": _timestamp(last_modified),
        "policy_sha": policy_sha,
        "requested_variant": requested_variant,
        "source_stage": source_stage or expected_stage,
        "requested_kind": requested_kind,
        "requested_date": requested_date.isoformat()
        if isinstance(requested_date, dt.date)
        else requested_date,
        "requested_year": requested_year,
        "status": "CAPTURED",
    }
    return {"receipt_id": digest(payload), **payload}


def make_member_receipt(
    archive_receipt: dict | None,
    name: str,
    raw: bytes,
    *,
    kind,
    data_date,
    layout_sha=None,
    imported_at=None,
    source_ref=None,
):
    if PurePath(name).name != name or "\\" in name:
        raise ValueError("member name must be a basename")
    day = dt.date.fromisoformat(data_date) if isinstance(data_date, str) else data_date
    target_match = None
    if archive_receipt:
        variant = archive_receipt.get("requested_variant")
        requested_kind = archive_receipt.get("requested_kind")
        if variant == "daily" and requested_kind and archive_receipt.get("requested_date"):
            target_match = (
                requested_kind == kind and archive_receipt["requested_date"] == day.isoformat()
            )
        elif variant == "archive" and requested_kind and archive_receipt.get("requested_year"):
            target_match = requested_kind == kind and archive_receipt["requested_year"] == day.year
    payload = {
        "parent_archive_receipt_id": archive_receipt["receipt_id"] if archive_receipt else None,
        "archive_sha256": archive_receipt["archive_sha256"] if archive_receipt else None,
        "member_sha256": hashlib.sha256(raw).hexdigest(),
        "member_name": name,
        "kind": kind,
        "filename_date": day.isoformat(),
        "layout_sha": layout_sha,
        "edition": archive_receipt.get("requested_variant", "unknown")
        if archive_receipt
        else "imported",
        "requested_variant": archive_receipt.get("requested_variant", "unknown")
        if archive_receipt
        else "imported",
        "source_stage": archive_receipt.get("source_stage", "UNKNOWN")
        if archive_receipt
        else "LOCAL_IMPORT",
        "requested_kind": archive_receipt.get("requested_kind") if archive_receipt else None,
        "requested_date": archive_receipt.get("requested_date") if archive_receipt else None,
        "requested_year": archive_receipt.get("requested_year") if archive_receipt else None,
        "target_match": target_match,
        "imported_at": _timestamp(imported_at),
        "source_ref": source_ref,
        "fetched_at": archive_receipt["fetched_at"] if archive_receipt else None,
        "ready_at": archive_receipt["processing_completed_at"]
        if archive_receipt
        else _timestamp(imported_at),
    }
    return {"member_receipt_id": digest(payload), **payload}


def make_decoded_row_id(member_sha256: str, record_number: int, layout_sha: str) -> str:
    if record_number < 1:
        raise ValueError("record number must be positive")
    return digest([member_sha256, record_number, layout_sha])


def make_binding(
    member: dict,
    row: dict,
    *,
    selected_kyi_member_sha: str,
    publication_evidence_id=None,
    published_proven_at=None,
    horse_id=None,
    evidence_class="HISTORICAL_REVISED",
    ready_at=None,
    assumed_available_at=None,
):
    if evidence_class not in {
        "ORIGINAL_OBSERVED",
        "ORIGINAL_PUBLICATION_PROVEN",
        "HISTORICAL_REVISED",
        "UNKNOWN",
    }:
        raise ValueError("unknown evidence class")
    observed = member.get("fetched_at") or member.get("imported_at")
    ready = _timestamp(ready_at or member.get("ready_at"))
    if evidence_class == "ORIGINAL_OBSERVED" and member.get("edition") != "daily":
        raise ValueError("archive or unknown edition cannot be original")
    if evidence_class == "ORIGINAL_OBSERVED" and member.get("target_match") is not True:
        raise ValueError("daily member target correspondence is not proven")
    if evidence_class == "ORIGINAL_PUBLICATION_PROVEN" and not (
        publication_evidence_id and published_proven_at
    ):
        raise ValueError("publication evidence missing")
    if evidence_class in {"ORIGINAL_OBSERVED", "ORIGINAL_PUBLICATION_PROVEN"} and not (
        observed and ready_at
    ):
        raise ValueError("original observation requires explicit decode completion")
    if ready and observed and ready < _timestamp(observed):
        raise ValueError("processing cannot finish before observation")
    value = {
        **row,
        "member_receipt_id": member["member_receipt_id"],
        "member_sha256": member["member_sha256"],
        "selected_kyi_member_sha": selected_kyi_member_sha,
        "horse_id": horse_id,
        "publication_evidence_id": publication_evidence_id,
        "published_proven_at": _timestamp(published_proven_at),
        "observed_at": _timestamp(observed),
        "ready_at": ready,
        "assumed_available_at": _timestamp(assumed_available_at),
        "evidence_class": evidence_class,
    }
    value["observation_id"] = digest(
        [
            member["member_receipt_id"],
            row["decoded_row_id"],
            selected_kyi_member_sha,
            publication_evidence_id,
        ]
    )
    timestamps = [x for x in (value["published_proven_at"], value["observed_at"], ready) if x]
    value["operational_available_at"] = max(timestamps) if observed and ready else None
    return value
