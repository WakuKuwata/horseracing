"""Prospective-only T2 proof authorization without IO or changes to frozen 179 code.

A trusted independent-review *content hash* is a required external trust anchor.
Public descriptions establish documented materials and units, not reproduction of
the supplier's proprietary formula or original versions of historical archives.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.receipts import digest
from horseracing_training.jrdb_feature_cycle179.availability import is_missing, morning_cutoff
from horseracing_training.jrdb_feature_cycle179.records import aware_utc, identity_sha

INDEX_FLAGS = (
    "component_audited",
    "revision_verified",
    "index_component_audit_sha",
    "index_revision_audit_sha",
)
INDEX_FIELDS = ("workout_index", "finish_index", "week_before_index", "workout_minus_week_before")
SOURCE_INDEX_FIELDS = INDEX_FIELDS[:3]
PUBLIC_PATHS = frozenset(
    {
        "/manual/training-analysis",
        "/manual/training-analysis/workout-index",
        "/manual/training-analysis/condition-index",
        "/manual/training-analysis/volume-evaluation",
        "/manual/training-analysis/pattern",
        "/program/Cyb/cyb_doc.txt",
        "/notices",
        "/data_introduction",
    }
)
REQUIRED_MATERIALS = {
    "workout_index": {
        "workout_clock",
        "workout_course",
        "workout_date_track_adjustment",
        "workout_rider",
        "workout_strength",
    },
    "finish_index": {"intermediate_workout_volume", "workout_strength"},
    "week_before_index": {"previous_week_workout_index"},
    "workout_minus_week_before": {"workout_index", "week_before_index"},
}
CYB_PUBLIC_LAYOUT_SHA = "c263bc22239409dc8ab4aef52cf7a357ded225bc804fbc77349a7bdab85e7279"
POSITION_SCOPE = {"workout_index": [30, 3], "finish_index": [33, 3], "week_before_index": [87, 3]}


class _Refused(ValueError):
    pass


@dataclass(frozen=True)
class IndexProofDecision:
    status: str
    reason: str
    observation: dict
    proof_binding_sha: str | None = None
    source_ready_at: dt.datetime | None = None
    trusted_review_sha: str | None = None


@dataclass(frozen=True)
class MorningSealDecision:
    status: str
    reason: str
    manifest: dict | None = None


def _require(condition, reason):
    if not condition:
        raise _Refused(reason)


def _sha(value):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "INVALID_SHA")
    return value


def _blob(blobs, sha):
    _sha(sha)
    raw = blobs[sha]
    _require(isinstance(raw, bytes) and hashlib.sha256(raw).hexdigest() == sha, "CAS_BYTES_CHANGED")
    return raw


def _json_blob(blobs, sha, expected):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    decoded = json.loads(
        _blob(blobs, sha),
        object_pairs_hook=unique,
        parse_constant=lambda _: (_ for _ in ()).throw(_Refused("NONFINITE_JSON")),
    )
    _require(decoded == expected, "AUDIT_CONTENT_CHANGED")


def _day(value):
    return value if type(value) is dt.date else dt.date.fromisoformat(str(value))


def _scope(audit, day):
    _require(
        _day(audit["valid_from"]) <= day <= _day(audit["valid_through"]), "PROOF_DATE_OUTSIDE_SCOPE"
    )
    _require(
        audit["mode"] == "prospective_original"
        and audit["historical_point_in_time_proven"] is False,
        "HISTORICAL_RECLASSIFICATION_FORBIDDEN",
    )


def _public_sources(audit, blobs, approved_at):
    _require(bool(audit["sources"]), "PUBLIC_SOURCE_MISSING")
    paths = set()
    for source in audit["sources"]:
        url = urlsplit(source["url"])
        _require(
            url.scheme == "https"
            and url.netloc == "jrdb.com"
            and not url.query
            and not url.fragment
            and url.path in PUBLIC_PATHS,
            "NONPUBLIC_OR_UNAPPROVED_SOURCE",
        )
        _require(
            source["evidence_type"]
            in {"WEB_EXTRACTED_PUBLIC_TEXT", "EXISTING_PUBLIC_LAYOUT_AUDIT_REFERENCE"},
            "PUBLIC_EVIDENCE_KIND_INVALID",
        )
        _blob(blobs, source["blob_sha"])
        _require(
            aware_utc(source["retrieved_at"]) <= approved_at, "PUBLIC_EVIDENCE_POSTDATES_REVIEW"
        )
        if source["evidence_type"] == "WEB_EXTRACTED_PUBLIC_TEXT":
            _require(source["original_http_bytes"] is False, "EXTRACT_MISCLASSIFIED_AS_HTTP_BYTES")
        paths.add(url.path)
    return paths


def _proofs(component, revision, review, trusted_sha, blobs, day, authorized_at):
    _json_blob(blobs, trusted_sha, review)
    _require(
        review["status"] == "APPROVED" and review["independent"] is True,
        "INDEPENDENT_REVIEW_NOT_APPROVED",
    )
    reviewer = review["reviewer"]
    _require(
        isinstance(reviewer, str)
        and reviewer.strip()
        and reviewer not in {component["prepared_by"], revision["prepared_by"]},
        "REVIEWER_NOT_INDEPENDENT",
    )
    approved_at = aware_utc(review["approved_at"])
    _require(
        approved_at <= authorized_at <= morning_cutoff(day), "REVIEW_OR_AUTHORIZATION_AFTER_CUTOFF"
    )
    component_sha, revision_sha = review["component_audit_sha"], review["revision_audit_sha"]
    _json_blob(blobs, component_sha, component)
    _json_blob(blobs, revision_sha, revision)
    _require(
        component["kind"] == "JRDB_T2_COMPONENT_AUDIT_V1"
        and revision["kind"] == "JRDB_T2_REVISION_AUDIT_V1",
        "AUDIT_KIND_INVALID",
    )
    _require(component["status"] == revision["status"] == "AUDITED", "AUDIT_NOT_COMPLETE")
    for audit in (component, revision):
        _scope(audit, day)
    layout = component["layout"]
    _require(
        layout
        == {
            "kind": "CYB",
            "version": "2e",
            "record_length": 96,
            "public_document_sha": CYB_PUBLIC_LAYOUT_SHA,
            "index_positions": POSITION_SCOPE,
        },
        "INDEX_LAYOUT_SCOPE_CHANGED",
    )
    _require(
        set(component["fields"]) == set(INDEX_FIELDS) and review["fields"] == list(INDEX_FIELDS),
        "INDEX_FIELD_SCOPE_CHANGED",
    )
    for field in INDEX_FIELDS:
        claim = component["fields"][field]
        _require(
            claim["unit"] == "SUPPLIER_INDEX_POINTS"
            and REQUIRED_MATERIALS[field] <= set(claim["documented_materials"]),
            "INDEX_MATERIALS_OR_UNIT_UNVERIFIED",
        )
    _require(
        component["fields"]["workout_minus_week_before"]["formula"]
        == "workout_index - week_before_index",
        "DERIVED_INDEX_FORMULA_CHANGED",
    )
    _require(
        component["proprietary_formula_reproduced"] is False, "PROPRIETARY_FORMULA_CLAIM_UNPROVEN"
    )
    cp = _public_sources(component, blobs, approved_at)
    rp = _public_sources(revision, blobs, approved_at)
    _require(
        {
            "/manual/training-analysis/workout-index",
            "/manual/training-analysis/condition-index",
            "/program/Cyb/cyb_doc.txt",
        }
        <= cp
        and "/notices" in rp,
        "REQUIRED_PUBLIC_EVIDENCE_MISSING",
    )
    policy = revision["policy"]
    _require(
        policy
        == {
            "daily_only": True,
            "cutoff_jst": "09:00:00",
            "append_only_revisions": True,
            "past_seal_immutable": True,
            "historical_archives_promoted": False,
        },
        "REVISION_POLICY_UNVERIFIED",
    )
    _require(
        review["valid_from"] == component["valid_from"] == revision["valid_from"]
        and review["valid_through"] == component["valid_through"] == revision["valid_through"],
        "REVIEW_DATE_SCOPE_CHANGED",
    )
    return component_sha, revision_sha


def _daily_source(member, archive, blobs, kind, day):
    _require(
        member["member_receipt_id"]
        == digest({k: v for k, v in member.items() if k != "member_receipt_id"}),
        "MEMBER_RECEIPT_CHANGED",
    )
    _require(
        archive["receipt_id"] == digest({k: v for k, v in archive.items() if k != "receipt_id"}),
        "ARCHIVE_RECEIPT_CHANGED",
    )
    _require(
        member["parent_archive_receipt_id"] == archive["receipt_id"]
        and member["archive_sha256"] == archive["archive_sha256"],
        "MEMBER_PARENT_CHANGED",
    )
    _require(
        member["kind"] == archive["requested_kind"] == kind
        and member["filename_date"] == archive["requested_date"] == day.isoformat(),
        "DAILY_KIND_OR_DATE_MISMATCH",
    )
    _require(
        member["edition"] == member["requested_variant"] == archive["requested_variant"] == "daily"
        and member["source_stage"] == archive["source_stage"] == "SINGLE_FILE"
        and member["target_match"] is True,
        "NOT_ORIGINAL_DAILY_MEMBER",
    )
    _sha(archive["source_url_sha256"])
    raw = _blob(blobs, member["member_sha256"])
    packed = _blob(blobs, archive["archive_sha256"])
    _require(zipfile.is_zipfile(io.BytesIO(packed)), "DAILY_ARCHIVE_NOT_ZIP")
    with zipfile.ZipFile(io.BytesIO(packed)) as source:
        name = member["member_name"]
        _require(
            source.namelist().count(name) == 1 and "/" not in name and "\\" not in name,
            "ARCHIVE_MEMBER_AMBIGUOUS",
        )
        info = source.getinfo(name)
        _require(
            not info.flag_bits & 1
            and info.file_size == len(raw)
            and info.compress_type in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED},
            "UNSUPPORTED_DAILY_MEMBER",
        )
        _require(source.read(name) == raw, "ARCHIVE_MEMBER_BYTES_DIFFER")
    requested, fetched, processed = (
        aware_utc(archive[name])
        for name in ("requested_at", "fetched_at", "processing_completed_at")
    )
    _require(
        requested <= fetched <= processed <= morning_cutoff(day), "LATE_OR_REVERSED_SOURCE_TIME"
    )
    _require(
        aware_utc(member["fetched_at"]) == fetched and aware_utc(member["ready_at"]) == processed,
        "MEMBER_SOURCE_TIME_CHANGED",
    )
    return raw, fetched, processed


def _context(
    *,
    day,
    cyb_member,
    cyb_archive,
    kyi_member,
    kyi_archive,
    component_audit,
    revision_audit,
    independent_review,
    trusted_review_sha,
    blobs,
    authorized_at,
):
    day, authorized = _day(day), aware_utc(authorized_at)
    component_sha, revision_sha = _proofs(
        component_audit,
        revision_audit,
        independent_review,
        trusted_review_sha,
        blobs,
        day,
        authorized,
    )
    cyb_raw, cyb_fetched, cyb_ready = _daily_source(cyb_member, cyb_archive, blobs, "CYB", day)
    kyi_raw, _, kyi_ready = _daily_source(kyi_member, kyi_archive, blobs, "KYI", day)
    _require(max(cyb_ready, kyi_ready) <= authorized, "AUTHORIZATION_PRECEDES_SOURCE_READY")
    cyb = decode_research_bytes(
        cyb_raw, "CYB", data_date=day, codebooks=component_audit["decoder_codebooks"]
    )
    kyi = decode_research_bytes(kyi_raw, "KYI", data_date=day)
    _require(not cyb.rejected_rows and not kyi.rejected_rows, "REJECTED_OR_UNFRAMED_DAILY_ROW")
    for decoded in (cyb, kyi):
        keys = [(row["race_id"], row["horse_number"]) for row in decoded.rows]
        _require(len(keys) == len(set(keys)), "DUPLICATE_DAILY_FIELD_KEY")
    return {
        "day": day,
        "authorized_at": authorized,
        "component_sha": component_sha,
        "revision_sha": revision_sha,
        "trusted_review_sha": trusted_review_sha,
        "cyb_member": cyb_member,
        "kyi_member": kyi_member,
        "cyb_fetched": cyb_fetched,
        "source_ready": max(cyb_ready, kyi_ready),
        "cyb": {(r["race_id"], r["horse_number"]): r for r in cyb.rows},
        "kyi": {(r["race_id"], r["horse_number"]): r for r in kyi.rows},
    }


def _same_number(a, b):
    if is_missing(a):
        return is_missing(b)
    if is_missing(b):
        return False
    return a == b


def _authorize(observation, context):
    clean = {k: copy.deepcopy(v) for k, v in observation.items() if k not in INDEX_FLAGS}
    _require(
        clean["kind"] == "CYB"
        and clean["evidence_class"] == "ORIGINAL_OBSERVED"
        and _day(clean["race_date"]) == context["day"],
        "OBSERVATION_NOT_PROSPECTIVE_ORIGINAL",
    )
    member, kyi_member = context["cyb_member"], context["kyi_member"]
    _require(
        clean["member_receipt_id"] == member["member_receipt_id"]
        and clean["member_sha256"] == member["member_sha256"]
        and clean["selected_kyi_member_sha"] == kyi_member["member_sha256"],
        "OBSERVATION_MEMBER_OR_KYI_CHANGED",
    )
    _require(
        clean["observation_id"]
        == digest(
            [
                member["member_receipt_id"],
                clean["decoded_row_id"],
                clean["selected_kyi_member_sha"],
                clean.get("publication_evidence_id"),
            ]
        ),
        "OBSERVATION_ID_CHANGED",
    )
    key = (clean["race_id"], clean["horse_number"])
    raw, kyi = context["cyb"][key], context["kyi"][key]
    _require(not set(SOURCE_INDEX_FIELDS) & set(raw["validation_errors"]), "INVALID_RAW_INDEX")
    _require(
        clean["decoded_row_id"] == raw["decoded_row_id"]
        and clean["layout_sha"] == raw["layout_sha"]
        and clean["record_number"] == raw["record_number"],
        "DECODED_ROW_BINDING_CHANGED",
    )
    canonical = horse_id_from_blood_no(
        kyi["validated_values"]["blood_reg_no"], race_year=context["day"].year
    )
    _require(clean["horse_id"] == canonical, "INDEX_AUTHORIZATION_REQUIRES_CANONICAL_SOURCE_ID")
    _require(
        all(
            _same_number(clean["validated_values"].get(name), raw["validated_values"].get(name))
            for name in SOURCE_INDEX_FIELDS
        ),
        "INDEX_VALUE_DIFFERS_FROM_DAILY_BYTES",
    )
    observed, ready = aware_utc(clean["observed_at"]), aware_utc(clean["ready_at"])
    _require(
        observed == context["cyb_fetched"]
        and max(observed, context["source_ready"])
        <= ready
        <= context["authorized_at"]
        <= morning_cutoff(context["day"]),
        "OBSERVATION_DECODE_READY_AFTER_CUTOFF",
    )
    if clean.get("published_proven_at") is not None:
        _require(aware_utc(clean["published_proven_at"]) <= ready, "PUBLICATION_AFTER_DECODE_READY")
    clean.update(
        component_audited=True,
        revision_verified=True,
        index_component_audit_sha=context["component_sha"],
        index_revision_audit_sha=context["revision_sha"],
    )
    proof = identity_sha(
        {
            "observation": clean,
            "independent_review_sha": context["trusted_review_sha"],
            "authorized_at": context["authorized_at"],
        }
    )
    return IndexProofDecision(
        "AUTHORIZED", "ok", clean, proof, context["authorized_at"], context["trusted_review_sha"]
    )


def authorize_cyb_indices(observation: Mapping, **proof_inputs) -> IndexProofDecision:
    """Authorize canonical source IDs before applying a separate identity bridge.

    ``authorized_at`` is the actual authorization completion checkpoint. Final
    feature/seal completion is checked separately by ``strict_morning_seal``.
    All raw archive/member/public/audit/review blobs must be supplied by hash.
    """
    clean = {k: copy.deepcopy(v) for k, v in observation.items() if k not in INDEX_FLAGS}
    try:
        return _authorize(clean, _context(**proof_inputs))
    except _Refused as exc:
        return IndexProofDecision("REFUSED", str(exc), clean)
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile):
        return IndexProofDecision("REFUSED", "INVALID_PROOF_SHAPE", clean)


def authorize_cyb_batch(
    observations: Sequence[Mapping], **proof_inputs
) -> tuple[IndexProofDecision, ...]:
    """Validate/decode the two daily files once for a whole morning field."""
    try:
        context = _context(**proof_inputs)
    except _Refused as exc:
        return tuple(
            IndexProofDecision(
                "REFUSED",
                str(exc),
                {k: copy.deepcopy(v) for k, v in obs.items() if k not in INDEX_FLAGS},
            )
            for obs in observations
        )
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile):
        return tuple(
            IndexProofDecision(
                "REFUSED",
                "INVALID_PROOF_SHAPE",
                {k: copy.deepcopy(v) for k, v in obs.items() if k not in INDEX_FLAGS},
            )
            for obs in observations
        )
    decisions = []
    for observation in observations:
        try:
            decisions.append(_authorize(observation, context))
        except _Refused as exc:
            decisions.append(
                IndexProofDecision(
                    "REFUSED",
                    str(exc),
                    {k: copy.deepcopy(v) for k, v in observation.items() if k not in INDEX_FLAGS},
                )
            )
        except (KeyError, TypeError, ValueError):
            decisions.append(
                IndexProofDecision(
                    "REFUSED",
                    "INVALID_PROOF_SHAPE",
                    {k: copy.deepcopy(v) for k, v in observation.items() if k not in INDEX_FLAGS},
                )
            )
    return tuple(decisions)


def strict_morning_seal(
    *,
    day,
    started_at,
    completed_at,
    frame_sha,
    trusted_review_sha,
    authorization_decisions,
    existing_seal=None,
) -> MorningSealDecision:
    """Seal only finished-by-09 inputs; an existing seal is create-once."""
    try:
        day, started, completed = _day(day), aware_utc(started_at), aware_utc(completed_at)
        _sha(frame_sha)
        _sha(trusted_review_sha)
        _require(started <= completed <= morning_cutoff(day), "MORNING_SEAL_COMPLETED_AFTER_CUTOFF")
        _require(
            bool(authorization_decisions)
            and all(
                x.status == "AUTHORIZED"
                and x.proof_binding_sha
                and x.source_ready_at
                and x.source_ready_at <= completed
                for x in authorization_decisions
            ),
            "UNVERIFIED_INDEX_SOURCE_IN_SEAL",
        )
        _require(
            all(
                x.trusted_review_sha == trusted_review_sha
                and identity_sha(
                    {
                        "observation": x.observation,
                        "independent_review_sha": x.trusted_review_sha,
                        "authorized_at": x.source_ready_at,
                    }
                )
                == x.proof_binding_sha
                for x in authorization_decisions
            ),
            "AUTHORIZATION_BINDING_CHANGED",
        )
        _require(
            all(_day(x.observation["race_date"]) == day for x in authorization_decisions),
            "FOREIGN_DAY_IN_SEAL",
        )
        keys = [
            (x.observation["race_id"], x.observation["horse_number"])
            for x in authorization_decisions
        ]
        _require(len(keys) == len(set(keys)), "DUPLICATE_AUTHORIZATION_IN_SEAL")
        body = {
            "kind": "JRDB179_STRICT_INDEX_MORNING_SEAL_V1",
            "day": day.isoformat(),
            "started_at": started.isoformat(),
            "completed_at": completed.isoformat(),
            "cutoff_at": morning_cutoff(day).isoformat(),
            "frame_sha": frame_sha,
            "trusted_review_sha": trusted_review_sha,
            "authorization_shas": sorted(x.proof_binding_sha for x in authorization_decisions),
            "formal_display_eligibility": False,
        }
        manifest = {**body, "seal_sha": identity_sha(body)}
        _require(existing_seal is None or existing_seal == manifest, "EXISTING_SEAL_IMMUTABLE")
        return MorningSealDecision("SEALED", "ok", manifest)
    except _Refused as exc:
        return MorningSealDecision("REFUSED", str(exc))
    except (KeyError, TypeError, ValueError):
        return MorningSealDecision("REFUSED", "INVALID_SEAL_SHAPE")
