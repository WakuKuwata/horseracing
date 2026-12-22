"""Invented daily files and public-proof capsules; no supplier/DB access."""

import copy
import datetime as dt
import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from horseracing_live import jrdb_shadow_index179 as P
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.receipts import (
    make_archive_receipt,
    make_binding,
    make_member_receipt,
)
from horseracing_training.jrdb_feature_cycle179.features import build_features


def add_blob(blobs, raw):
    sha = hashlib.sha256(raw).hexdigest()
    blobs[sha] = raw
    return sha


def add_json(blobs, value):
    return add_blob(blobs, json.dumps(value, ensure_ascii=False, sort_keys=True).encode())


def invented_member(kind):
    row = bytearray(b" " * (94 if kind == "CYB" else 1022))
    row[:10] = b"0526510101"
    if kind == "CYB":
        row[29:35] = b" 65 60"
        row[35:36] = b"A"
        row[86:89] = b" 63"
    else:
        row[10:18] = b"21100001"
    return bytes(row) + b"\r\n"


@pytest.fixture
def proof():
    blobs = {}
    day = dt.date(2026, 11, 21)
    sources = []
    for path in [
        "/manual/training-analysis/workout-index",
        "/manual/training-analysis/condition-index",
        "/program/Cyb/cyb_doc.txt",
        "/notices",
    ]:
        sources.append(
            {
                "url": "https://jrdb.com" + path,
                "blob_sha": add_blob(blobs, ("invented public extract " + path).encode()),
                "retrieved_at": "2026-11-15T00:00:00Z",
                "evidence_type": "WEB_EXTRACTED_PUBLIC_TEXT",
                "original_http_bytes": False,
            }
        )
    component = {
        "kind": "JRDB_T2_COMPONENT_AUDIT_V1",
        "status": "AUDITED",
        "prepared_by": "preparer",
        "valid_from": "2026-11-16",
        "valid_through": "2026-12-31",
        "mode": "prospective_original",
        "historical_point_in_time_proven": False,
        "sources": sources[:3],
        "layout": {
            "kind": "CYB",
            "version": "2e",
            "record_length": 96,
            "public_document_sha": P.CYB_PUBLIC_LAYOUT_SHA,
            "index_positions": P.POSITION_SCOPE,
        },
        "fields": {
            name: {
                "unit": "SUPPLIER_INDEX_POINTS",
                "documented_materials": sorted(P.REQUIRED_MATERIALS[name]),
            }
            for name in P.INDEX_FIELDS
        },
        "proprietary_formula_reproduced": False,
        "decoder_codebooks": {"course_type": ["1", "2", "3"]},
    }
    component["fields"]["workout_minus_week_before"]["formula"] = (
        "workout_index - week_before_index"
    )
    revision = {
        "kind": "JRDB_T2_REVISION_AUDIT_V1",
        "status": "AUDITED",
        "prepared_by": "preparer",
        "valid_from": component["valid_from"],
        "valid_through": component["valid_through"],
        "mode": "prospective_original",
        "historical_point_in_time_proven": False,
        "sources": sources[3:],
        "policy": {
            "daily_only": True,
            "cutoff_jst": "09:00:00",
            "append_only_revisions": True,
            "past_seal_immutable": True,
            "historical_archives_promoted": False,
        },
    }
    review = {
        "status": "APPROVED",
        "independent": True,
        "reviewer": "independent-reviewer",
        "approved_at": "2026-11-15T01:00:00Z",
        "component_audit_sha": add_json(blobs, component),
        "revision_audit_sha": add_json(blobs, revision),
        "fields": list(P.INDEX_FIELDS),
        "valid_from": component["valid_from"],
        "valid_through": component["valid_through"],
    }
    trusted = add_json(blobs, review)
    result = {
        "day": day,
        "component_audit": component,
        "revision_audit": revision,
        "independent_review": review,
        "trusted_review_sha": trusted,
        "blobs": blobs,
        "authorized_at": "2026-11-20T23:22:00Z",
    }
    for kind in ["CYB", "KYI"]:
        raw = invented_member(kind)
        stream = io.BytesIO()
        name = f"{kind}261121.txt"
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(name, raw)
        packed = stream.getvalue()
        add_blob(blobs, raw)
        add_blob(blobs, packed)
        archive = make_archive_receipt(
            packed,
            source_url_sha256="a" * 64,
            requested_at="2026-11-20T23:20:00Z",
            fetched_at="2026-11-20T23:20:01Z",
            processing_completed_at="2026-11-20T23:20:02Z",
            requested_variant="daily",
            requested_kind=kind,
            requested_date=day,
        )
        member = make_member_receipt(archive, name, raw, kind=kind, data_date=day)
        result[kind.lower() + "_archive"] = archive
        result[kind.lower() + "_member"] = member
    row = decode_research_bytes(
        invented_member("CYB"), "CYB", data_date=day, codebooks=component["decoder_codebooks"]
    ).rows[0]
    observation = make_binding(
        result["cyb_member"],
        row,
        selected_kyi_member_sha=result["kyi_member"]["member_sha256"],
        horse_id="2021100001",
        evidence_class="ORIGINAL_OBSERVED",
        ready_at="2026-11-20T23:21:00Z",
    )
    return observation, result


def approve_changed_audits(parameters):
    review = parameters["independent_review"]
    review["component_audit_sha"] = add_json(parameters["blobs"], parameters["component_audit"])
    review["revision_audit_sha"] = add_json(parameters["blobs"], parameters["revision_audit"])
    parameters["trusted_review_sha"] = add_json(parameters["blobs"], review)


def seal_args(observation, parameters, decisions):
    return {
        "day": parameters["day"],
        "started_at": "2026-11-20T23:00:00Z",
        "completed_at": "2026-11-20T23:25:00Z",
        "frame_sha": "d" * 64,
        "trusted_review_sha": parameters["trusted_review_sha"],
        "authorization_decisions": decisions,
    }


def test_verified_original_daily_unlocks_exact_indices_without_mutating_input(proof):
    observation, parameters = proof
    before = copy.deepcopy(observation)
    decision = P.authorize_cyb_indices(observation, **parameters)
    assert decision.status == "AUTHORIZED" and observation == before
    assert all(name in decision.observation for name in P.INDEX_FLAGS)
    base = pd.DataFrame(
        {
            "race_id": [observation["race_id"]],
            "horse_id": [observation["horse_id"]],
            "horse_number": [1],
            "race_date": [parameters["day"]],
            "days_since_last": [10],
        }
    )
    output = build_features(
        base, pd.DataFrame([decision.observation]), groups=["T2"], mode="point_in_time"
    )
    assert output.frame.jrdb179_workout_index.tolist() == [65]
    assert output.frame.jrdb179_finish_index.tolist() == [60]
    assert output.frame.jrdb179_week_before_index.tolist() == [63]
    assert output.frame.jrdb179_workout_minus_week_before.tolist() == [2]
    assert (
        P.strict_morning_seal(**seal_args(observation, parameters, [decision])).status == "SEALED"
    )


def test_trusted_full_review_hash_required_not_just_other_reviewer_name(proof):
    observation, parameters = proof
    observation.update(
        component_audited=True,
        revision_verified=True,
        index_component_audit_sha="a" * 64,
        index_revision_audit_sha="b" * 64,
    )
    parameters["trusted_review_sha"] = "f" * 64
    decision = P.authorize_cyb_indices(observation, **parameters)
    assert decision.status == "REFUSED"
    assert not any(name in decision.observation for name in P.INDEX_FLAGS)


@pytest.mark.parametrize(
    "what",
    [
        "public_blob",
        "same_reviewer",
        "field_scope",
        "layout",
        "historical_promotion",
        "revision_policy",
        "public_authority",
    ],
)
def test_invalid_public_audit_or_scope_never_unlocks_indices(proof, what):
    observation, parameters = proof
    if what == "public_blob":
        parameters["blobs"][parameters["component_audit"]["sources"][0]["blob_sha"]] = b"changed"
    elif what == "same_reviewer":
        parameters["independent_review"]["reviewer"] = "preparer"
    elif what == "field_scope":
        parameters["component_audit"]["fields"].pop("week_before_index")
    elif what == "layout":
        parameters["component_audit"]["layout"]["version"] = "unverified"
    elif what == "historical_promotion":
        parameters["component_audit"]["historical_point_in_time_proven"] = True
    elif what == "revision_policy":
        parameters["revision_audit"]["policy"]["past_seal_immutable"] = False
    else:
        parameters["component_audit"]["sources"][0]["url"] = "https://other.example/definition"
    if what != "public_blob":
        approve_changed_audits(parameters)
    assert P.authorize_cyb_indices(observation, **parameters).status == "REFUSED"


@pytest.mark.parametrize(
    "what",
    [
        "late_authorization",
        "late_decode",
        "wrong_day",
        "historical_evidence",
        "kyi_sha",
        "wrong_horse",
        "changed_value",
        "changed_archive",
    ],
)
def test_wrong_or_late_daily_inputs_refused(proof, what):
    observation, parameters = proof
    if what == "late_authorization":
        parameters["authorized_at"] = "2026-11-21T00:00:01Z"
    elif what == "late_decode":
        observation["ready_at"] = "2026-11-21T00:00:01Z"
    elif what == "wrong_day":
        parameters["day"] = dt.date(2026, 11, 22)
    elif what == "historical_evidence":
        observation["evidence_class"] = "HISTORICAL_REVISED"
    elif what == "kyi_sha":
        observation["selected_kyi_member_sha"] = "c" * 64
    elif what == "wrong_horse":
        observation["horse_id"] = "nk:2021100001"
    elif what == "changed_value":
        observation["validated_values"]["workout_index"] = 99
    else:
        parameters["blobs"][parameters["cyb_archive"]["archive_sha256"]] = b"wrong"
    decision = P.authorize_cyb_indices(observation, **parameters)
    assert decision.status == "REFUSED" and not any(
        name in decision.observation for name in P.INDEX_FLAGS
    )


def test_archive_or_parent_cannot_be_disguised_as_current_daily(proof):
    observation, parameters = proof
    archive = parameters["cyb_archive"]
    archive["requested_variant"] = "archive"
    archive["receipt_id"] = P.digest({k: v for k, v in archive.items() if k != "receipt_id"})
    assert P.authorize_cyb_indices(observation, **parameters).status == "REFUSED"


def test_final_seal_requires_completed_before_09_and_preserves_existing_version(proof):
    observation, parameters = proof
    decision = P.authorize_cyb_indices(observation, **parameters)
    args = seal_args(observation, parameters, [decision])
    first = P.strict_morning_seal(**args)
    assert first.status == "SEALED"
    assert P.strict_morning_seal(**args, existing_seal=first.manifest).manifest == first.manifest
    assert (
        P.strict_morning_seal(**{**args, "completed_at": "2026-11-21T00:00:01Z"}).reason
        == "MORNING_SEAL_COMPLETED_AFTER_CUTOFF"
    )
    assert (
        P.strict_morning_seal(
            **{**args, "frame_sha": "e" * 64}, existing_seal=first.manifest
        ).reason
        == "EXISTING_SEAL_IMMUTABLE"
    )
    decision.observation["validated_values"]["workout_index"] = 99
    assert P.strict_morning_seal(**args).reason == "AUTHORIZATION_BINDING_CHANGED"


def test_batch_reuses_source_context_and_seal_rejects_duplicate_authorizations(proof):
    observation, parameters = proof
    decisions = P.authorize_cyb_batch([observation, copy.deepcopy(observation)], **parameters)
    assert len(decisions) == 2 and all(x.status == "AUTHORIZED" for x in decisions)
    assert (
        P.strict_morning_seal(**seal_args(observation, parameters, decisions)).reason
        == "DUPLICATE_AUTHORIZATION_IN_SEAL"
    )
