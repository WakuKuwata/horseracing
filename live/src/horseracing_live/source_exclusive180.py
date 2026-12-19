"""Pure native live projection from pinned history and permitted-source receipts.

There is deliberately no Session, model fallback, fetcher, or business-DB reader.
An integration adapter must pin receipt hashes and supply parsed official values.
The projection consumes the approved JRDB original rows rather than Horse/RaceHorse
attributes, including when their canonical IDs already exist in a legacy database.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import math
import re
from urllib.parse import urlsplit

import pandas as pd

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.dataset import NativeDataset, native_frame_sha
from scripts.source_exclusive180.serving_policy import validate_serving_policy
from scripts.jrdb_clr_update195.canonical import (
    CanonicalInputNotReady,
    going_evidence,
)

from .source_exclusive180_seal import FAST_FRAME_CODEC, fast_frame_sha, fast_seal_runtime

JST = dt.timezone(dt.timedelta(hours=9))
SHA = re.compile(r"[0-9a-f]{64}")
RAW_COLUMNS = (
    "race_id",
    "horse_id",
    "horse_number",
    "frame",
    "sex",
    "age",
    "weight",
    "weight_diff",
    "jockey_weight",
    "odds",
    "popularity",
    "running_style",
    "jockey_id",
    "trainer_id",
    "horse_row_updated_at",
    "odds_observed_fallback",
    "race_date",
    "venue_code",
    "race_number",
    "distance",
    "track_type",
    "going",
    "weather",
    "race_class",
    "grade",
    "prize_money",
    "finish_order",
    "result_status",
    "margin_sec",
    "last_3f",
    "sire_line",
    "damsire_line",
)
JRDB_COLUMNS = frozenset(RAW_COLUMNS) - {
    "odds",
    "popularity",
    "horse_row_updated_at",
    "odds_observed_fallback",
    "going",
    "weather",
    "finish_order",
    "result_status",
    "margin_sec",
    "last_3f",
}
OFFICIAL_COLUMNS = {
    "header": frozenset(
        {
            "going",
            "weather",
            "post_time",
            "distance",
            "track_type",
            "race_class",
            "grade",
            "prize_money",
        }
    ),
    "odds": frozenset({"odds"}),
    "changes": frozenset({"entry_status", "weight", "weight_diff", "jockey_weight", "jockey_id"}),
}
RACE_COLUMNS = frozenset(
    {
        "going",
        "weather",
        "post_time",
        "distance",
        "track_type",
        "race_class",
        "grade",
        "prize_money",
    }
)


class ProjectionNotReady(ValueError):
    """A fixed reason code; an incomplete proof never becomes a ready field."""


def require(value, reason):
    if not value:
        raise ProjectionNotReady(reason)


def _time(value):
    try:
        parsed = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
        require(
            isinstance(parsed, dt.datetime)
            and parsed.tzinfo is not None
            and parsed.utcoffset() is not None,
            "AWARE_RECEIPT_TIME_REQUIRED",
        )
        return parsed
    except (TypeError, ValueError):
        raise ProjectionNotReady("AWARE_RECEIPT_TIME_REQUIRED") from None


def _contract(value):
    require(
        isinstance(value, dict)
        and value.get("source_contract_version") == VERSION
        and value.get("source_contract_sha") == CONTRACT_SHA,
        "RECEIPT_SOURCE_CONTRACT_DIFFERS",
    )


def _pinned(value, expected):
    try:
        actual = identity_sha(value)
    except (ValueError, TypeError):
        raise ProjectionNotReady("PINNED_RECEIPT_INVALID") from None
    require(
        isinstance(expected, str) and SHA.fullmatch(expected) is not None and actual == expected,
        "PINNED_RECEIPT_CHANGED",
    )


def _verify_jockey_change(proof, *, previous_id, values, supporting_hashes):
    require(
        isinstance(proof, dict)
        and (
            (
                proof.get("match") == "name_and_birth_date"
                and re.fullmatch(r"[0-9]{5}", str(proof.get("jra_jockey_id"))) is not None
            )
            # 地方・外国の騎手: JRA gives no rider ID, so none may be claimed.
            or (proof.get("match") == "name_only_without_jra_id" and proof.get("jra_jockey_id") is None)
        )
        and re.fullmatch(r"jrdb:jockey:[0-9]{5}", str(previous_id)) is not None
        and proof.get("previous_jockey_id") == previous_id
        and proof.get("jockey_id") == values["jockey_id"]
        and re.fullmatch(r"jrdb:jockey:[0-9]{5}", str(values["jockey_id"])) is not None
        and values["jockey_id"] != "jrdb:jockey:00000"
        and isinstance(proof.get("jockey_name"), str)
        and proof["jockey_name"].strip() not in {"", "未定"}
        and all(
            SHA.fullmatch(str(proof.get(key))) is not None
            for key in ("kza_sha256", "jra_profiles_sha256", "entry_body_sha256")
        )
        and isinstance(supporting_hashes, list)
        and proof["entry_body_sha256"] in supporting_hashes
        and type(values.get("jockey_weight")) in (int, float)
        and math.isfinite(values["jockey_weight"])
        and values["jockey_weight"] > 0,
        "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
    )


@dataclass(frozen=True)
class NativeLiveProjection:
    raw_rows: pd.DataFrame
    current_rows: pd.DataFrame
    field_evidence: pd.DataFrame
    audit: dict


def build_native_live_projection(
    history,
    *,
    entry_receipt,
    expected_entry_receipt_sha,
    official_receipts,
    expected_official_receipt_shas,
    expected_history_sha,
    day,
    cutoff,
    policy,
    max_odds_age_seconds=None,
    race_ids=None,
    expected_history_fast_sha=None,
):
    """Combine verified native history with one whole-day current entry receipt.

    Official receipt shape: source/contract, kind(header|odds|changes), race_id,
    race_date, source_url, body_sha256, observed_at, rows=[{horse_id,
    horse_number, values:{column:value}}]. Odds also carry ``official_at``;
    Changes that update a jockey carry source-only crosswalk evidence.
    Each adopted column receives its own source/time/body hash.
    Missing header, live win quote, or cancellation confirmation refuses readiness.
    An age limit applies only when the caller explicitly supplies one.
    """
    try:
        validate_serving_policy(policy)
    except ValueError:
        raise ProjectionNotReady("SOURCE_POLICY_NOT_EXCLUSIVE") from None
    cutoff = _time(cutoff)
    require(
        type(day) is dt.date and cutoff.astimezone(JST).date() == day, "CURRENT_JST_DAY_REQUIRED"
    )
    require(
        max_odds_age_seconds is None
        or (
            type(max_odds_age_seconds) in (int, float)
            and math.isfinite(max_odds_age_seconds)
            and max_odds_age_seconds > 0
        ),
        "QUOTE_AGE_LIMIT_INVALID",
    )
    require(isinstance(history, NativeDataset), "VERIFIED_NATIVE_DATASET_REQUIRED")
    _contract(history.audit)
    require(
        history.audit.get("status") == "DATA_READY"
        and history.audit.get("identity_bytes_verified") is True
        and history.audit.get("legacy_id_fallback") is False,
        "VERIFIED_NATIVE_HISTORY_REQUIRED",
    )
    use_fast_seal = expected_history_fast_sha is not None
    if use_fast_seal:
        require(
            SHA.fullmatch(str(expected_history_fast_sha)) is not None
            and history.audit.get("fast_frame_sha") == expected_history_fast_sha
            and history.audit.get("frame_sha_codec") == FAST_FRAME_CODEC
            and history.audit.get("frame_sha_runtime") == fast_seal_runtime(),
            "PINNED_HISTORY_FAST_SEAL_INVALID",
        )
        require(
            fast_frame_sha(history.raw_rows) == expected_history_fast_sha,
            "PINNED_HISTORY_CHANGED",
        )
        history_sha = history.audit.get("raw_rows_sha")
    else:
        history_sha = native_frame_sha(history.raw_rows)
    require(
        SHA.fullmatch(str(expected_history_sha)) is not None
        and history_sha == expected_history_sha == history.audit.get("raw_rows_sha"),
        "PINNED_HISTORY_CHANGED",
    )
    require(set(RAW_COLUMNS).issubset(history.raw_rows), "NATIVE_HISTORY_SCHEMA_INCOMPLETE")
    require(
        not history.raw_rows.empty
        and pd.to_datetime(history.raw_rows.race_date).dt.date.lt(day).all(),
        "HISTORY_MUST_PRECEDE_CURRENT_DAY",
    )
    _pinned(entry_receipt, expected_entry_receipt_sha)
    _contract(entry_receipt)
    require(
        entry_receipt.get("status") in {"STAGED", "COMMITTED"}
        and entry_receipt.get("decode_profile") == "jrdb_canonical"
        and entry_receipt.get("legacy_mapping_dependency") is False
        and entry_receipt.get("horse_master_used_as_identity_only") is True,
        "VERIFIED_NATIVE_ENTRIES_REQUIRED",
    )
    require(entry_receipt.get("day") == day.isoformat(), "ENTRY_RECEIPT_DAY_DIFFERS")
    raw_shas = entry_receipt.get("raw_sha256", {})
    require(
        set(raw_shas) == {"BAC", "KYI", "UKC"}
        and all(SHA.fullmatch(str(v)) for v in raw_shas.values()),
        "ENTRY_RAW_SHA_SET_INCOMPLETE",
    )
    observed = _time(entry_receipt.get("observed_at"))
    require(observed <= cutoff, "FUTURE_ENTRY_OBSERVATION")
    original = pd.DataFrame(entry_receipt.get("native_rows", []))
    require(
        not original.empty
        and set(JRDB_COLUMNS).issubset(original)
        and {"post_time", "entry_status"}.issubset(original),
        "NATIVE_ENTRY_ROWS_INCOMPLETE",
    )
    require(
        len(original) == entry_receipt.get("entries")
        and original.race_id.nunique() == entry_receipt.get("races"),
        "ENTRY_RECEIPT_COUNTS_DIFFER",
    )
    require(
        original.race_id.map(
            lambda x: isinstance(x, str) and re.fullmatch(r"[0-9]{12}", x) is not None
        ).all()
        and original.horse_id.map(
            lambda x: isinstance(x, str) and re.fullmatch(r"[0-9]{10}", x) is not None
        ).all()
        and original.race_id.str[:4].eq(str(day.year)).all()
        and original.race_date.eq(day.isoformat()).all()
        and original.horse_number.map(lambda x: type(x) is int and 1 <= x <= 18).all()
        and not original.duplicated(["race_id", "horse_id"]).any()
        and not original.duplicated(["race_id", "horse_number"]).any(),
        "CANONICAL_CURRENT_FIELD_INVALID",
    )
    original = original.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    if race_ids is not None:
        require(
            isinstance(race_ids, (list, tuple))
            and race_ids
            and len(race_ids) == len(set(race_ids))
            and set(race_ids) <= set(original.race_id),
            "EXPLICIT_RACE_SCOPE_INVALID",
        )
        original = original.loc[original.race_id.isin(race_ids)].reset_index(drop=True)
    for kind in ("jockey", "trainer"):
        require(
            original[kind + "_id"]
            .map(
                lambda x: (
                    pd.isna(x)
                    or isinstance(x, str)
                    and re.fullmatch(rf"jrdb:{kind}:[0-9]{{5}}", x) is not None
                )
            )
            .all(),
            "NON_NATIVE_PERSON_ID",
        )
    for column in ("sire_line", "damsire_line", "running_style"):
        pattern = r"[1-4]" if column == "running_style" else r"[0-9]{4}"
        require(
            original[column]
            .map(
                lambda x: pd.isna(x) or isinstance(x, str) and re.fullmatch(pattern, x) is not None
            )
            .all(),
            "NON_NATIVE_CATEGORY",
        )
        if column != "running_style":
            original.loc[original[column] == "0000", column] = None
    require(original.running_style.isna().all(), "KYI_RUNNING_STYLE_NOT_PROVIDED")
    rows, evidence, fields = {}, {}, {}
    kind_for = {
        c: "UKC"
        if c in {"sire_line", "damsire_line", "age", "horse_id"}
        else "BAC"
        if c in RACE_COLUMNS or c in {"race_date", "venue_code", "race_number"}
        else "KYI"
        for c in JRDB_COLUMNS
    }
    for item in original.to_dict("records"):
        key = (item["race_id"], item["horse_id"], item["horse_number"])
        fields.setdefault(key[0], set()).add(key)
        rows[key] = {
            c: item[c] if c in JRDB_COLUMNS and not pd.isna(item[c]) else None for c in RAW_COLUMNS
        }
        rows[key].update(post_time=item["post_time"], entry_status=item["entry_status"])
        for column in JRDB_COLUMNS:
            if not pd.isna(item[column]):
                evidence[key, column] = {
                    "source": "jrdb",
                    "observed_at": observed,
                    "body_sha256": raw_shas[kind_for[column]],
                    "receipt_sha": expected_entry_receipt_sha,
                }
    require(
        len(official_receipts) == len(expected_official_receipt_shas),
        "OFFICIAL_RECEIPT_PIN_SET_DIFFERS",
    )
    require(
        len(set(expected_official_receipt_shas)) == len(expected_official_receipt_shas),
        "DUPLICATE_OFFICIAL_RECEIPT",
    )
    for receipt, pin in zip(official_receipts, expected_official_receipt_shas, strict=True):
        _pinned(receipt, pin)
        _contract(receipt)
        require(receipt.get("source") == "jra_official", "OFFICIAL_SOURCE_REQUIRED")
        try:
            url = urlsplit(receipt.get("source_url", ""))
            port = url.port
        except (TypeError, ValueError):
            raise ProjectionNotReady("OFFICIAL_ORIGIN_REQUIRED") from None
        require(
            url.scheme == "https"
            and url.hostname in {"www.jra.go.jp", "jra.go.jp"}
            and not url.username
            and not url.password
            and port in (None, 443),
            "OFFICIAL_ORIGIN_REQUIRED",
        )
        require(
            SHA.fullmatch(str(receipt.get("body_sha256"))) is not None, "OFFICIAL_BODY_SHA_REQUIRED"
        )
        kind, rid = receipt.get("kind"), receipt.get("race_id")
        require(
            kind in OFFICIAL_COLUMNS
            and rid in fields
            and receipt.get("race_date") == day.isoformat(),
            "OFFICIAL_RECEIPT_SCOPE_DIFFERS",
        )
        when = _time(receipt.get("observed_at"))
        require(
            when <= cutoff and when.astimezone(JST).date() == day,
            "OFFICIAL_OBSERVATION_OUTSIDE_CUTOFF",
        )
        official_at = None
        if kind == "odds":
            official_at = _time(receipt.get("official_at"))
            require(
                official_at <= when
                and official_at.astimezone(JST).date() == day
                and (
                    max_odds_age_seconds is None
                    or (cutoff - when).total_seconds() <= max_odds_age_seconds
                ),
                "LIVE_QUOTE_TIME_INVALID",
            )
        jockey_proofs = {}
        if kind == "changes":
            jockey_proofs = receipt.get("jockey_changes", {})
            require(
                isinstance(jockey_proofs, dict)
                and receipt.get("person_changes_state") == ("verified" if jockey_proofs else "none"),
                "OFFICIAL_PERSON_CROSSWALK_REQUIRED",
            )
        verified_jockeys = set()
        seen = set()
        for item in receipt.get("rows", []):
            key = (rid, item.get("horse_id"), item.get("horse_number"))
            require(key in fields[rid] and key not in seen, "OFFICIAL_WHOLE_FIELD_DIFFERS")
            seen.add(key)
            values = item.get("values", {})
            require(
                isinstance(values, dict)
                and values
                and set(values).issubset(OFFICIAL_COLUMNS[kind]),
                "OFFICIAL_COLUMN_NOT_ALLOWED",
            )
            if "jockey_id" in values:
                number = str(key[2])
                _verify_jockey_change(
                    jockey_proofs.get(number),
                    previous_id=rows[key].get("jockey_id"),
                    values=values,
                    supporting_hashes=receipt.get("supporting_body_sha256"),
                )
                verified_jockeys.add(number)
            for column, value in values.items():
                transform = {}
                if column == "going":
                    try:
                        transform = going_evidence(value)
                    except CanonicalInputNotReady:
                        raise ProjectionNotReady("OFFICIAL_HEADER_VALUE_INVALID") from None
                    value = transform["canonical_value"]
                old = evidence.get((key, column))
                if old and old["source"] == "jra_official":
                    if old["observed_at"] > when:
                        continue
                    require(
                        old["observed_at"] != when or rows[key].get(column) == value,
                        "CONFLICTING_SAME_TIME_OFFICIAL_VALUE",
                    )
                rows[key][column] = value
                evidence[key, column] = {
                    "source": "jra_official",
                    "observed_at": when,
                    "official_at": official_at,
                    "body_sha256": receipt["body_sha256"],
                    "receipt_sha": pin,
                    **transform,
                }
                if column == "odds":
                    rows[key]["horse_row_updated_at"] = when
                    rows[key]["odds_observed_fallback"] = False
        require(seen == fields[rid], "OFFICIAL_WHOLE_FIELD_DIFFERS")
        require(verified_jockeys == set(jockey_proofs), "OFFICIAL_PERSON_CROSSWALK_REQUIRED")
    for rid, field in fields.items():
        for column in RACE_COLUMNS:
            require(
                len({str(rows[key].get(column)) for key in field}) == 1, "RACE_HEADER_INCONSISTENT"
            )
        for key in field:
            row = rows[key]
            for column in ("post_time", "going", "weather", "entry_status"):
                proof = evidence.get((key, column), {})
                require(
                    proof.get("source") == "jra_official" and row.get(column) is not None,
                    "OFFICIAL_HEADER_OR_STATUS_PROOF_MISSING",
                )
            post = _time(row["post_time"])
            require(
                post.astimezone(JST).date() == day and cutoff < post, "CURRENT_RACE_ALREADY_STARTED"
            )
            require(
                row["entry_status"] in {"started", "cancelled", "excluded"},
                "OFFICIAL_ENTRY_STATUS_INVALID",
            )
            require(
                row["going"] in {"良", "稍", "稍重", "重", "不", "不良"}
                and row["weather"] in {"晴", "曇", "小雨", "雨", "小雪", "雪"},
                "OFFICIAL_HEADER_VALUE_INVALID",
            )
            if row["entry_status"] == "started":
                proof = evidence.get((key, "odds"), {})
                require(proof.get("source") == "jra_official", "LIVE_ODDS_PROOF_MISSING")
                require(
                    type(row["odds"]) in (int, float)
                    and math.isfinite(row["odds"])
                    and row["odds"] >= 1,
                    "LIVE_ODDS_VALUE_INVALID",
                )
    active = [row for row in rows.values() if row["entry_status"] == "started"]
    require(active, "NO_ACTIVE_NATIVE_ENTRIES")
    current = pd.DataFrame(active)[list(RAW_COLUMNS)]
    current["race_date"] = pd.to_datetime(current.race_date)
    combined = pd.concat(
        [history.raw_rows[list(RAW_COLUMNS)].copy(deep=True), current], ignore_index=True
    )
    proof_rows = [
        {
            "race_id": k[0],
            "horse_id": k[1],
            "horse_number": k[2],
            "column": c,
            "provided": rows[k].get(c) is not None,
            **proof,
        }
        for (k, c), proof in evidence.items()
    ]
    proof_frame = (
        pd.DataFrame(proof_rows)
        .sort_values(["race_id", "horse_number", "horse_id", "column"], kind="stable")
        .reset_index(drop=True)
    )
    frame_sha = fast_frame_sha if use_fast_seal else native_frame_sha
    audit = {
        "status": "NATIVE_LIVE_READY",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "day": day.isoformat(),
        "cutoff": cutoff.isoformat(),
        "history_raw_rows_sha": history_sha,
        "entry_receipt_sha": expected_entry_receipt_sha,
        "entry_raw_sha256": dict(raw_shas),
        "official_receipt_shas": list(expected_official_receipt_shas),
        "raw_rows_sha": frame_sha(combined),
        "current_rows_sha": frame_sha(current),
        "field_evidence_sha": frame_sha(proof_frame),
        "active_entries": len(current),
        "whole_field_entries": len(rows),
        "races": len(fields),
        "race_ids": sorted(fields),
        "entry_receipt_races": entry_receipt["races"],
        "post_times": {
            rid: str(rows[next(iter(field))]["post_time"]) for rid, field in fields.items()
        },
        "legacy_mapping_dependency": False,
        "business_db_reads": 0,
        "requests_sent": 0,
        "unavailable_columns": ["popularity", "running_style"],
        "historical_point_in_time_proven": False,
    }
    if use_fast_seal:
        audit.update(
            frame_sha_codec=FAST_FRAME_CODEC,
            frame_sha_runtime=fast_seal_runtime(),
            history_fast_frame_sha=expected_history_fast_sha,
        )
    audit["projection_sha"] = identity_sha(audit)
    return NativeLiveProjection(combined, current, proof_frame, audit)


def validate_native_live_projection(projection):
    """Check the pinned projection immediately before a predictor consumes it."""
    require(isinstance(projection, NativeLiveProjection), "NATIVE_LIVE_PROJECTION_REQUIRED")
    audit = projection.audit
    _contract(audit)
    require(
        audit.get("status") == "NATIVE_LIVE_READY"
        and audit.get("legacy_mapping_dependency") is False,
        "NATIVE_LIVE_PROJECTION_NOT_READY",
    )
    require(
        identity_sha({k: v for k, v in audit.items() if k != "projection_sha"})
        == audit.get("projection_sha"),
        "NATIVE_PROJECTION_AUDIT_CHANGED",
    )
    codec = audit.get("frame_sha_codec")
    require(codec in (None, FAST_FRAME_CODEC), "NATIVE_PROJECTION_CODEC_UNKNOWN")
    if codec == FAST_FRAME_CODEC:
        require(
            audit.get("frame_sha_runtime") == fast_seal_runtime(),
            "NATIVE_PROJECTION_RUNTIME_CHANGED",
        )
    frame_sha = fast_frame_sha if codec == FAST_FRAME_CODEC else native_frame_sha
    for frame, key in (
        (projection.raw_rows, "raw_rows_sha"),
        (projection.current_rows, "current_rows_sha"),
        (projection.field_evidence, "field_evidence_sha"),
    ):
        require(frame_sha(frame) == audit.get(key), "NATIVE_PROJECTION_FRAME_CHANGED")
    return projection
