"""Fail-closed dispatch to the native-source service, without importing the ML stack."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from pathlib import Path

from horseracing_db.enums import JobStatus

ROOT = Path(__file__).resolve().parents[3]
VERSION = "jrdb-jra-native180-v1"
CONTRACT_SHA = "0038f2e37673350ed4a08aadbd97399df1b55944a1872815bf00d64f729fef94"
MODEL_VERSIONS = {
    "mev-ens15-native180-77-v1",
    "mev-ens15-native180-t2m1-v1",
    "mev-ens15-native183-t2m1t1-v1",
    "mev-ens15-native187-b50-v1",
    "mev-ens15-native191-clr-v1",
    "mev-ens15-native201-sk-v1",
    "mev-ens15-native203-sk10-v1",
    "mev-ens15-native204-sk-market-v1",
}
POLICY_ENV = "HORSERACING_SOURCE_POLICY_PATH"
SERVICE_TIMEOUT_SECONDS = 600
DAY_SERVICE_TIMEOUT_SECONDS = 3600


class DispatchRefused(ValueError):
    def __init__(self, reason, *, not_ready=False):
        self.reason, self.not_ready = reason, not_ready
        super().__init__(reason)


def require(condition, reason, *, not_ready=False):
    if not condition:
        raise DispatchRefused(reason, not_ready=not_ready)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_file(path, *, reason, limit=2_000_000, expected_sha=None):
    path = Path(path)
    require(
        path.is_absolute()
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents)),
        reason,
    )
    require(path.stat().st_size <= limit, reason)

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, reason)
            result[key] = value
        return result

    try:
        raw = path.read_bytes()
        require(expected_sha is None or hashlib.sha256(raw).hexdigest() == expected_sha, reason)
        result = json.loads(
            raw,
            object_pairs_hook=pairs,
            parse_constant=lambda _: require(False, reason),
        )
    except (OSError, ValueError):
        raise DispatchRefused(reason) from None
    require(isinstance(result, dict), reason)
    return result


def source_mode(*, env=None):
    """Both positive-contract keys are present, or both absent in an explicit legacy policy."""
    env = os.environ if env is None else env
    path = Path(env.get(POLICY_ENV, ROOT / "config/source-operations.json"))
    policy = _json_file(path, reason="SOURCE_POLICY_INVALID", limit=64_000)
    for flag in ("netkeiba_enabled", "jrdb_enabled", "shared_limiter_enabled", "collection_paused"):
        require(type(policy.get(flag)) is bool, "SOURCE_POLICY_BOOLEAN_INVALID")
    require(policy["shared_limiter_enabled"], "SOURCE_SHARED_LIMITER_REQUIRED")
    require(not policy["collection_paused"], "SOURCE_COLLECTION_PAUSED")
    for name, minimum in (
        ("source_interval_seconds", 10),
        ("ops_fetch_min_interval_seconds", 10),
        ("jrdb_interval_seconds", 5),
        ("jra_official_interval_seconds", 5),
    ):
        value = policy.get(name)
        require(
            type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            "SOURCE_INTERVAL_INVALID",
        )
    present = [key in policy for key in ("source_contract_version", "allowed_sources")]
    require(present[0] == present[1], "SOURCE_CONTRACT_KEYS_INCOMPLETE")
    binding = env.get("HORSERACING_SOURCE_CONTRACT")
    if present[0]:
        require(
            policy["source_contract_version"] == VERSION
            and policy["allowed_sources"] == ["jrdb", "jra_official"],
            "SOURCE_CONTRACT_POLICY_DIFFERS",
        )
        require(
            policy["netkeiba_enabled"] is False
            and policy["jrdb_enabled"] is True
            and policy.get("near_post_source") == "jra_official",
            "SOURCE_POLICY_NOT_EXCLUSIVE",
        )
        require(binding is None or binding == VERSION, "SOURCE_CONTRACT_ENV_DIFFERS")
        return "exclusive", path, file_sha(path)
    require(binding is None, "SOURCE_CONTRACT_ENV_POLICY_DIFFERS")
    require(
        policy.get("near_post_source") in {"netkeiba", "jra_official"},
        "LEGACY_POLICY_SOURCE_INVALID",
    )
    require(
        policy["netkeiba_enabled"] or policy["near_post_source"] == "jra_official",
        "LEGACY_POLICY_SOURCE_DISABLED",
    )
    return "legacy", path, file_sha(path)


def allow_legacy_fetcher():
    """Invalid/exclusive policies construct no old client; claimed jobs get a typed result."""
    try:
        return source_mode()[0] == "legacy"
    except Exception:
        return False


def race_date_from_registered_entries(race_id, model):
    """Look up the race in the same approved JRDB entries the native service uses."""
    require(
        isinstance(race_id, str) and re.fullmatch(r"[0-9]{12}", race_id),
        "CANONICAL_RACE_ID_REQUIRED",
        not_ready=True,
    )
    receipts = model.get("entry_receipts", {})
    require(isinstance(receipts, dict), "NATIVE_ENTRY_REGISTRY_INVALID")
    dates = set()
    for day, metadata in receipts.items():
        if not day.startswith(race_id[:4]):
            continue
        require(
            isinstance(metadata, dict)
            and isinstance(metadata.get("path"), str)
            and isinstance(metadata.get("file_sha"), str),
            "NATIVE_ENTRY_REGISTRY_INVALID",
        )
        receipt = _json_file(
            metadata["path"],
            reason="NATIVE_ENTRY_RECEIPT_INVALID",
            expected_sha=metadata["file_sha"],
        )
        rows = receipt.get("native_rows")
        require(
            receipt.get("day") == day
            and receipt.get("status") == "COMMITTED"
            and receipt.get("source_contract_version") == VERSION
            and receipt.get("source_contract_sha") == CONTRACT_SHA
            and isinstance(rows, list),
            "NATIVE_ENTRY_RECEIPT_INVALID",
        )
        for row in rows:
            require(isinstance(row, dict), "NATIVE_ENTRY_RECEIPT_INVALID")
            if row.get("race_id") == race_id:
                require(row.get("race_date") == day, "NATIVE_ENTRY_RECEIPT_INVALID")
                dates.add(dt.date.fromisoformat(day))
    require(len(dates) == 1, "NATIVE_RACE_DATE_UNAVAILABLE", not_ready=True)
    return next(iter(dates))


def _complete(session, job, *, status, native_status, reason=None, details=None):
    job.status = status
    job.completed_at = dt.datetime.now(dt.UTC)
    job.error_message = reason if status == JobStatus.FAILED else None
    job.error_count = 1 if status == JobStatus.FAILED else 0
    job.summary = {
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "native_status": native_status,
    }
    if reason:
        job.summary["reason"] = reason
    if details:
        job.summary.update(details)
    session.add(job)
    session.commit()
    return True


def _runtime_paths(env):
    profile_value = env.get("HORSERACING_SOURCE180_DATABASE_PROFILE")
    require(
        isinstance(profile_value, str) and bool(profile_value.strip()),
        "NATIVE_DATABASE_PROFILE_REQUIRED",
        not_ready=True,
    )
    profile = Path(profile_value)
    require(
        profile.is_absolute()
        and profile.is_file()
        and not any(p.is_symlink() for p in (profile, *profile.parents)),
        "NATIVE_DATABASE_PROFILE_UNAVAILABLE",
        not_ready=True,
    )
    config = Path(
        env.get(
            "HORSERACING_SOURCE180_MODEL_CONFIG", ROOT / "config/source-exclusive-model180.json"
        )
    )
    require(
        config.is_absolute() and config.is_file(), "NATIVE_MODEL_CONFIG_UNAVAILABLE", not_ready=True
    )
    model = _json_file(config, reason="NATIVE_MODEL_CONFIG_INVALID")
    require(
        model.get("status") == "ACTIVE"
        and model.get("source_contract_version") == VERSION
        and model.get("source_contract_sha") == CONTRACT_SHA,
        "NATIVE_MODEL_CONFIG_NOT_ACTIVE",
        not_ready=True,
    )
    require(
        (ROOT / "live/.venv/bin/python").is_file()
        and (ROOT / "scripts/source_exclusive180/service.py").is_file(),
        "NATIVE_SERVICE_NOT_INSTALLED",
        not_ready=True,
    )
    return profile, config, model


def _day_entries_receipt(result, model_config, day):
    config = _json_file(model_config, reason="NATIVE_MODEL_CONFIG_INVALID")
    registered = config.get("entry_receipts", {}).get(day.isoformat(), {})
    path, digest = registered.get("path"), registered.get("file_sha")
    require(
        isinstance(path, str) and result.get("entry_receipt_path") == path
        and isinstance(digest, str) and result.get("entry_receipt_file_sha") == digest,
        "NATIVE_DAY_ENTRY_REGISTRATION_DIFFERS",
    )
    receipt = _json_file(path, reason="NATIVE_ENTRY_RECEIPT_INVALID", expected_sha=digest)
    semantic_sha = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                   allow_nan=False).encode()
    ).hexdigest()
    require(
        receipt.get("status") == "COMMITTED" and receipt.get("day") == day.isoformat()
        and semantic_sha == registered.get("semantic_sha")
        and receipt.get("source_contract_version") == VERSION
        and receipt.get("source_contract_sha") == CONTRACT_SHA
        and receipt.get("write_profile") == "current"
        and receipt.get("decode_profile") == "jrdb_canonical"
        and receipt.get("legacy_mapping_dependency") is False
        and isinstance(receipt.get("native_rows"), list)
        and len(receipt["native_rows"]) == receipt.get("entries") > 0,
        "NATIVE_ENTRY_RECEIPT_INVALID",
    )
    races = {row["race_id"] for row in receipt["native_rows"]}
    require(0 < len(races) == receipt.get("races") <= 36, "NATIVE_ENTRY_RECEIPT_INVALID")
    reused = result.get("entry_reused")
    require(
        type(reused) is bool and result.get("business_write_state") == (
            "NOT_STARTED" if reused else "COMMITTED"
        )
        and (result.get("requests_sent"), result.get("business_rows_written")) in (
            {(0, 0)} if reused else {(0, 0), (3, len(races) + receipt["entries"])}
        ),
        "NATIVE_DAY_ENTRY_WRITE_STATE_INVALID",
    )
    return {
        "native_status": "NATIVE_DAY_ENTRIES_READY",
        "kind": "entries_reused" if reused else "entries",
        "races": len(races),
        "native_entry_receipt_path": path,
        "native_entry_receipt_file_sha": digest,
    }


def _receipt(
    result, out, *, action, day, race_id, model_config=None,
    verified_receipts=None, refused_races=None,
):
    require(
        result.get("kind") == "SOURCE_EXCLUSIVE180_SERVICE_V1"
        and result.get("source_contract_version") == VERSION
        and result.get("source_contract_sha") == CONTRACT_SHA,
        "NATIVE_SERVICE_CONTRACT_DIFFERS",
    )
    require(
        result.get("action") == action
        and result.get("day") == day.isoformat()
        and result.get("race_id") == race_id,
        "NATIVE_SERVICE_SCOPE_DIFFERS",
    )
    require(
        result.get("legacy_model_fallback") is False
        and result.get("owner_fallback") is False
        and all(
            type(result.get(key)) is int and result[key] == 0
            for key in (
                "old_model_rows_written",
                "main_prediction_rows_written",
                "decision_rows_written",
            )
        ),
        "NATIVE_SERVICE_LEGACY_OUTPUT_FORBIDDEN",
    )
    status = result.get("status")
    if status == "NATIVE_DAY_ENTRIES_READY":
        require(
            action == "refresh" and race_id is None and model_config is not None,
            "NATIVE_DAY_ENTRY_SCOPE_INVALID",
        )
        return _day_entries_receipt(result, model_config, day)
    require(
        status
        in {
            "NATIVE_REFRESH_COMMITTED",
            "NATIVE_RESULTS_COMMITTED",
            "NATIVE_DAY_REFRESH_COMMITTED",
            "NATIVE_DAY_REFRESH_PARTIAL",
            "NATIVE_DAY_IDLE",
            "NOT_READY",
        },
        "NATIVE_SERVICE_STATUS_UNEXPECTED",
    )
    committed = [] if verified_receipts is None else verified_receipts
    refused = [] if refused_races is None else refused_races
    if "races" in result and race_id is not None:
        require(
            isinstance(result["races"], list)
            and len(result["races"]) <= 1
            and all(isinstance(r, dict) and r.get("race_id") == race_id for r in result["races"]),
            "NATIVE_SINGLE_RACE_SCOPE_DIFFERS",
        )
    if "races" in result and race_id is None:
        require(
            race_id is None and isinstance(result["races"], list) and len(result["races"]) <= 36,
            "NATIVE_DAY_RECEIPTS_INVALID",
        )
        seen = set()
        for child in result["races"]:
            rid = child.get("race_id") if isinstance(child, dict) else None
            require(
                isinstance(rid, str)
                and re.fullmatch(r"[0-9]{12}", rid)
                and rid[:4] == str(day.year)
                and rid not in seen
                and child.get("status")
                in {"NATIVE_REFRESH_COMMITTED", "NATIVE_RESULTS_COMMITTED", "NOT_READY"},
                "NATIVE_DAY_RECEIPT_SCOPE_INVALID",
            )
            seen.add(rid)
            if child["status"] == "NOT_READY":
                refused.append(_refused_race(child, out / "races" / rid, day=day, race_id=rid))
                continue
            if child["status"] == "NATIVE_RESULTS_COMMITTED":
                require(action == "refresh", "NATIVE_QUOTE_SETTLEMENT_FORBIDDEN")
                proof = _settlement_receipt(child, out / "races" / rid, day=day, race_id=rid)
            else:
                proof = _committed_receipt(child, out / "races" / rid, day=day, race_id=rid)
            committed.append({"race_id": rid, **proof})
    if status in {"NATIVE_DAY_REFRESH_COMMITTED", "NATIVE_DAY_IDLE"}:
        require(race_id is None and "races" in result, "NATIVE_DAY_RECEIPTS_REQUIRED")
        if status == "NATIVE_DAY_IDLE":
            require(
                not committed
                and not refused
                and result.get("requests_sent") == 0
                and result.get("business_rows_written") == 0
                and result.get("business_write_state") == "NOT_STARTED",
                "NATIVE_DAY_IDLE_HAS_SIDE_EFFECTS",
            )
        else:
            require(
                committed and not refused and result.get("business_write_state") == "COMMITTED",
                "NATIVE_DAY_COMMIT_UNCONFIRMED",
            )
        return {"native_status": status, "native_receipts": committed}
    if status == "NATIVE_DAY_REFRESH_PARTIAL":
        require(
            race_id is None
            and committed
            and refused
            and result.get("business_write_state") == "PARTIALLY_COMMITTED",
            "NATIVE_DAY_PARTIAL_STATE_INVALID",
        )
        return {
            "native_status": status,
            "native_receipts": committed,
            "native_race_failures": refused,
            "commit_unconfirmed": False,
            "reason": "NATIVE_DAY_RACE_NOT_COMMITTED",
        }
    if status == "NOT_READY":
        reasons = result.get("reasons")
        require(
            isinstance(reasons, list)
            and reasons
            and all(
                isinstance(reason, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", reason)
                for reason in reasons
            ),
            "NATIVE_SERVICE_REASON_INVALID",
        )
        return {
            "native_status": status,
            "reason": reasons[0],
            "native_receipts": committed,
            "native_race_failures": refused,
            "commit_unconfirmed": bool(refused)
            or result.get("business_write_state") == "COMMIT_NOT_CONFIRMED",
        }
    require(result.get("business_write_state") == "COMMITTED", "NATIVE_SERVICE_COMMIT_UNCONFIRMED")
    require(race_id is not None, "NATIVE_SINGLE_RACE_SCOPE_REQUIRED")
    if status == "NATIVE_RESULTS_COMMITTED":
        require(action == "refresh", "NATIVE_QUOTE_SETTLEMENT_FORBIDDEN")
        return {
            "native_status": status,
            **_settlement_receipt(result, out, day=day, race_id=race_id),
        }
    return {"native_status": status, **_committed_receipt(result, out, day=day, race_id=race_id)}


def _refused_race(result, out, *, day, race_id):
    path = out / "race-result.json"
    require(
        result.get("child_result_path") == str(path)
        and result.get("child_result_file_sha") == file_sha(path),
        "NATIVE_REFUSED_RACE_BYTES_INVALID",
    )
    body = _json_file(path, reason="NATIVE_REFUSED_RACE_INVALID")
    require(
        body
        == {
            k: v
            for k, v in result.items()
            if k not in {"child_result_path", "child_result_file_sha"}
        }
        and body.get("source_contract_version") == VERSION
        and body.get("source_contract_sha") == CONTRACT_SHA
        and body.get("day") == day.isoformat()
        and body.get("race_id") == race_id
        and body.get("status") == "NOT_READY"
        and body.get("committed") is False
        and body.get("business_write_state") == "REFUSED"
        and type(body.get("business_rows_written")) is int
        and body["business_rows_written"] == 0
        and type(body.get("requests_sent")) is int
        and body["requests_sent"] >= 0,
        "NATIVE_REFUSED_RACE_BINDING_INVALID",
    )
    reasons = body.get("reasons")
    require(
        isinstance(reasons, list)
        and reasons
        and all(isinstance(r, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", r) for r in reasons),
        "NATIVE_SERVICE_REASON_INVALID",
    )
    return {
        "race_id": race_id,
        "native_status": "NOT_READY",
        "reason": reasons[0],
        "child_result_path": str(path),
        "child_result_file_sha": file_sha(path),
    }


def _semantic_sha(record, field):
    body = dict(record)
    expected = body.pop(field, None)
    require(
        isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
        "NATIVE_SETTLEMENT_SEMANTIC_SHA_REQUIRED",
    )
    try:
        digest = hashlib.sha256(
            json.dumps(
                body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
    except (TypeError, ValueError):
        raise DispatchRefused("NATIVE_SETTLEMENT_JSON_INVALID") from None
    require(digest == expected, "NATIVE_SETTLEMENT_SEMANTIC_SHA_DIFFERS")


def _settlement_receipt(result, out, *, day, race_id):
    receipt_path = out / "settlement-receipt.json"
    marker_path = out / "settlement-receipt.committed.json"
    source_path = out / "settlement-source.json"
    require(
        result.get("receipt_path") == str(receipt_path)
        and result.get("commit_marker_path") == str(marker_path),
        "NATIVE_SETTLEMENT_PATH_DIFFERS",
    )
    body = _json_file(receipt_path, reason="NATIVE_SETTLEMENT_RECEIPT_INVALID")
    marker = _json_file(marker_path, reason="NATIVE_SETTLEMENT_COMMIT_INVALID")
    source = _json_file(source_path, reason="NATIVE_SETTLEMENT_SOURCE_INVALID")
    require(
        file_sha(receipt_path) == result.get("receipt_file_sha") == marker.get("receipt_file_sha")
        and file_sha(source_path) == marker.get("source_file_sha"),
        "NATIVE_SETTLEMENT_FILE_SHA_DIFFERS",
    )
    require(
        marker.get("receipt_path") == str(receipt_path)
        and marker.get("source_path") == str(source_path),
        "NATIVE_SETTLEMENT_SOURCE_PATH_DIFFERS",
    )
    for value, kind, status in (
        (body, "SOURCE_EXCLUSIVE180_SETTLEMENT_WRITE_V1", "STAGED"),
        (marker, "SOURCE_EXCLUSIVE180_SETTLEMENT_COMMIT_V1", "COMMITTED"),
        (source, "SOURCE_EXCLUSIVE180_SETTLEMENT_SOURCE_V1", "PREPARED"),
    ):
        require(
            value.get("kind") == kind
            and value.get("status") == status
            and value.get("source_contract_version") == VERSION
            and value.get("source_contract_sha") == CONTRACT_SHA
            and value.get("day") == day.isoformat(),
            "NATIVE_SETTLEMENT_SCOPE_DIFFERS",
        )
    require(
        marker.get("race_id") == source.get("race_id") == race_id
        and body.get("race_ids") == [race_id],
        "NATIVE_SETTLEMENT_RACE_DIFFERS",
    )
    require(
        body.get("official_receipt_shas") == source.get("official_receipt_shas")
        and body.get("entry_receipt_sha") == source.get("entry_receipt_sha")
        and body.get("source_policy_sha256") == source.get("source_policy_sha256"),
        "NATIVE_SETTLEMENT_SOURCE_BINDING_DIFFERS",
    )
    for key in (
        "legacy_results_modified",
        "prediction_rows_written",
        "decision_rows_written",
        "purchase_rows_written",
        "horse_rows_written",
        "new_fits",
    ):
        require(
            type(body.get(key)) is int and body[key] == 0,
            "NATIVE_SETTLEMENT_LEGACY_WRITE_FORBIDDEN",
        )
    require(
        body.get("payout_unit") == "JPY_PER_100_YEN"
        and marker.get("receipt_sha") == body.get("receipt_sha"),
        "NATIVE_SETTLEMENT_PAYOUT_BINDING_DIFFERS",
    )
    inserted = body.get("fact_rows_inserted")
    last_3f_filled = body.get("last_3f_rows_filled", 0)
    enriched = body.get("result_rows_enriched", last_3f_filled)
    weights_filled = body.get("body_weight_rows_filled", 0)
    field = body.get("field", [])
    require(
        type(inserted) is int and inserted >= 0
        and type(last_3f_filled) is int and type(enriched) is int
        and 0 <= last_3f_filled <= enriched
        and type(weights_filled) is int and isinstance(field, list)
        and 0 <= weights_filled <= len(field)
        and marker.get("written")
        == inserted + enriched + weights_filled
        == result.get("business_rows_written"),
        "NATIVE_SETTLEMENT_WRITE_COUNT_DIFFERS",
    )
    _semantic_sha(body, "receipt_sha")
    _semantic_sha(source, "receipt_sha")
    _semantic_sha(marker, "commit_sha")
    return {
        "native_receipt_kind": "settlement",
        "native_receipt_path": str(receipt_path),
        "native_receipt_file_sha": file_sha(receipt_path),
        "native_commit_file_sha": file_sha(marker_path),
        "native_source_file_sha": file_sha(source_path),
    }


def _committed_receipt(result, out, *, day, race_id):
    prepared, marker = out / "compute-receipt.json", out / "compute-receipt.committed.json"
    require(
        result.get("receipt_path") == str(prepared)
        and result.get("commit_marker_path") == str(marker),
        "NATIVE_SERVICE_RECEIPT_PATH_DIFFERS",
    )
    body = _json_file(prepared, reason="NATIVE_COMPUTE_RECEIPT_INVALID")
    commit = _json_file(marker, reason="NATIVE_COMMIT_RECEIPT_INVALID")
    digest = file_sha(prepared)
    require(
        digest == result.get("receipt_file_sha") == commit.get("receipt_file_sha"),
        "NATIVE_SERVICE_RECEIPT_SHA_DIFFERS",
    )
    for value, expected_status in ((body, "PREPARED"), (commit, "COMMITTED")):
        require(
            value.get("status") == expected_status
            and value.get("source_contract_version") == VERSION
            and value.get("source_contract_sha") == CONTRACT_SHA
            and value.get("run_id") == result.get("run_id")
            and value.get("model_version") == result.get("model_version")
            and value.get("race_id") == race_id,
            "NATIVE_SERVICE_RECEIPT_BINDING_DIFFERS",
        )
    require(
        result.get("model_version") in MODEL_VERSIONS
        and body.get("legacy_model_fallback") is False
        and body.get("race_date") == day.isoformat()
        and commit.get("receipt_path") == str(prepared),
        "NATIVE_SERVICE_MODEL_NOT_EXCLUSIVE",
    )
    return {
        "native_receipt_kind": "prediction",
        "native_receipt_path": str(prepared),
        "native_receipt_file_sha": digest,
        "native_commit_file_sha": file_sha(marker),
    }


def _publish_manual_refresh(out, *, day, race_id, run_id, details, result_file_sha):
    """Index a verified manual update for the independent T30 reader."""
    from .native_spool206 import _publish

    root = ROOT / "artifacts/source-exclusive180/service" / day.isoformat() / "manual-refresh" / race_id
    require(not any(p.is_symlink() for p in (root, *root.parents)), "NATIVE_OUTPUT_SYMLINK_REFUSED")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    receipt = {
        "kind": "NATIVE180_MANUAL_REFRESH_V1",
        "day": day.isoformat(),
        "race_id": race_id,
        "job_id": out.parent.name,
        "attempt_id": out.name,
        "run_id": run_id,
        "published_at": dt.datetime.now(dt.UTC).isoformat(),
        "result_file_sha": result_file_sha,
        "compute_file_sha": details["native_receipt_file_sha"],
        "commit_file_sha": details["native_commit_file_sha"],
    }
    _publish(root / f"{out.parent.name}-{out.name}.json", receipt)


def dispatch_claimed(session, job, *, env=None, launch=None):
    """Return False only for a validated legacy policy. Every exclusive outcome is terminal."""
    env = os.environ if env is None else env
    launch = subprocess.run if launch is None else launch
    summary = getattr(job, "summary", None)
    manual = isinstance(summary, dict) and summary.get("refresh_origin") == "manual_ui"
    safe_details = {}
    try:
        mode, policy, policy_sha = source_mode(env=env)
        if mode == "legacy":
            return False
        if job.job_type in {"predict", "recommend", "refresh_range"}:
            return _complete(
                session,
                job,
                status=JobStatus.SKIPPED,
                native_status="SKIPPED",
                reason="legacy_model_not_source_exclusive",
            )
        require(
            job.job_type in {"refresh_race", "refresh_day", "expected_return"},
            "NATIVE_JOB_TYPE_UNSUPPORTED",
            not_ready=True,
        )
        profile, model_config, model = _runtime_paths(env)
        race_id = job.scope_value if job.job_type == "refresh_race" else None
        if race_id is not None:
            day = race_date_from_registered_entries(race_id, model)
        else:
            try:
                day = dt.date.fromisoformat(job.scope_value)
            except (TypeError, ValueError):
                raise DispatchRefused("NATIVE_JOB_DATE_INVALID", not_ready=True) from None
        action = "quote" if job.job_type == "expected_return" else "refresh"
        out = (
            ROOT
            / "artifacts/source-exclusive180/ops"
            / str(job.ingestion_job_id)
            / uuid.uuid4().hex
        )
        require(
            not any(p.is_symlink() for p in (out, *out.parents)), "NATIVE_OUTPUT_SYMLINK_REFUSED"
        )
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
        command = [
            str(ROOT / "live/.venv/bin/python"),
            "-m",
            "scripts.source_exclusive180.service",
            "--action",
            action,
            "--date",
            day.isoformat(),
            "--database-profile",
            str(profile),
            "--policy",
            str(policy),
            "--model-config",
            str(model_config),
            "--out",
            str(out),
            "--send",
        ]
        if race_id is not None:
            command.extend(["--race-id", race_id])
        require(
            source_mode(env=env) == (mode, policy, policy_sha),
            "SOURCE_POLICY_CHANGED_BEFORE_SERVICE",
        )
        child_env = dict(env)
        for name in ("DATABASE_URL", "DATABASE_URL_OWNER", "VIRTUAL_ENV"):
            child_env.pop(name, None)
        child_env[POLICY_ENV] = str(policy)
        child_env["HORSERACING_SOURCE_CONTRACT"] = VERSION
        execution = launch(
            command,
            cwd=str(ROOT),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=SERVICE_TIMEOUT_SECONDS if race_id is not None else DAY_SERVICE_TIMEOUT_SECONDS,
            check=False,
            start_new_session=True,
        )
        result_path = out / "result.json"
        result = _json_file(result_path, reason="NATIVE_SERVICE_RESULT_UNAVAILABLE")
        safe_details = {
            "native_result_path": str(result_path),
            "native_result_file_sha": file_sha(result_path),
            "native_receipts": [],
            "native_race_failures": [],
        }
        details = _receipt(
            result,
            out,
            action=action,
            day=day,
            race_id=race_id,
            model_config=model_config,
            verified_receipts=safe_details["native_receipts"],
            refused_races=safe_details["native_race_failures"],
        )
        require(
            source_mode(env=env) == (mode, policy, policy_sha),
            "SOURCE_POLICY_CHANGED_DURING_SERVICE",
        )
        require(
            execution.returncode == 0
            or details["native_status"] in {"NOT_READY", "NATIVE_DAY_REFRESH_PARTIAL"},
            "NATIVE_SERVICE_PROCESS_FAILED",
        )
        if details["native_status"] in {"NOT_READY", "NATIVE_DAY_REFRESH_PARTIAL"}:
            if details["native_status"] == "NATIVE_DAY_REFRESH_PARTIAL":
                job_status = JobStatus.PARTIAL
            else:
                job_status = (
                    JobStatus.FAILED if details["commit_unconfirmed"] else JobStatus.SKIPPED
                )
            return _complete(
                session,
                job,
                status=job_status,
                native_status=details["native_status"],
                reason=details["reason"],
                details={
                    **safe_details,
                    "native_receipts": details["native_receipts"],
                    "native_race_failures": details.get("native_race_failures", []),
                },
            )
        if manual and race_id is not None and details["native_status"] == "NATIVE_REFRESH_COMMITTED":
            try:
                _publish_manual_refresh(
                    out,
                    day=day,
                    race_id=race_id,
                    run_id=result["run_id"],
                    details=details,
                    result_file_sha=safe_details["native_result_file_sha"],
                )
            except (OSError, DispatchRefused):
                # Receipt publication is independent of the already committed update.
                safe_details["manual_refresh_receipt_status"] = "unavailable"
        return _complete(
            session,
            job,
            status=JobStatus.SUCCEEDED,
            native_status=details.pop("native_status"),
            details={**safe_details, **details},
        )
    except DispatchRefused as error:
        return _complete(
            session,
            job,
            status=JobStatus.SKIPPED if error.not_ready else JobStatus.FAILED,
            native_status="NOT_READY" if error.not_ready else "FAILED",
            reason=error.reason,
            details=safe_details,
        )
    except subprocess.TimeoutExpired:
        return _complete(
            session,
            job,
            status=JobStatus.FAILED,
            native_status="FAILED",
            reason="NATIVE_SERVICE_TIMEOUT",
            details=safe_details,
        )
    except Exception:
        # Neither exception text nor process output can expose a DSN/member value.
        return _complete(
            session,
            job,
            status=JobStatus.FAILED,
            native_status="FAILED",
            reason="NATIVE_DISPATCH_FAILED",
            details=safe_details,
        )
