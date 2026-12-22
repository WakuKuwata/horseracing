"""JRDB-API POST transport and immutable response receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import stat

from dotenv import dotenv_values
import httpx
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb179_forward.capture import _quiet_http_logs

from . import api_catalog as catalog

BASE_URL = "https://api.bigtime.world/v1/"
KEY_NAMES = ("JRDB_API_KEY", "JRDB_AUTH_KEY")
ENDPOINTS = {
    "history": catalog.HISTORY,
    "current": catalog.CURRENT,
    "master": catalog.MASTERS,
}


@dataclass(frozen=True)
class Profile:
    app_key: str = field(repr=False)
    auth_key: str = field(repr=False)
    revision: str


def load_profile(path: Path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("API_PROFILE_MUST_BE_PRIVATE")
    if not path.exists():
        return None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1
        ):
            raise ValueError("API_PROFILE_MUST_BE_PRIVATE")
        values = dotenv_values(stream=stream, interpolate=False)
    keys = [values.get(name) for name in KEY_NAMES]
    if not all(keys):
        return None
    if any(
        not key.isascii() or not key.isprintable() or any(c.isspace() for c in key)
        for key in keys
    ):
        raise ValueError("API_PROFILE_KEY_FORMAT")
    return Profile(*keys, revision=f"{info.st_ino}:{info.st_mtime_ns}")


def _unique(pairs):
    value = dict(pairs)
    if len(pairs) != len(value):
        raise ValueError("API_DUPLICATE_JSON_KEY")
    return value


def _reject_nonfinite(value):
    raise ValueError("API_NONFINITE_JSON_VALUE")


def _dates_in_range(rows, start, end):
    if start is None:
        return True
    for row in rows:
        value = row.get("racedate")
        if not isinstance(value, str):
            return False
        try:
            day = dt.date.fromisoformat(value).isoformat()
        except ValueError:
            return False
        if not start <= day <= end:
            return False
    return True


def interpret(http_status, raw, job, body):
    empty = (None, None, ())
    if http_status in {401, 403}:
        return ("ACCESS_REFUSED", *empty)
    if http_status == 429:
        return ("RATE_LIMITED", *empty)
    if http_status == 404:
        return ("UNCERTAIN", *empty)
    if http_status not in {200, 400}:
        return ("ERROR", *empty)
    try:
        payload = json.loads(
            raw, object_pairs_hook=_unique, parse_constant=_reject_nonfinite
        )
    except (ValueError, UnicodeError):
        return ("ERROR" if http_status == 400 else "UNCERTAIN", *empty)
    if not isinstance(payload, dict):
        return ("ERROR" if http_status == 400 else "UNCERTAIN", *empty)
    if http_status == 400:
        message = payload.get("message")
        normalized = (
            " ".join(message.casefold().split()) if isinstance(message, str) else ""
        )
        if any(
            phrase in normalized for phrase in ("api key not valid", "invalid api key")
        ):
            return ("ACCESS_REFUSED", *empty)
        return ("ERROR", *empty)
    if payload.get("error"):
        embedded = payload.get("status")
        if embedded in (401, 403, 429, 404):
            return interpret(embedded, b"", job, body)
        return ("ERROR", *empty)
    result = payload.get("result")
    if not isinstance(result, dict):
        return ("UNCERTAIN", *empty)
    status, count, rows = (
        result.get(key) for key in ("status", "result_count", "data")
    )
    member = result.get("membershipLimit")
    tier = member if member in ("paid members", "free members") else None
    if not (
        type(status) is int
        and status == 200
        and type(count) is int
        and isinstance(rows, list)
        and count == len(rows)
        and all(isinstance(row, dict) for row in rows)
        and result.get("endpoint_uri") == "/v1/" + job["endpoint"]
    ):
        return ("UNCERTAIN", tier, None, ())
    if tier != "paid members":
        return ("UNCERTAIN", tier, count, ())
    if not rows:
        return ("EMPTY_RESPONSE", tier, 0, ())
    start, end = job["start_day"], job["end_day"]
    if job["endpoint"] != "tka" and not _dates_in_range(rows, start, end):
        return ("UNCERTAIN", tier, count, ())
    limit = body.get("limit")
    if limit is not None and count >= limit:
        return ("PARTIAL", tier, count, rows)
    return ("COMPLETE", tier, count, rows)


def retry_after(response, now):
    value = response.headers.get("Retry-After", "")
    if value.isascii() and value.isdigit():
        try:
            return now + dt.timedelta(seconds=max(60, int(value)))
        except (ValueError, OverflowError):
            return dt.datetime.max.replace(tzinfo=dt.UTC)
    try:
        return max(
            now + dt.timedelta(minutes=1),
            parsedate_to_datetime(value).astimezone(dt.UTC),
        )
    except (ValueError, TypeError, OverflowError):
        return now + dt.timedelta(minutes=30)


def capture(job, profile, root, now_clock, *, transport=None):
    endpoint = job["endpoint"]
    if endpoint not in ENDPOINTS.get(job["scope"], {}):
        raise ValueError("API_JOB_ENDPOINT_NOT_ALLOWED")
    body = json.loads(job["body"])
    with (
        _quiet_http_logs(),
        httpx.Client(
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(35, connect=8),
        ) as client,
    ):
        response = client.post(
            BASE_URL + endpoint,
            params={"api_key": profile.app_key},
            headers={"x-user-key": profile.auth_key, "Accept": "application/json"},
            json=body,
        )
    observed_at = now_clock()
    raw = response.content
    status, tier, count, rows = interpret(response.status_code, raw, job, body)
    store = ArtifactStore(root)
    if any(key.encode() in raw for key in (profile.app_key, profile.auth_key)):
        status, tier, count, rows, raw = (
            "RESPONSE_CONTAINS_CREDENTIAL",
            None,
            None,
            (),
            None,
        )
    raw_sha = store.put_blob(raw) if raw is not None else None
    receipt = {
        "schema_version": "jrdb-api-original-v1",
        "source": "jrdb_api",
        "scope": job["scope"],
        "endpoint": endpoint,
        "request_body_sha": identity_sha(body),
        "job_id": job["job_id"],
        "start_day": job["start_day"],
        "end_day": job["end_day"],
        "slot": job["slot"],
        "observed_at": observed_at.isoformat(),
        "http_status": response.status_code,
        "status": status,
        "membership_tier": tier,
        "row_count": count,
        "raw_sha256": raw_sha,
        "bytes": len(raw) if raw is not None else None,
        "historical_point_in_time_proven": False,
    }
    receipt["receipt_sha"] = identity_sha(receipt)
    store.write_json(f"receipts/{receipt['receipt_sha']}.json", receipt)
    return (
        receipt,
        rows,
        retry_after(response, observed_at) if status == "RATE_LIMITED" else None,
    )
