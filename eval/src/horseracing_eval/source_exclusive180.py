"""Stdlib-only source-mode and deployment checks; exclusive failures never select V5."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path

VERSION = "jrdb-jra-native180-v1"
CONTRACT_SHA = "0038f2e37673350ed4a08aadbd97399df1b55944a1872815bf00d64f729fef94"
MODE_KEYS = frozenset({"source_contract_version", "allowed_sources"})
MODEL_VERSIONS = {
    "win77": "mev-ens15-native180-77-v1",
    "win100": "mev-ens15-native180-t2m1-v1",
    "win112": "mev-ens15-native183-t2m1t1-v1",
    "winB50": "mev-ens15-native187-b50-v1",
    "winCLR": "mev-ens15-native191-clr-v1",
    "winSK": "mev-ens15-native201-sk-v1",
    "winSK10": "mev-ens15-native203-sk10-v1",
    "winSK204": "mev-ens15-native204-sk-market-v1",
}


class SourceNotReady(ValueError):
    """A first-party fixed contract code, distinct from external exception text."""


def require(condition, reason):
    if not condition:
        raise SourceNotReady(reason)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_only_mode(policy):
    """Only the explicit absence of both mode keys is a legacy policy."""
    require(isinstance(policy, dict), "SOURCE_POLICY_NOT_OBJECT")
    if not MODE_KEYS.intersection(policy):
        return False
    require(
        policy.get("source_contract_version") == VERSION
        and policy.get("allowed_sources") == ["jrdb", "jra_official"]
        and policy.get("netkeiba_enabled") is False
        and policy.get("jrdb_enabled") is True
        and policy.get("near_post_source") == "jra_official",
        "SOURCE_POLICY_NOT_EXCLUSIVE",
    )
    for key, minimum in (("jrdb_interval_seconds", 5), ("jra_official_interval_seconds", 5)):
        value = policy.get(key)
        require(
            type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            "SOURCE_INTERVAL_INVALID",
        )
    return True


def load_policy(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, "DUPLICATE_SOURCE_POLICY_KEY")
            value[key] = item
        return value

    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "SOURCE_POLICY_MISSING")
    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(value, dict), "SOURCE_POLICY_NOT_OBJECT")
    require(
        value.get("schema_version") == "172-v1"
        and type(value.get("collection_paused")) is bool
        and value.get("shared_limiter_enabled") is True,
        "SOURCE_POLICY_INVALID",
    )
    source_only_mode(value)
    return value


def validate_activation(value, *, policy, quality, quality_file_sha, day):
    require(isinstance(value, dict) and isinstance(quality, dict), "SOURCE_ACTIVATION_NOT_OBJECT")
    require(type(day) is dt.date, "SOURCE_SERVING_DAY_INVALID")
    require(source_only_mode(policy), "SOURCE_MODE_REQUIRED")
    require(
        value.get("activation_sha")
        == digest({k: v for k, v in value.items() if k != "activation_sha"})
        and value.get("status") == "ACTIVE"
        and value.get("source_contract_version") == VERSION
        and value.get("source_contract_sha") == CONTRACT_SHA
        and value.get("legacy_model_fallback_allowed") is False,
        "SOURCE_ACTIVATION_INVALID",
    )
    require(
        quality.get("status") == "PASS"
        and quality.get("source_contract_sha") == CONTRACT_SHA
        and quality.get("source_contract_version") == VERSION
        and quality.get("registration_sha") == value.get("registration_sha")
        and value.get("quality_file_sha") == quality_file_sha,
        "SOURCE_QUALITY_NOT_READY",
    )
    require(
        value.get("model_year") == 2026
        and value.get("serving_from") == "2026-11-09"
        and value.get("serving_through") == "2026-12-31"
        and dt.date(2026, 11, 9) <= day <= dt.date(2026, 12, 31),
        "SOURCE_MODEL_YEAR_UNSUPPORTED",
    )
    watermark = value.get("history_watermark", {})
    require(isinstance(watermark, dict), "SOURCE_HISTORY_NOT_OBJECT")
    require(
        watermark.get("status") == "NATIVE_HISTORY_COMPLETE"
        and watermark.get("source_contract_sha") == CONTRACT_SHA
        and watermark.get("base_through") == "2026-11-08"
        and type(watermark.get("unexplained_races")) is int
        and watermark["unexplained_races"] == 0,
        "SOURCE_HISTORY_NOT_READY",
    )
    from .source_calendar180 import required_history_days

    calendar = value.get("official_calendar")
    required = required_history_days(
        watermark.get("base_through"), day - dt.timedelta(days=1), calendar
    )
    days = watermark.get("history_days")
    require(
        isinstance(days, list) and all(isinstance(d, str) for d in days),
        "SOURCE_HISTORY_DAYS_INVALID",
    )
    require(len(days) == len(set(days)), "SOURCE_HISTORY_DAYS_AMBIGUOUS")
    require(
        {d.isoformat() for d in required} <= set(days),
        "SOURCE_SCHEDULED_HISTORY_MISSING",
    )
    coverage = watermark.get("race_coverage", [])
    require(
        isinstance(coverage, list) and all(isinstance(r, dict) for r in coverage),
        "SOURCE_HISTORY_COVERAGE_INVALID",
    )
    for record in coverage:
        rid, stamp = record.get("race_id"), record.get("day")
        require(
            isinstance(rid, str)
            and re.fullmatch(r"[0-9]{12}", rid) is not None
            and isinstance(stamp, str)
            and stamp in days,
            "SOURCE_HISTORY_KEYS_INVALID",
        )
        try:
            race_day = dt.date.fromisoformat(stamp)
        except ValueError:
            raise ValueError("SOURCE_HISTORY_DAY_INVALID") from None
        require(
            int(rid[:4]) == race_day.year
            and 1 <= int(rid[4:6]) <= 10
            and 1 <= int(rid[6:8]) <= 9
            and 1 <= int(rid[8:10]) <= 15
            and 1 <= int(rid[-2:]) <= 12,
            "SOURCE_HISTORY_RACE_ID_INVALID",
        )
    ids = [r.get("race_id") for r in coverage]
    require(len(ids) == len(set(ids)), "SOURCE_HISTORY_COVERAGE_AMBIGUOUS")
    for scheduled in required:
        stamp = scheduled.isoformat()
        rows = [r for r in coverage if r.get("day") == stamp]
        expected_venues = set(calendar["venues_by_day"][stamp])
        require(
            {str(r.get("race_id", ""))[4:6] for r in rows} == expected_venues,
            "SOURCE_HISTORY_VENUE_MISSING",
        )
        for venue in expected_venues:
            races = [r for r in rows if str(r.get("race_id", ""))[4:6] == venue]
            require(
                len(races) == 12
                and len({r["race_id"][:10] for r in races}) == 1
                and {str(r["race_id"])[-2:] for r in races} == {f"{n:02d}" for n in range(1, 13)}
                and all(
                    r.get("state") in {"published", "excluded_obstacle_scope"}
                    and r.get("expected_entries") == r.get("observed_entries")
                    and type(r.get("expected_entries")) is int
                    and type(r.get("observed_entries")) is int
                    and 1 <= r["expected_entries"] <= 18
                    for r in races
                ),
                "SOURCE_HISTORY_RACES_INCOMPLETE",
            )
    from .jrdb_production191 import validate_adoption as validate_clr

    clr = validate_clr(value, quality, day=day)
    if value.get("jrdb_sk_adoption") is not None:
        from .jrdb_production201 import validate_adoption as validate_sk

        require(clr is not None, "SOURCE_SK_REQUIRES_CLR_PREDECESSOR")
        validate_sk(value, day=day)
    if value.get("jrdb_sk10am_adoption") is not None:
        from .jrdb_production203 import validate_adoption as validate_sk10

        validate_sk10(value, day=day)
    if value.get("jrdb_sk_market_adoption") is not None:
        from .jrdb_production204 import validate_adoption as validate_sk204

        validate_sk204(value, day=day)
    if clr is None:
        from .jrdb_production183 import validate_adoption
        from .jrdb_production187 import validate_adoption as validate_blend

        validate_adoption(value, quality, day=day)
        validate_blend(value, quality, day=day)
    return value


def unavailable(reason):
    return {
        "status": "UNAVAILABLE",
        "reason": reason,
        "source_contract_version": VERSION,
        "effective_model_version": None,
        "legacy_fallback_allowed": False,
    }
