"""Positive source and model-input contract, independent of legacy lookup tables."""

from __future__ import annotations

import json
import re
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.records import identity_sha

VERSION = "jrdb-jra-native180-v1"
ALLOWED_SOURCES = ("jrdb", "jra_official")
CONTRACT = {
    "version": VERSION,
    "feature_sources": ALLOWED_SOURCES,
    "payout_sources": ("jrdb_result", "jra_official_result"),
    "history_from": "2007-01-01",
    "historical_through": "2026-11-08",
    "native_person_keys": ("jrdb:jockey:NNNNN", "jrdb:trainer:NNNNN"),
    "categorical_source": "JRDB_NATIVE_TRAIN_ONLY_DICTIONARY",
    "legacy_mapping_dependency": False,
    "legacy_model_fallback_allowed": False,
    "historical_point_in_time_proven": False,
    "baseline_features": 77,
    "additional_groups": ("T2", "M1"),
    "additional_features": 23,
}
CONTRACT_SHA = identity_sha(CONTRACT)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_policy(value: dict) -> dict:
    require(
        value.get("source_contract_version") == VERSION
        and value.get("allowed_sources") == list(ALLOWED_SOURCES)
        and value.get("netkeiba_enabled") is False
        and value.get("jrdb_enabled") is True
        and value.get("near_post_source") == "jra_official",
        "SOURCE_POLICY_NOT_EXCLUSIVE",
    )
    for name, minimum in (("jrdb_interval_seconds", 5), ("jra_official_interval_seconds", 10)):
        interval = value.get(name)
        require(
            type(interval) in (int, float) and minimum <= interval < float("inf"),
            "SOURCE_INTERVAL_INVALID",
        )
    return value


def load_policy(path: Path | str) -> dict:
    value = json.loads(Path(path).read_bytes())
    require(isinstance(value, dict), "SOURCE_POLICY_NOT_OBJECT")
    return validate_policy(value)


def native_person_id(kind: str, code) -> str | None:
    require(kind in {"jockey", "trainer"}, "NATIVE_PERSON_KIND_INVALID")
    if code is None or str(code).strip() == "":
        return None
    code = str(code).strip()
    require(re.fullmatch(r"\d{5}", code) is not None, "NATIVE_PERSON_CODE_INVALID")
    if code == "00000":
        return None
    return f"jrdb:{kind}:{code}"


def require_model_contract(manifest: dict) -> None:
    require(
        manifest.get("source_contract_sha") == CONTRACT_SHA
        and manifest.get("source_contract_version") == VERSION
        and manifest.get("legacy_mapping_dependency") is False,
        "MODEL_SOURCE_NOT_EXCLUSIVE",
    )
