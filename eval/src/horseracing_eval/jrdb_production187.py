"""Stdlib-only API authorization for the explicitly adopted raw50/50 ensemble."""

import datetime as dt
import hashlib
import json
from pathlib import Path

MODEL_VERSION = "mev-ens15-native187-b50-v1"
AUTHORIZATION = "ADOPT_B50_SMALL_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
WEIGHTS = {"win112": 0.5, "win128": 0.5}


def head_quality(quality, head):
    if head == "winB50":
        return quality.get("blended_heads", {}).get(head)
    from .jrdb_production183 import head_quality as previous

    return previous(quality, head)


def validate_adoption(activation, quality, *, day):
    from .source_exclusive180 import CONTRACT_SHA, VERSION, digest, require

    descriptor = activation.get("jrdb_b50_adoption")
    if descriptor is None:
        require(not quality.get("blended_heads"), "B50_HEAD_WITHOUT_AUTHORIZATION")
        return None
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "B50_PROMOTION_DESCRIPTOR_INVALID",
    )
    path = Path(descriptor["promotion_path"])
    require(
        path.is_absolute()
        and ".." not in path.parts
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents))
        and path.stat().st_size < 2_000_000,
        "B50_PROMOTION_FILE_REQUIRED",
    )
    raw = path.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == descriptor["promotion_file_sha"], "B50_PROMOTION_CHANGED"
    )

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "B50_DUPLICATE_PROMOTION_KEY")
            result[key] = value
        return result

    value = json.loads(
        raw,
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "B50_NONFINITE_PROMOTION"),
    )
    require(
        isinstance(value, dict)
        and value.get("promotion_sha")
        == digest({k: v for k, v in value.items() if k != "promotion_sha"}),
        "B50_PROMOTION_SEAL_INVALID",
    )
    require(
        value.get("schema_version") == "jrdb-b50-promotion187-v1"
        and value.get("status") == "PROMOTED"
        and value.get("model_version") == MODEL_VERSION
        and value.get("user_authorization") == AUTHORIZATION
        and value.get("source_contract_sha") == CONTRACT_SHA
        and value.get("source_contract_version") == VERSION
        and value.get("baseline_registration_sha") == activation.get("registration_sha")
        and value.get("parent112_adoption") == activation.get("jrdb112_adoption")
        and value.get("weights") == WEIGHTS
        and value.get("research_improvement_supported") is False
        and value.get("noninferiority_pass") is True
        and value.get("automatic_adoption") is False
        and value.get("research_artifacts_modified") is False
        and value.get("probability_renormalization") is False
        and value.get("calibration_fit") is False
        and value.get("new_fits") == 0,
        "B50_ADOPTION_NOT_AUTHORIZED",
    )
    effective = dt.date.fromisoformat(value["effective_from"])
    require(
        type(day) is dt.date
        and dt.date(2026, 11, 17) <= effective <= day <= dt.date(2026, 12, 31)
        and value.get("effective_through") == "2026-12-31",
        "B50_ADOPTION_NOT_EFFECTIVE",
    )
    require(
        quality.get("jrdb_b50_adoption") == descriptor
        and quality.get("jrdb_b50_promotion_sha") == value["promotion_sha"]
        and quality.get("blended_heads") == {"winB50": "PASS"}
        and quality.get("adopted_heads") == {"win112": "PASS"},
        "B50_QUALITY_BINDING_DIFFERS",
    )
    decision = quality.get("blend_adoption_decision", {})
    require(
        decision.get("authorization") == AUTHORIZATION
        and decision.get("promotion_sha") == value["promotion_sha"]
        and decision.get("research_improvement_supported") is False
        and decision.get("noninferiority_pass") is True
        and decision.get("statistical_superiority_claimed") is False
        and decision.get("automatic_adoption") is False
        and decision.get("historical_point_in_time_proven") is False
        and decision.get("prospective_roi_proven") is False,
        "B50_QUALITY_AUTHORIZATION_CHANGED",
    )
    return value
