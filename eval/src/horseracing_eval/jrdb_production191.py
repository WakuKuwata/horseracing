"""Stdlib-only authorization for explicitly adopted191 CLR probabilities."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

MODEL_VERSION = "mev-ens15-native191-clr-v1"
AUTHORIZATION = "ADOPT_CLR_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
REGISTRATION_SHA = "b9bb520ac8d0ae906e5843c3451fa68f83504cb87a83ac7a25ab6e2f3298fa1d"
WEIGHTS = {"win112": 0.5, "winCLR": 0.5}
SHA = re.compile(r"[a-f0-9]{64}")
OBJECTIVE_PROFILE = {
    "version": "jrdb-race-conditional190-v1",
    "objective": "winner_negative_log_likelihood",
    "group": "contiguous complete race field with exactly one winner",
    "gradient": "softmax(score)-won",
    "hessian": "diagonal max(p*(1-p),1e-6)",
    "hessian_floor": 1e-6,
    "initial_score": "zero,no market offset",
    "prediction": "native raw_score then one within-race softmax",
    "post_blend_normalization": False,
    "calibration_fit": False,
    "threads": 1,
}


def head_quality(quality, head):
    if head == "winCLR":
        return quality.get("blended_heads", {}).get(head)
    from .jrdb_production187 import head_quality as previous

    return previous(quality, head)


def _object(path, expected, *, reason):
    from .source_exclusive180 import require

    require(isinstance(path, str), reason)
    p = Path(path)
    require(
        p.is_absolute()
        and ".." not in p.parts
        and p.is_file()
        and not any(x.is_symlink() for x in (p, *p.parents))
        and p.stat().st_size < 2_000_000
        and isinstance(expected, str)
        and SHA.fullmatch(expected) is not None,
        reason,
    )
    raw = p.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, reason)

    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, "CLR_DUPLICATE_AUTHORIZATION_KEY")
            value[key] = item
        return value

    value = json.loads(
        raw,
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "CLR_NONFINITE_AUTHORIZATION"),
    )
    require(isinstance(value, dict), reason)
    return value


def fallback_quality(quality):
    """Use the actual pinned187 document, never a relaxed copy of its strict head map."""
    from .source_exclusive180 import require

    require(isinstance(quality, dict), "CLR_QUALITY_NOT_OBJECT")
    if quality.get("jrdb_clr_adoption") is None:
        return quality
    path, expected = quality.get("previous_quality_path"), quality.get("previous_quality_file_sha")
    require(isinstance(path, str), "CLR_FALLBACK_QUALITY_REQUIRED")
    value = _object(path, expected, reason="CLR_FALLBACK_QUALITY_CHANGED")
    require(
        value.get("status") == "PASS"
        and value.get("blended_heads") == {"winB50": "PASS"}
        and value.get("adopted_heads") == {"win112": "PASS"}
        and value.get("jrdb_clr_adoption") is None,
        "CLR_FALLBACK_QUALITY_NOT_B50",
    )
    return value


def validate_adoption(activation, quality, *, day):
    from .jrdb_production183 import validate_adoption as validate112
    from .jrdb_production187 import validate_adoption as validate_b50
    from .source_exclusive180 import CONTRACT_SHA, VERSION, digest, require

    descriptor = activation.get("jrdb_clr_adoption")
    if descriptor is None:
        require(
            quality.get("jrdb_clr_adoption") is None
            and "winCLR" not in quality.get("blended_heads", {})
            and quality.get("jrdb_clr_promotion_sha") is None,
            "CLR_HEAD_WITHOUT_AUTHORIZATION",
        )
        return None
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "CLR_PROMOTION_DESCRIPTOR_INVALID",
    )
    value = _object(
        descriptor["promotion_path"],
        descriptor["promotion_file_sha"],
        reason="CLR_PROMOTION_CHANGED",
    )
    require(
        value.get("promotion_sha")
        == digest({k: v for k, v in value.items() if k != "promotion_sha"}),
        "CLR_PROMOTION_SEAL_INVALID",
    )
    require(
        value.get("schema_version") == "jrdb-clr-promotion191-v1"
        and value.get("status") == "PROMOTED"
        and value.get("model_version") == MODEL_VERSION
        and value.get("user_authorization") == AUTHORIZATION
        and value.get("registration_sha") == REGISTRATION_SHA
        and value.get("baseline_registration_sha") == activation.get("registration_sha")
        and value.get("source_contract_sha") == CONTRACT_SHA
        and value.get("source_contract_version") == VERSION
        and value.get("weights") == WEIGHTS
        and value.get("parent112_adoption") == activation.get("jrdb112_adoption")
        and value.get("fallback_b50_adoption") == activation.get("jrdb_b50_adoption")
        and value.get("noninferiority_pass") is True
        and value.get("research_improvement_supported") is False
        and value.get("statistical_superiority_claimed") is False
        and value.get("automatic_adoption") is False
        and value.get("historical_point_in_time_proven") is False
        and value.get("prospective_improvement_proven") is False
        and value.get("research_artifacts_modified") is False
        and type(value.get("new_fits")) is int
        and value["new_fits"] == 0
        and value.get("probability_renormalization") is False
        and value.get("calibration_fit") is False
        and value.get("relative_input_unavailable_fallback") == "winB50"
        and value.get("objective_profile") == OBJECTIVE_PROFILE,
        "CLR_ADOPTION_NOT_AUTHORIZED",
    )
    try:
        effective = dt.date.fromisoformat(value["effective_from"])
        authorized = dt.date.fromisoformat(value["authorized_jst_date"])
    except (KeyError, TypeError, ValueError):
        require(False, "CLR_ADOPTION_DATE_INVALID")
    require(
        type(day) is dt.date
        and dt.date(2026, 11, 17) <= effective == authorized <= day <= dt.date(2026, 12, 31)
        and value.get("effective_through") == "2026-12-31",
        "CLR_ADOPTION_NOT_EFFECTIVE",
    )
    for name in ("model_manifest_shas", "model_shas", "completed_receipt_shas"):
        hashes = value.get(name)
        require(
            isinstance(hashes, list)
            and len(hashes) == 15
            and all(isinstance(x, str) and SHA.fullmatch(x) for x in hashes)
            and len(set(hashes)) == 15,
            "CLR_COMPLETE_SEED_BINDING_REQUIRED",
        )
    receipts = value.get("receipt_file_shas", {})
    require(
        isinstance(receipts, dict)
        and set(receipts) == set(map(str, range(1, 16)))
        and all(isinstance(x, str) and SHA.fullmatch(x) for x in receipts.values()),
        "CLR_COMPLETE_SEED_BINDING_REQUIRED",
    )
    numeric, categorical = value.get("feature_numeric"), value.get("feature_categorical")
    require(
        isinstance(numeric, list)
        and isinstance(categorical, list)
        and len(numeric) == 120
        and len(categorical) == 26
        and all(isinstance(x, str) and x for x in numeric + categorical)
        and len(set(numeric + categorical)) == 146,
        "CLR_FEATURE_SCHEMA_INVALID",
    )
    require(
        quality.get("jrdb_clr_adoption") == descriptor
        and quality.get("jrdb_clr_promotion_sha") == value["promotion_sha"]
        and quality.get("blended_heads") == {"winB50": "PASS", "winCLR": "PASS"}
        and quality.get("adopted_heads") == {"win112": "PASS"}
        and quality.get("previous_quality_path") == value.get("previous_quality_path")
        and quality.get("previous_quality_file_sha") == value.get("previous_quality_file_sha"),
        "CLR_QUALITY_BINDING_DIFFERS",
    )
    previous = fallback_quality(quality)
    require(quality.get("heads") == previous.get("heads"), "CLR_FALLBACK_HEADS_CHANGED")
    validate112(activation, previous, day=day)
    old = validate_b50(activation, previous, day=day)
    require(
        old is not None and value.get("fallback_b50_promotion_sha") == old["promotion_sha"],
        "CLR_FALLBACK_PROMOTION_CHANGED",
    )
    decision = quality.get("clr_adoption_decision", {})
    require(
        isinstance(decision, dict)
        and decision.get("authorization") == AUTHORIZATION
        and decision.get("basis") == "EXPLICIT_USER_ADOPTION_WITH_99PCT_NONINFERIORITY"
        and decision.get("promotion_sha") == value["promotion_sha"]
        and decision.get("research_improvement_supported") is False
        and decision.get("noninferiority_pass") is True
        and decision.get("statistical_superiority_claimed") is False
        and decision.get("automatic_adoption") is False
        and decision.get("historical_point_in_time_proven") is False
        and decision.get("prospective_roi_proven") is False,
        "CLR_QUALITY_AUTHORIZATION_CHANGED",
    )
    return value
