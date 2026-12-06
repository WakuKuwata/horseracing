"""Stdlib-only authorization for the explicitly adopted 112-column head."""

import datetime as dt
import hashlib
import json
from pathlib import Path

MODEL_VERSION = "mev-ens15-native183-t2m1t1-v1"
AUTHORIZATION = "ADOPT_SMALL_POINT_IMPROVEMENT_WITH_NONINFERIORITY"


def head_quality(quality, head):
    return quality.get("adopted_heads" if head == "win112" else "heads", {}).get(head)


def validate_adoption(activation, quality, *, day):
    from .source_exclusive180 import CONTRACT_SHA, VERSION, digest, require

    descriptor = activation.get("jrdb112_adoption")
    if descriptor is None:
        require(not quality.get("adopted_heads"), "ADOPTED_HEAD_WITHOUT_AUTHORIZATION")
        return None
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "JRDB112_PROMOTION_DESCRIPTOR_INVALID",
    )
    path = Path(descriptor["promotion_path"])
    require(
        path.is_absolute()
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents))
        and path.stat().st_size < 2_000_000,
        "JRDB112_PROMOTION_FILE_REQUIRED",
    )
    raw = path.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == descriptor["promotion_file_sha"],
        "JRDB112_PROMOTION_CHANGED",
    )
    value = json.loads(raw)
    require(
        isinstance(value, dict)
        and value.get("promotion_sha")
        == digest({k: v for k, v in value.items() if k != "promotion_sha"}),
        "JRDB112_PROMOTION_SEAL_INVALID",
    )
    require(
        value.get("status") == "PROMOTED"
        and value.get("model_version") == MODEL_VERSION
        and value.get("user_authorization") == AUTHORIZATION
        and value.get("source_contract_sha") == CONTRACT_SHA
        and value.get("source_contract_version") == VERSION
        and value.get("baseline_registration_sha") == activation.get("registration_sha")
        and value.get("research_improvement_supported") is False
        and value.get("noninferiority_pass") is True
        and value.get("automatic_adoption") is False,
        "JRDB112_ADOPTION_NOT_AUTHORIZED",
    )
    require(
        dt.date.fromisoformat(value["effective_from"]) <= day,
        "JRDB112_ADOPTION_NOT_EFFECTIVE",
    )
    require(
        quality.get("jrdb112_promotion_sha") == value["promotion_sha"]
        and quality.get("adopted_heads") == {"win112": "PASS"},
        "JRDB112_QUALITY_BINDING_DIFFERS",
    )
    return value
