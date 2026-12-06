"""Authorization and receipt checks for the early 10:00-trained S+K parent."""

from __future__ import annotations

import datetime as dt

from .jrdb_production201 import SHA, read_ref, regular
from .source_exclusive180 import CONTRACT_SHA, VERSION, require

HEAD = "winSK10"
MODEL_VERSION = "mev-ens15-native203-sk10-v1"
EFFECTIVE_FROM = dt.date(2026, 11, 21)
EFFECTIVE_THROUGH = dt.date(2026, 12, 31)
MIN_SECONDS_TO_POST = 3600
CONDITIONAL_WEIGHT = 0.648
AUTHORIZATION = "ADOPT_SK10AM_ONLY_ABOVE_60_MINUTES"


def enabled_for(activation, day):
    return (
        activation.get("jrdb_sk10am_adoption") is not None
        and EFFECTIVE_FROM <= day <= EFFECTIVE_THROUGH
    )


def validate_promotion(activation):
    descriptor = activation.get("jrdb_sk10am_adoption")
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "SK10AM_PROMOTION_DESCRIPTOR_INVALID",
    )
    release = read_ref(
        {"path": descriptor["promotion_path"], "file_sha": descriptor["promotion_file_sha"]},
        "promotion_sha",
    )
    require(
        release.get("schema_version") == "jrdb-sk10am-promotion203-v1"
        and release.get("user_authorization") == AUTHORIZATION
        and release.get("head") == HEAD
        and release.get("model_version") == MODEL_VERSION
        and release.get("source_contract_sha") == CONTRACT_SHA
        and release.get("source_contract_version") == VERSION
        and release.get("effective_from") == EFFECTIVE_FROM.isoformat()
        and release.get("effective_through") == EFFECTIVE_THROUGH.isoformat()
        and release.get("old_sk_adoption") == activation.get("jrdb_sk_adoption")
        and release.get("parent112_adoption") == activation.get("jrdb112_adoption")
        and isinstance(release.get("old_sk_adoption"), dict)
        and isinstance(release.get("parent112_adoption"), dict)
        and release.get("dynamics") is False
        and release.get("prospective_improvement_proven") is False,
        "SK10AM_ADOPTION_NOT_AUTHORIZED",
    )
    policy = activation.get("sk_time_blend_policy", {})
    require(
        policy.get("early_threshold_seconds") == MIN_SECONDS_TO_POST
        and policy.get("early_conditional_weight") == CONDITIONAL_WEIGHT
        and policy.get("default_conditional_weight") == 0.5,
        "SK10AM_TIME_POLICY_DIFFERS",
    )
    reg = read_ref(release["experiment_registration"])
    report = read_ref(release["experiment_report"])
    old = release["old_sk_adoption"]
    predecessor = read_ref({"path": old["promotion_path"], "file_sha": old["promotion_file_sha"]})
    require(
        reg.get("training_years") == [2021, 2022, 2023]
        and sum(reg["cohort"][str(year)]["races"] for year in reg["training_years"]) == 6747
        and reg.get("conditional_weight") == CONDITIONAL_WEIGHT
        and reg.get("training_rounds") == 300
        and reg.get("numeric") == predecessor["feature_numeric"]
        and reg.get("categorical") == predecessor["feature_categorical"]
        and report.get("status") == "COMPARED"
        and report.get("registration_sha") == release["experiment_registration"]["file_sha"]
        and report.get("new_fits") == 15
        and report["results"]["pooled"]["refit_vs_current"]["ci_high"] < -0.02
        and report["results"]["pooled"]["refit_vs_current"]["raw_quality_pass"] is True,
        "SK10AM_EXPERIMENT_EVIDENCE_DIFFERS",
    )
    require(
        [item.get("seed") for item in release["models"]] == list(range(1, 16)),
        "SK10AM_SEEDS_INCOMPLETE",
    )
    for item in release["models"]:
        model = item["model"]
        completion = read_ref(item["completion"])
        require(
            set(model) == {"path", "file_sha"}
            and SHA.fullmatch(str(model["file_sha"]))
            and regular(model["path"])
            and completion.get("seed") == item["seed"]
            and completion.get("model_sha") == model["file_sha"]
            and completion.get("registration_sha") == release["experiment_registration"]["file_sha"]
            and completion.get("native_replay_equal") is True
            and completion.get("actual_rounds") == 300,
            "SK10AM_MODEL_EVIDENCE_DIFFERS",
        )
    return release, reg


def validate_adoption(activation, *, day):
    if activation.get("jrdb_sk10am_adoption") is None:
        return None
    release, _ = validate_promotion(activation)
    return release if enabled_for(activation, day) else None


def validate_receipt(receipt, activation):
    release = validate_adoption(activation, day=dt.date.fromisoformat(receipt["race_date"]))
    audit = receipt.get("prediction_audit", {})
    blend = audit.get("sk_blend", {})
    rid = receipt["race_id"]
    post = dt.datetime.fromisoformat(receipt["projection_audit"]["post_times"][rid])
    computed = dt.datetime.fromisoformat(receipt["computed_at"])
    model_shas = [item["model"]["file_sha"] for item in release["models"]] if release else []
    require(
        release is not None
        and audit.get("head") == HEAD
        and audit.get("model_shas", {}).get(HEAD) == model_shas
        and blend.get("conditional_heads_by_race") == {rid: HEAD}
        and blend.get("weights") == {"win112": 1 - CONDITIONAL_WEIGHT, "winSK": CONDITIONAL_WEIGHT}
        and blend.get("computed_at") == receipt["computed_at"]
        and (post - computed).total_seconds() > MIN_SECONDS_TO_POST,
        "SOURCE_SK10AM_RECEIPT_NOT_QUALIFIED",
    )
