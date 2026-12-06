"""Authorization and receipt validation for the early long-history S+K release."""

from __future__ import annotations

import datetime as dt
import math

from . import jrdb_production203 as prior
from .jrdb_production201 import read_ref, regular
from .source_exclusive180 import CONTRACT_SHA, VERSION, digest, require

HEAD = "winSK204"
MARKET_HEAD = "marketSK204"
MODEL_VERSION = "mev-ens15-native204-sk-market-v1"
ADOPTION_KEY = "jrdb_sk_market_adoption"
ANNUAL_KEY = "jrdb_sk_market_annual_winner"
ANNUAL_HEAD = "winSK204Annual15"
ANNUAL_AUTHORIZATION = "ADOPT_ANNUAL_SK204_WINNER_ABOVE_60_MINUTES"
AUTHORIZATION = "ADOPT_LONG_SK_WITH_RELATIVE_ODDS_CHANGE_ABOVE_60_MINUTES"
EFFECTIVE_FROM = prior.EFFECTIVE_FROM
EFFECTIVE_THROUGH = prior.EFFECTIVE_THROUGH
THRESHOLD_SECONDS = prior.MIN_SECONDS_TO_POST
CONDITIONAL_WEIGHT = prior.CONDITIONAL_WEIGHT
MIN_LEAD_MINUTES = 90
MARKET_ROUNDS = 160
CORRECTION_WEIGHT = 0.5
MARKET_LOG_CHANGE_CAP = 0.35
CORRECTION = "log(softmax(log(q_10am)+mean_seed_delta)/q_10am), clip, then scale"
CALIBRATION_KEY = "jrdb_sk_market_calibration"
CALIBRATION_EXPONENT = 1.045513
CALIBRATION_METHOD = "race_mass_preserving_power"


def active_calibration(activation, day):
    """The 204 calendar also defines when its approved calibration may run."""
    if active_early_head(activation, day) == HEAD:
        return activation.get(CALIBRATION_KEY)
    return None


def calibrate_win(probabilities, exponent):
    """Sharpen the blended win vector while retaining its total probability mass."""
    require(
        exponent == CALIBRATION_EXPONENT
        and all(type(p) in (int, float) and 0 <= p <= 1 for p in probabilities)
        and any(probabilities),
        "SK204_CALIBRATION_INPUT_INVALID",
    )
    total = math.fsum(probabilities)
    maximum = max(probabilities)
    powered = [(p / maximum) ** exponent for p in probabilities]
    powered_mass = math.fsum(powered)
    adjusted = [(p / powered_mass) * total for p in powered]
    if max(adjusted) > 1:
        return probabilities, False
    return adjusted, True


def _validate_calibration(activation, release):
    if CALIBRATION_KEY not in activation:
        return
    policy = activation[CALIBRATION_KEY]
    require(
        isinstance(policy, dict)
        and set(policy) == {"method", "exponent", "experiment_report"}
        and policy["method"] == CALIBRATION_METHOD
        and policy["exponent"] == CALIBRATION_EXPONENT,
        "SK204_CALIBRATION_POLICY_DIFFERS",
    )
    report = read_ref(policy["experiment_report"])
    ref = report["registration"]
    registration = read_ref({"path": ref["path"], "file_sha": ref["sha256"]})
    original = release["experiment_report"]
    calibration = report["calibration"]
    comparison = report["results"]["pooled"]["calibration_only"]
    require(
        report.get("status") == "COMPARED"
        and report.get("races") == 6249
        and registration.get("current_204") == {"path": original["path"], "sha256": original["file_sha"]}
        and calibration.get("calibration_year") == 2023
        and calibration.get("calibration_forecast_training_cutoff") == "2022-12-31"
        and round(calibration["exponent"], 6) == CALIBRATION_EXPONENT
        and comparison.get("ci_high", 1) < 0
        and comparison.get("raw_quality_pass") is True,
        "SK204_CALIBRATION_EVIDENCE_DIFFERS",
    )


def active_early_head(activation, day):
    if activation.get(ADOPTION_KEY) is not None and EFFECTIVE_FROM <= day <= EFFECTIVE_THROUGH:
        return HEAD
    return prior.HEAD if prior.enabled_for(activation, day) else None


def _document(descriptor):
    return read_ref(
        {"path": descriptor["promotion_path"], "file_sha": descriptor["promotion_file_sha"]},
        "promotion_sha",
    )


def validate_promotion(activation):
    descriptor = activation.get(ADOPTION_KEY)
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "SK204_PROMOTION_DESCRIPTOR_INVALID",
    )
    release = _document(descriptor)
    require(
        release.get("schema_version") == "jrdb-sk-market-promotion204-v1"
        and release.get("user_authorization") == AUTHORIZATION
        and release.get("head") == HEAD
        and release.get("model_version") == MODEL_VERSION
        and release.get("source_contract_sha") == CONTRACT_SHA
        and release.get("source_contract_version") == VERSION
        and release.get("effective_from") == EFFECTIVE_FROM.isoformat()
        and release.get("effective_through") == EFFECTIVE_THROUGH.isoformat()
        and release.get("parent112_adoption") == activation.get("jrdb112_adoption")
        and release.get("old_sk_adoption") == activation.get("jrdb_sk_adoption")
        and isinstance(release.get("parent112_adoption"), dict)
        and isinstance(release.get("old_sk_adoption"), dict)
        and activation.get("jrdb_sk10am_adoption") is None
        and release.get("prospective_improvement_proven") is False,
        "SK204_ADOPTION_NOT_AUTHORIZED",
    )
    policy = activation.get("sk_time_blend_policy", {})
    require(
        policy.get("early_threshold_seconds") == THRESHOLD_SECONDS
        and policy.get("early_conditional_weight") == CONDITIONAL_WEIGHT
        and policy.get("default_conditional_weight") == 0.5,
        "SK204_TIME_POLICY_DIFFERS",
    )
    predecessor = _document(release["old_sk_adoption"])
    prior_release = _document(release["prior_early_adoption"])
    reg = read_ref(release["experiment_registration"])
    protocol = read_ref(release["evaluation_registration"])
    report = read_ref(release["experiment_report"])
    require(
        reg.get("long_training_years") == list(range(2010, 2024))
        and sum(reg["train_races_by_year"].values()) == 31356
        and set(reg["train_races_by_year"]) == {str(y) for y in range(2010, 2024)}
        and reg.get("baseline_registration_sha")
        == prior_release["experiment_registration"]["file_sha"]
        and reg.get("conditional_weight") == CONDITIONAL_WEIGHT
        and reg.get("early_hhmm") == 1000 and reg.get("min_post_hhmm") == 1130
        and reg.get("numeric") == predecessor["feature_numeric"]
        and reg.get("categorical") == predecessor["feature_categorical"]
        and protocol.get("input_registration", {}).get("sha256")
        == release["experiment_registration"]["file_sha"]
        and protocol.get("correction") == CORRECTION
        and protocol.get("coefficient") == reg.get("correction_weight") == CORRECTION_WEIGHT
        and protocol.get("clip") == reg.get("market_log_change_cap") == MARKET_LOG_CHANGE_CAP
        and report.get("closing_prices_used_at_inference") is False
        and report.get("evaluation_registration_sha")
        == release["evaluation_registration"]["file_sha"]
        and report.get("status") == "COMPARED",
        "SK204_EXPERIMENT_EVIDENCE_DIFFERS",
    )
    for period in ("2024", "2025", "2026", "pooled"):
        result = report["results"][period]["long_market_vs_current"]
        require(
            result["ci_high"] < 0 and result["raw_quality_pass"] is True,
            "SK204_HISTORICAL_QUALITY_NOT_PASS",
        )
    _validate_calibration(activation, release)
    models = release["models"]
    require(set(models) == {HEAD, MARKET_HEAD}, "SK204_COMPONENTS_INCOMPLETE")
    for head, count, mode, rounds in (
        (HEAD, 15, "long_win", 300), (MARKET_HEAD, 3, "long_market", MARKET_ROUNDS),
    ):
        require(
            [m["seed"] for m in models[head]] == list(range(1, count + 1)),
            "SK204_COMPLETE_SEEDS_REQUIRED",
        )
        for item in models[head]:
            source = read_ref(item["completion"])
            require(
                regular(item["model"]["path"])
                and source.get("mode") == mode
                and source.get("seed") == item["seed"]
                and source.get("reg_sha") == release["experiment_registration"]["file_sha"]
                and source.get("rounds") == rounds
                and source.get("native_replay_equal") is True
                and source.get("model") == {
                    "path": item["model"]["path"], "sha256": item["model"]["file_sha"],
                },
                "SK204_MODEL_EVIDENCE_DIFFERS",
            )
    return release, reg


def validate_annual_winner(activation):
    descriptor = activation.get(ANNUAL_KEY)
    if descriptor is None:
        return None
    require(
        isinstance(descriptor, dict) and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "SK204_ANNUAL_DESCRIPTOR_INVALID",
    )
    release = _document(descriptor)
    start = dt.date.fromisoformat(release["effective_from"])
    require(
        release.get("schema_version") == "jrdb-sk204-annual-winner-v1"
        and release.get("user_authorization") == ANNUAL_AUTHORIZATION
        and release.get("source_contract_sha") == CONTRACT_SHA
        and release.get("incumbent") == activation.get(ADOPTION_KEY)
        and release.get("calibration") == activation.get(CALIBRATION_KEY)
        and isinstance(release.get("calibration"), dict)
        and EFFECTIVE_FROM <= start <= EFFECTIVE_THROUGH
        and start.year == activation["model_year"]
        and release.get("effective_through") == EFFECTIVE_THROUGH.isoformat(),
        "SK204_ANNUAL_RELEASE_INVALID",
    )
    report = read_ref(release["experiment_report"])
    plan_ref = report["registration"]
    plan = read_ref({"path": plan_ref["path"], "file_sha": plan_ref["sha256"]})
    spec_ref = plan["feature_spec"]
    spec = read_ref({"path": spec_ref["path"], "file_sha": spec_ref["sha256"]})
    comparison = report["comparisons"]["annual15_vs_current204"]
    models = release["models"]
    fits = report["fit_receipts"]
    require(
        report.get("status") == "COMPLETED"
        and report.get("current204_AA") is True and report.get("annual3_AA") is True
        and comparison["delta_nll"] < 0 and comparison["raw_quality_pass"] is True
        and report["n_races"] == plan["evaluation_races"] == 1872
        and plan["train_years"] == [2010, start.year - 1]
        and plan["evaluation_year"] == start.year and plan["rounds"] == 300
        and plan["train_last"] < plan["evaluation_first"]
        and plan["evaluation_last"] < start.isoformat()
        and len(models) == len(fits) == len(report["models"]) == 15
        and [m["seed"] for m in models] == list(range(1, 16)),
        "SK204_ANNUAL_STUDY_INVALID",
    )
    for item, fit_ref, model_ref in zip(models, fits, report["models"], strict=True):
        model = {"path": model_ref["path"], "file_sha": model_ref["sha256"]}
        fit = {"path": fit_ref["path"], "file_sha": fit_ref["sha256"]}
        evidence = read_ref(fit)
        require(
            item["model"] == model and item["completion"] == fit
            and evidence["seed"] == item["seed"] and evidence["model"] == model_ref
            and evidence["feature_spec"]["sha256"] == spec_ref["sha256"]
            and evidence["train_end"] == plan["train_last"]
            and evidence["train_rows"] == plan["train_rows"]
            and evidence["train_races"] == plan["train_races"]
            and evidence["test_year"] == start.year
            and evidence.get("rounds", plan["rounds"]) == plan["rounds"]
            and evidence.get("native_replay_equal") is True,
            "SK204_ANNUAL_MODEL_EVIDENCE_INVALID",
        )
    return release, spec, plan["train_years"]


def annual_winner_applies(activation, day):
    return (
        activation.get(ANNUAL_KEY) is not None
        and activation.get(ADOPTION_KEY) is not None
        and _document(activation[ANNUAL_KEY])["effective_from"] <= day.isoformat()
        and day <= EFFECTIVE_THROUGH
    )


def validate_adoption(activation, *, day):
    if activation.get(ADOPTION_KEY) is None:
        return None
    release, _ = validate_promotion(activation)
    validate_annual_winner(activation)
    return release if active_early_head(activation, day) == HEAD else None


def lead_minutes(post, official_at):
    require(
        post.tzinfo is not None and official_at.tzinfo is not None and official_at < post,
        "SK204_QUOTE_TIME_INVALID",
    )
    return int((post - official_at).total_seconds() // 60)


def validate_receipt(receipt, activation):
    day = dt.date.fromisoformat(receipt["race_date"])
    release = validate_adoption(activation, day=day)
    require(release is not None, "SOURCE_SK204_RECEIPT_NOT_QUALIFIED")
    rid = receipt["race_id"]
    audit = receipt["prediction_audit"]
    blend = audit["sk_blend"]
    post = dt.datetime.fromisoformat(receipt["projection_audit"]["post_times"][rid])
    computed = dt.datetime.fromisoformat(receipt["computed_at"])
    adjustment = blend["market_adjustment_by_race"][rid]
    official_at = dt.datetime.fromisoformat(adjustment["official_quote_at"])
    lead = lead_minutes(post, official_at)
    quotes = [
        r for r in receipt["official_receipts"]
        if r.get("race_id") == rid and r.get("kind") == "odds" and r.get("source") == "jra_official"
        and digest(r) == adjustment["quote_receipt_sha"]
    ]
    require(
        len(quotes) == 1
        and dt.datetime.fromisoformat(quotes[0]["official_at"]) == official_at
        and official_at <= dt.datetime.fromisoformat(quotes[0]["observed_at"]) <= computed
        and (post - computed).total_seconds() > THRESHOLD_SECONDS
        and audit.get("head") == HEAD
        and blend.get("conditional_heads_by_race") == {rid: HEAD}
        and blend.get("weights") == {"win112": 1 - CONDITIONAL_WEIGHT, "winSK": CONDITIONAL_WEIGHT}
        and blend.get("computed_at") == receipt["computed_at"]
        and adjustment.get("quote_lead_minutes") == lead
        and adjustment.get("model_lead_minutes") == max(lead, MIN_LEAD_MINUTES)
        and adjustment.get("correction_weight") == CORRECTION_WEIGHT
        and adjustment.get("log_change_cap") == MARKET_LOG_CHANGE_CAP,
        "SOURCE_SK204_RECEIPT_NOT_QUALIFIED",
    )
    annual = validate_annual_winner(activation) if annual_winner_applies(activation, day) else None
    if annual is not None:
        require(
            blend.get("annual_winner_promotion_sha") == annual[0]["promotion_sha"],
            "SOURCE_SK204_RECEIPT_NOT_QUALIFIED",
        )
    else:
        require("annual_winner_promotion_sha" not in blend, "SOURCE_SK204_RECEIPT_NOT_QUALIFIED")
    for head, items in release["models"].items():
        if annual is not None and head == HEAD:
            items = annual[0]["models"]
        require(
            audit["model_shas"].get(head) == [i["model"]["file_sha"] for i in items],
            "SOURCE_SK204_RECEIPT_NOT_QUALIFIED",
        )
    policy = active_calibration(activation, day)
    calibration = blend.get("win_calibration_by_race")
    if policy is None:
        require(calibration is None, "SOURCE_SK204_RECEIPT_NOT_QUALIFIED")
        return
    require(
        isinstance(calibration, dict) and set(calibration) == {rid},
        "SOURCE_SK204_RECEIPT_NOT_QUALIFIED",
    )
    evidence = calibration[rid]
    original = evidence["pre_calibration_probabilities"]
    predictions = receipt["predictions"]
    require(
        evidence.get("policy_sha") == digest(policy)
        and evidence.get("exponent") == policy["exponent"]
        and isinstance(original, list) and len(original) == len(predictions)
        and all(row.get("race_id") == rid for row in predictions),
        "SOURCE_SK204_RECEIPT_NOT_QUALIFIED",
    )
    adjusted, applied = calibrate_win(original, policy["exponent"])
    require(
        evidence.get("applied") is applied
        and all(math.isclose(row["p_raw"], p, rel_tol=0, abs_tol=1e-12)
                for row, p in zip(predictions, adjusted, strict=True)),
        "SOURCE_SK204_RECEIPT_NOT_QUALIFIED",
    )
