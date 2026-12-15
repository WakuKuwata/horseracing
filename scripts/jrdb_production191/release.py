"""Prepare reviewable191 CLR adoption artifacts, without installation or new learning."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

AUTHORIZATION = "ADOPT_CLR_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
MODEL_VERSION = "mev-ens15-native191-clr-v1"
ROOT = Path(__file__).resolve().parents[2]


class ReleaseRefused(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise ReleaseRefused(code)


def regular(path):
    p = Path(path).absolute()
    require(
        p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)),
        "CLR_REGULAR_INPUT_REQUIRED",
    )
    return p


def sha(path):
    with regular(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "CLR_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    result = json.loads(
        regular(path).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "CLR_NONFINITE_JSON"),
    )
    require(isinstance(result, dict), "CLR_OBJECT_REQUIRED")
    return result


def sealed(value, key):
    require(
        value.get(key) == digest({k: v for k, v in value.items() if k != key}),
        "CLR_EVIDENCE_SEAL_CHANGED",
    )
    return value


def seal(value, key):
    return {**value, key: digest(value)}


def write(path, value):
    path = Path(path)
    require(
        not any(p.is_symlink() for p in (path, *path.parents)), "CLR_OUTPUT_SYMLINK"
    )
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw = (
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return path


def next_effective_meeting(base_activation, now):
    require(
        isinstance(now, dt.datetime)
        and now.tzinfo is not None
        and now.utcoffset() is not None,
        "CLR_AWARE_RELEASE_CLOCK_REQUIRED",
    )
    path = regular(base_activation["official_calendar_path"])
    require(
        sha(path) == base_activation["official_calendar_file_sha"],
        "CLR_OFFICIAL_CALENDAR_CHANGED",
    )
    calendar = sealed(read(path), "receipt_sha")
    require(
        calendar["status"] == "OFFICIAL_CALENDAR_VERIFIED"
        and calendar["source"] == "jra_official"
        and calendar["source_contract_sha"] == base_activation["source_contract_sha"]
        and calendar["policy_dates_used_as_calendar"] is False
        and calendar["inferred_from_weekday"] is False,
        "CLR_VERIFIED_OFFICIAL_CALENDAR_REQUIRED",
    )
    today = now.astimezone(dt.timezone(dt.timedelta(hours=9))).date()
    future = sorted(
        day
        for day in calendar["venues_by_day"]
        if today < dt.date.fromisoformat(day) <= dt.date(2026, 12, 31)
    )
    require(bool(future), "CLR_NO_FUTURE_OFFICIAL_MEETING")
    day = dt.date.fromisoformat(future[0])
    return day, today, path, calendar["venues_by_day"][future[0]]


def promotion_document(
    root,
    *,
    effective_from,
    base_activation,
    authorized_jst_date,
    next_meeting_date,
    effective_venues,
):
    from . import model

    require(Path(root).absolute() == model.ROOT, "CLR_ROOT_DIFFERS")
    require(
        type(effective_from) is dt.date
        and type(authorized_jst_date) is dt.date
        and dt.date(2026, 11, 17)
        <= authorized_jst_date
        == effective_from
        <= dt.date(2026, 12, 31)
        and type(next_meeting_date) is dt.date
        and authorized_jst_date < next_meeting_date <= dt.date(2026, 12, 31),
        "CLR_EFFECTIVE_DATE_INVALID",
    )
    reg, paths, reports = model.research_documents(root)
    old112 = model.P183.validate_promotion(base_activation["jrdb112_adoption"])
    oldb50 = model.P187.validate_promotion(base_activation["jrdb_b50_adoption"])
    require(
        old112["registration_sha"] == reg["baseline"]["registration_sha"]
        and oldb50["parent112_adoption"] == base_activation["jrdb112_adoption"],
        "CLR_FALLBACK_PARENT_BASELINE_CHANGED",
    )
    documents = model.model_documents(reg)
    _, numeric, categorical = model.R190.input_schema(reg, "CLR")
    value = {
        "schema_version": "jrdb-clr-promotion191-v1",
        "status": "PROMOTED",
        "model_version": MODEL_VERSION,
        "user_authorization": AUTHORIZATION,
        "authorization_basis": "EXPLICIT_USER_ADOPTION_AFTER_RETROSPECTIVE_99PCT_NONINFERIORITY",
        "weights": model.WEIGHTS,
        "source_contract_version": reg["source_contract_version"],
        "source_contract_sha": reg["source_contract_sha"],
        "registration_sha": reg["registration_sha"],
        "baseline_registration_sha": base_activation["registration_sha"],
        "previous_quality_path": base_activation["quality_path"],
        "previous_quality_file_sha": base_activation["quality_file_sha"],
        "base_activation_sha": base_activation["activation_sha"],
        "parent112_adoption": copy.deepcopy(base_activation["jrdb112_adoption"]),
        "parent112_model_shas": old112["model_shas"],
        "fallback_b50_adoption": copy.deepcopy(base_activation["jrdb_b50_adoption"]),
        "fallback_b50_promotion_sha": oldb50["promotion_sha"],
        **{
            key: value
            for name, path in paths.items()
            for key, value in (
                (name + "_path", str(path)),
                (name + "_file_sha", sha(path)),
            )
        },
        "receipt_file_shas": {
            str(seed): item[3] for seed, item in enumerate(documents, 1)
        },
        "completed_receipt_shas": [item[2] for item in documents],
        "model_manifest_shas": [item[0]["manifest_sha"] for item in documents],
        "model_shas": [item[0]["model_sha"] for item in documents],
        "feature_numeric": numeric,
        "feature_categorical": categorical,
        "feature_schema_sha": reg["feature_schema_sha"],
        "feature_definition": reg["feature_definition"],
        "objective_profile": reg["conditional_objective_profile"],
        "core_research_code_hashes": copy.deepcopy(reg["code_hashes"]),
        "overall_conclusion": reports["overall"],
        "noninferiority_pass": True,
        "research_improvement_supported": False,
        "statistical_superiority_claimed": False,
        "historical_point_in_time_proven": False,
        "prospective_improvement_proven": False,
        "automatic_adoption": False,
        "authorized_jst_date": authorized_jst_date.isoformat(),
        "effective_from": effective_from.isoformat(),
        "effective_through": "2026-12-31",
        "official_calendar_path": base_activation["official_calendar_path"],
        "official_calendar_file_sha": base_activation["official_calendar_file_sha"],
        "next_official_meeting_date": next_meeting_date.isoformat(),
        "next_official_meeting_venues": list(effective_venues),
        "research_artifacts_modified": False,
        "new_fits": 0,
        "probability_renormalization": False,
        "probability_renormalization_scope": "no post-blend/seed-ensemble normalization; each conditional parent uses one declared within-race softmax",
        "calibration_fit": False,
        "relative_input_unavailable_fallback": "winB50",
        "relative_input_policy": "VERIFIED_FULL_CURRENT_KYI_ROSTER_WITH_DIRECT_CYB_AND_LAG7_FORMAL_P16_FOR_ALL_DECLARED_PEERS",
        "loaded_model_objects": 81,
    }
    return seal(value, "promotion_sha")


def quality_document(base, descriptor, *, promotion, previous_quality_path=None):
    require(
        base.get("status") == "PASS"
        and set(base.get("heads", {})) == {"win77", "win100", "top2", "top3"}
        and base.get("adopted_heads") == {"win112": "PASS"}
        and base.get("blended_heads") == {"winB50": "PASS"},
        "CLR_B50_FALLBACK_QUALITY_REQUIRED",
    )
    value = copy.deepcopy(base)
    value.update(
        blended_heads={"winB50": "PASS", "winCLR": "PASS"},
        jrdb_clr_adoption=copy.deepcopy(descriptor),
        jrdb_clr_promotion_sha=promotion["promotion_sha"],
        clr_adoption_decision={
            "authorization": AUTHORIZATION,
            "basis": "EXPLICIT_USER_ADOPTION_WITH_99PCT_NONINFERIORITY",
            "research_improvement_supported": False,
            "noninferiority_pass": True,
            "statistical_superiority_claimed": False,
            "automatic_adoption": False,
            "historical_point_in_time_proven": False,
            "prospective_roi_proven": False,
            "promotion_sha": promotion["promotion_sha"],
        },
    )
    if previous_quality_path is not None:
        path = regular(previous_quality_path)
        require(read(path) == base, "CLR_PREVIOUS_QUALITY_DIFFERS")
        value.update(
            previous_quality_path=str(path), previous_quality_file_sha=sha(path)
        )
    return value


def prepare(base_config, output_root, *, clock=lambda: dt.datetime.now(dt.UTC)):
    from . import model

    config_path = regular(base_config)
    config = sealed(read(config_path), "activation_sha")
    require(
        config.get("status") == "ACTIVE"
        and config.get("jrdb112_adoption") is not None
        and config.get("jrdb_b50_adoption") is not None
        and config.get("jrdb_clr_adoption") is None
        and config.get("legacy_model_fallback_allowed") is False,
        "CLR_CURRENT_B50_RELEASE_REQUIRED",
    )
    require(
        all(sha(p) == h for p, h in config["code_hashes"].items()),
        "CLR_OLD_RUNTIME_CHANGED",
    )
    original_config_sha = sha(config_path)
    previous_quality = regular(config["quality_path"])
    require(
        sha(previous_quality) == config["quality_file_sha"], "CLR_OLD_QUALITY_CHANGED"
    )
    out = Path(output_root).absolute()
    require(
        out.is_relative_to(ROOT / "artifacts/source-adoption191")
        and ".." not in out.parts
        and not out.exists(),
        "CLR_NEW_RELEASE_DIRECTORY_REQUIRED",
    )
    now = clock()
    require(
        isinstance(now, dt.datetime) and now.tzinfo is not None,
        "CLR_AWARE_RELEASE_CLOCK_REQUIRED",
    )
    day, authorized_day, calendar_path, venues = next_effective_meeting(config, now)
    promotion = promotion_document(
        ROOT,
        effective_from=authorized_day,
        base_activation=config,
        authorized_jst_date=authorized_day,
        next_meeting_date=day,
        effective_venues=venues,
    )
    p = write(out / "promotion.json", promotion)
    descriptor = {"promotion_path": str(p), "promotion_file_sha": sha(p)}
    model.validate_promotion(descriptor)
    quality = quality_document(
        read(previous_quality),
        descriptor,
        promotion=promotion,
        previous_quality_path=previous_quality,
    )
    q = write(out / "quality.json", quality)
    review = write(
        out / "composed-evidence.json",
        seal(
            {
                "kind": "COMPOSED_ADOPTION_EVIDENCE191",
                "status": "COMPOSED_EVIDENCE_REQUIRES_RELEASE_REVIEW",
                "independent_release_review_performed": False,
                "quality_file_sha": sha(q),
                "research_scientific_terminal_file_sha": promotion[
                    "scientific_terminal_file_sha"
                ],
                "research_operational_terminal_file_sha": promotion[
                    "operational_terminal_file_sha"
                ],
                "research_acceptance_file_sha": promotion["acceptance_file_sha"],
                "promotion_file_sha": descriptor["promotion_file_sha"],
                "research_improvement_supported": False,
                "previous_quality_path": str(previous_quality),
                "previous_quality_file_sha": sha(previous_quality),
            },
            "evidence_sha",
        ),
    )
    pins = dict(config["code_hashes"])
    for module in (model,):
        path = str(Path(module.__file__).resolve())
        pins[path] = sha(path)
    pins[str(Path(__file__).resolve())] = sha(__file__)
    value = copy.deepcopy(config)
    value.pop("activation_sha")
    value.update(
        jrdb_clr_adoption=descriptor,
        relative_schema_sha=promotion["feature_schema_sha"],
        relative_inputs={},
        quality_path=str(q),
        quality_file_sha=sha(q),
        quality_review_path=str(review),
        quality_review_file_sha=sha(review),
        code_hashes=pins,
        deployment_release="source-adoption191",
        authorization_basis=AUTHORIZATION,
        adopted_at=now.isoformat(),
    )
    value = seal(value, "activation_sha")
    staged = write(out / "staged-config.json", value)
    require(
        sha(config_path) == original_config_sha
        and all(sha(p) == h for p, h in config["code_hashes"].items()),
        "CLR_OLD_RELEASE_CHANGED_DURING_PREPARE",
    )
    result = seal(
        {
            "status": "STAGED_REQUIRES_INSTALL_AND_INDEPENDENT_REVIEW",
            "config_path": str(staged),
            "config_file_sha": sha(staged),
            "promotion": descriptor,
            "quality_path": str(q),
            "composed_evidence_path": str(review),
            "base_config_path": str(config_path),
            "base_config_file_sha": original_config_sha,
            "code_pins_require_install_reissue": True,
            "runtime_activated": False,
            "effective_from": authorized_day.isoformat(),
            "next_official_meeting_date": day.isoformat(),
            "effective_venues": venues,
            "calendar_path": str(calendar_path),
            "calendar_file_sha": sha(calendar_path),
            "services_changed": False,
            "new_fits": 0,
            "HTTP": 0,
            "database_connections": 0,
            "business_rows_written": 0,
        },
        "release_sha",
    )
    write(out / "release.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.base_config, args.output_root)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "config_path",
                    "config_file_sha",
                    "runtime_activated",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
