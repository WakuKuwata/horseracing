"""Prepare reviewable187 B50 adoption artifacts, without installation or new learning."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

AUTHORIZATION = "ADOPT_B50_SMALL_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
MODEL_VERSION = "mev-ens15-native187-b50-v1"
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
        "B50_REGULAR_INPUT_REQUIRED",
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
            require(key not in result, "B50_DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    result = json.loads(
        regular(path).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "B50_NONFINITE_JSON"),
    )
    require(isinstance(result, dict), "B50_OBJECT_REQUIRED")
    return result


def sealed(value, key):
    require(
        value.get(key) == digest({k: v for k, v in value.items() if k != key}),
        "B50_EVIDENCE_SEAL_CHANGED",
    )
    return value


def seal(value, key):
    return {**value, key: digest(value)}


def write(path, value):
    path = Path(path)
    require(
        not any(p.is_symlink() for p in (path, *path.parents)), "B50_OUTPUT_SYMLINK"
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


def promotion_document(root, *, effective_from, base_activation):
    from . import model

    root = Path(root).absolute()
    require(root == model.ROOT, "B50_ROOT_DIFFERS")
    require(
        type(effective_from) is dt.date
        and dt.date(2026, 11, 17) <= effective_from <= dt.date(2026, 12, 31),
        "B50_EFFECTIVE_DATE_INVALID",
    )
    reg, parent, paths, reports = model.research_documents(root)
    old = model.P183.validate_promotion(base_activation["jrdb112_adoption"])
    require(
        old["registration_sha"] == reg["baseline"]["registration_sha"]
        and old["baseline_registration_sha"] == base_activation["registration_sha"],
        "B50_PARENT112_BASELINE_CHANGED",
    )
    documents = model.model_documents(parent)
    _, numeric, categorical = model.R185.input_schema(parent, "P128")
    value = {
        "schema_version": "jrdb-b50-promotion187-v1",
        "status": "PROMOTED",
        "model_version": MODEL_VERSION,
        "user_authorization": AUTHORIZATION,
        "weights": model.WEIGHTS,
        "source_contract_version": reg["source_contract_version"],
        "source_contract_sha": reg["source_contract_sha"],
        "registration_sha": reg["registration_sha"],
        "parent128_registration_sha": parent["registration_sha"],
        "baseline_registration_sha": base_activation["registration_sha"],
        "parent112_adoption": copy.deepcopy(base_activation["jrdb112_adoption"]),
        "parent112_model_shas": old["model_shas"],
        **{
            key: value
            for name, path in paths.items()
            for key, value in (
                (name + "_path", str(path)),
                (name + "_file_sha", sha(path)),
            )
        },
        "receipt_file_shas": {
            str(seed): item[3] for seed, item in enumerate(documents, start=1)
        },
        "model_manifest_shas": [item[0]["manifest_sha"] for item in documents],
        "model_shas": [item[0]["model_sha"] for item in documents],
        "feature_numeric": numeric,
        "feature_categorical": categorical,
        "overall_conclusion": reports["overall"],
        "noninferiority_pass": True,
        "effective_from": effective_from.isoformat(),
        "effective_through": "2026-12-31",
        "automatic_adoption": False,
        "research_improvement_supported": False,
        "historical_point_in_time_proven": False,
        "prospective_improvement_proven": False,
        "research_artifacts_modified": False,
        "probability_renormalization": False,
        "calibration_fit": False,
        "new_fits": 0,
        "p16_input_policy": "VERIFIED_FORMAL_SED_AVAILABLE_BEFORE_CURRENT_MORNING_AND_AT_LEAST_7_CALENDAR_DAYS_LAG",
        "p16_unavailable_fallback": "win112",
    }
    return seal(value, "promotion_sha")


def quality_document(base, descriptor, *, promotion, previous_quality_path=None):
    require(
        base.get("status") == "PASS"
        and set(base.get("heads", {})) == {"win77", "win100", "top2", "top3"}
        and base.get("adopted_heads") == {"win112": "PASS"},
        "B50_183_FALLBACK_QUALITY_REQUIRED",
    )
    value = copy.deepcopy(base)
    value.update(
        blended_heads={"winB50": "PASS"},
        jrdb_b50_adoption=copy.deepcopy(descriptor),
        jrdb_b50_promotion_sha=promotion["promotion_sha"],
        blend_adoption_decision={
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
        require(read(path) == base, "B50_PREVIOUS_QUALITY_DIFFERS")
        value.update(
            previous_quality_path=str(path), previous_quality_file_sha=sha(path)
        )
    # base_quality_path/file_sha remains180; the separate previous pointer is183.
    return value


def prepare(base_config, output_root, *, clock=lambda: dt.datetime.now(dt.UTC)):
    from . import model
    from horseracing_eval import jrdb_production187 as stdlib

    config_path = regular(base_config)
    config = sealed(read(config_path), "activation_sha")
    require(
        config.get("status") == "ACTIVE"
        and config.get("jrdb112_adoption") is not None
        and config.get("jrdb_b50_adoption") is None
        and config.get("legacy_model_fallback_allowed") is False,
        "B50_CURRENT_183_RELEASE_REQUIRED",
    )
    require(
        all(sha(p) == h for p, h in config["code_hashes"].items()),
        "B50_OLD_RUNTIME_CHANGED",
    )
    original_config_sha = sha(config_path)
    previous_quality = regular(config["quality_path"])
    require(
        sha(previous_quality) == config["quality_file_sha"], "B50_OLD_QUALITY_CHANGED"
    )
    out = Path(output_root).absolute()
    require(
        out.is_relative_to(ROOT / "artifacts/source-adoption187")
        and ".." not in out.parts
        and not out.exists(),
        "B50_NEW_RELEASE_DIRECTORY_REQUIRED",
    )
    now = clock()
    require(
        isinstance(now, dt.datetime) and now.tzinfo is not None,
        "B50_AWARE_RELEASE_CLOCK_REQUIRED",
    )
    day = now.astimezone(dt.timezone(dt.timedelta(hours=9))).date()
    promotion = promotion_document(ROOT, effective_from=day, base_activation=config)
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
                "kind": "COMPOSED_ADOPTION_EVIDENCE187",
                "status": "COMPOSED_EVIDENCE_REQUIRES_RELEASE_REVIEW",
                "independent_release_review_performed": False,
                "quality_file_sha": sha(q),
                "research_terminal_file_sha": promotion["terminal_file_sha"],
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
    for module in (model, stdlib):
        path = str(Path(module.__file__).resolve())
        pins[path] = sha(path)
    pins[str(Path(__file__).resolve())] = sha(__file__)
    value = copy.deepcopy(config)
    value.pop("activation_sha")
    value.update(
        jrdb_b50_adoption=descriptor,
        quality_path=str(q),
        quality_file_sha=sha(q),
        quality_review_path=str(review),
        quality_review_file_sha=sha(review),
        code_hashes=pins,
        deployment_release="source-adoption187",
        authorization_basis=AUTHORIZATION,
        adopted_at=now.isoformat(),
    )
    value = seal(value, "activation_sha")
    staged = write(out / "staged-config.json", value)
    require(
        sha(config_path) == original_config_sha
        and all(sha(p) == h for p, h in config["code_hashes"].items()),
        "B50_OLD_RELEASE_CHANGED_DURING_PREPARE",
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
