"""Stdlib-only authorization for the explicitly adopted retrospective S+K head."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

from .source_exclusive180 import CONTRACT_SHA, VERSION, digest, require

ROOT = Path(__file__).resolve().parents[3]
MODEL_VERSION = "mev-ens15-native201-sk-v1"
AUTHORIZATION = "ADOPT_SK_RETROSPECTIVE_WITH_UNPROVEN_PIT"
WEIGHTS = {"win112": 0.5, "winSK": 0.5}
SOURCE_INDEX_PATH = ROOT / "artifacts/source-adoption201/source-index.json"
SOURCE_INDEX_SHA = "609365e9e335ed946d92ebee1dc10880dacb106d93a87704bd976d8db64786d5"
SHA = re.compile(r"[a-f0-9]{64}")


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path):
    path = Path(path)
    require(
        path.is_absolute()
        and ".." not in path.parts
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "SK_PINNED_REGULAR_FILE_REQUIRED",
    )
    return path


def read_ref(ref, seal_key=None):
    require(
        isinstance(ref, dict)
        and set(ref) == {"path", "file_sha"}
        and SHA.fullmatch(str(ref["file_sha"])),
        "SK_EXPLICIT_FILE_PIN_REQUIRED",
    )
    path = regular(ref["path"])
    require(
        path.stat().st_size < 2_000_000 and file_sha(path) == ref["file_sha"],
        "SK_PINNED_DOCUMENT_CHANGED",
    )

    def unique(pairs):
        value = dict(pairs)
        require(len(value) == len(pairs), "SK_DUPLICATE_JSON_KEY")
        return value

    try:
        value = json.loads(
            path.read_bytes(),
            object_pairs_hook=unique,
            parse_constant=lambda _: require(False, "SK_NONFINITE_JSON"),
        )
    except (UnicodeError, json.JSONDecodeError):
        require(False, "SK_JSON_DOCUMENT_INVALID")
    require(isinstance(value, dict), "SK_JSON_OBJECT_REQUIRED")
    if seal_key:
        require(
            value.get(seal_key) == digest({k: v for k, v in value.items() if k != seal_key}),
            "SK_DOCUMENT_SEAL_CHANGED",
        )
    return value


def source_index():
    return read_ref({"path": str(SOURCE_INDEX_PATH), "file_sha": SOURCE_INDEX_SHA}, "index_sha")


def validate_promotion(descriptor):
    """Small document/pin checks; native model-byte checks belong to the ML loader."""
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "SK_PROMOTION_DESCRIPTOR_INVALID",
    )
    p = read_ref(
        {"path": descriptor["promotion_path"], "file_sha": descriptor["promotion_file_sha"]},
        "promotion_sha",
    )
    index = source_index()
    require(
        p.get("schema_version") == "jrdb-sk-promotion201-v1"
        and p.get("status") == "PROMOTED"
        and p.get("head") == "winSK"
        and p.get("model_version") == MODEL_VERSION
        and p.get("user_authorization") == AUTHORIZATION
        and p.get("weights") == WEIGHTS
        and p.get("source_contract_sha") == CONTRACT_SHA
        and p.get("source_contract_version") == VERSION
        and p.get("baseline_registration_sha") == index["baseline_registration_sha"]
        and p.get("parent112_adoption") == index["parent112_adoption"]
        and p.get("parent112_model_shas") == index["parent112_model_shas"],
        "SK_ADOPTION_NOT_AUTHORIZED",
    )
    require(
        p.get("feature_numeric") == index["numeric"]
        and p.get("feature_categorical") == index["categorical"]
        and len(p["feature_numeric"]) == 208
        and len(p["feature_categorical"]) == 26
        and p.get("features") == index["numeric"] + index["categorical"]
        and len(set(p["features"])) == 234
        and p.get("model_schema_sha")
        == digest({"numeric": index["numeric"], "categorical": index["categorical"]}),
        "SK234_FEATURE_SCHEMA_CHANGED",
    )
    require(
        p.get("source_index") == {"path": str(SOURCE_INDEX_PATH), "file_sha": SOURCE_INDEX_SHA}
        and p.get("research_manifest_sha") == index["research_manifest_sha"]
        and p.get("automatic_adoption") is False
        and p.get("new_fits") == 0
        and p.get("historical_point_in_time_proven") is False
        and p.get("prospective_improvement_proven") is False
        and p.get("statistical_superiority_claimed") is False
        and p.get("probability_renormalization") is False,
        "SK_RETROSPECTIVE_SCOPE_CHANGED",
    )
    maps = read_ref(p["category_maps"], "maps_sha")
    require(
        maps.get("training_cutoff") == "2025-12-31"
        and maps.get("train_from") == "2007-01-01"
        and maps.get("training_rows") == 857267
        and maps.get("source_index_sha") == SOURCE_INDEX_SHA
        and maps.get("reconstructed_from_training_only") is True
        and maps.get("numeric") == index["numeric"]
        and maps.get("categorical") == index["categorical"]
        and maps.get("maps_sha") == p.get("maps_sha"),
        "SK_TRAIN_ONLY_MAPS_CHANGED",
    )
    for col in index["categorical"]:
        vocabulary, observed = maps["cat_maps"][col], maps["observed_categories"][col]
        require(
            isinstance(vocabulary, dict)
            and isinstance(observed, dict)
            and all(type(x) is int for x in vocabulary.values())
            and sorted(vocabulary.values()) == list(range(len(vocabulary)))
            and set(observed.values()) <= set(vocabulary),
            "SK_CATEGORY_MAP_INVALID",
        )
    require(
        [m.get("seed") for m in p.get("models", [])] == list(range(1, 16)),
        "SK_COMPLETE_SEED_SET_REQUIRED",
    )
    manifests = []
    for item, original in zip(p["models"], index["models"], strict=True):
        require(
            item["model"] == original["model"]
            and item["source_manifest"] == original["source_manifest"]
            and item["source_predictions"] == original["source_predictions"],
            "SK_SOURCE_MODEL_BINDING_CHANGED",
        )
        m = read_ref(item["manifest"], "manifest_sha")
        require(
            m.get("seed") == item["seed"]
            and m.get("head") == "winSK"
            and m.get("arm") == "S+K"
            and m.get("year") == 2026
            and m.get("rounds") == m.get("actual_iterations") == 300
            and m.get("model_sha") == item["model"]["file_sha"]
            and m.get("features") == p["features"]
            and m.get("maps_sha") == p["maps_sha"]
            and m.get("cat_maps") == maps["cat_maps"]
            and m.get("observed_categories") == maps["observed_categories"]
            and m.get("completion_evidence_sha") == item["completion_evidence_sha"],
            "SK_MODEL_REGISTRATION_CHANGED",
        )
        manifests.append(m["manifest_sha"])
    require(
        p.get("model_manifest_shas") == manifests
        and p.get("model_shas") == [r["model"]["file_sha"] for r in index["models"]],
        "SK_MODEL_SEED_BINDING_CHANGED",
    )
    require(p.get("evidence") == index["evidence"], "SK_HISTORICAL_EVIDENCE_BINDING_CHANGED")
    evidence = {key: read_ref(value) for key, value in p["evidence"].items()}
    for stage in ("confirm", "final"):
        report = evidence[f"{stage}-S+K.json"]
        pooled = report["arms"]["S+K"]["pooled"]
        require(
            report.get("manifest_sha") == index["research_manifest_sha"]
            and pooled["raw_pass_vs_clr"] is True
            and pooled["raw_pass_vs_112"] is True
            and pooled["ci99"][1] < 0
            and pooled["noninferior"] is True,
            "SK_HISTORICAL_QUALITY_NOT_PASS",
        )
    quality = p.get("historical_quality", {})
    require(
        quality.get("status") == "PASS_RETROSPECTIVE"
        and quality.get("all_periods_previously_read") is True
        and quality.get("multiplicity_adjusted") is False
        and quality.get("archived_input_odds") == "FINAL_MARKET_ODDS"
        and quality.get("confirm") == evidence["confirm-S+K.json"]["arms"]["S+K"]["pooled"]
        and quality.get("final") == evidence["final-S+K.json"]["arms"]["S+K"]["pooled"],
        "SK_HISTORICAL_QUALITY_SCOPE_CHANGED",
    )
    parent = read_ref(
        p["parent112_adoption"]
        if "path" in p["parent112_adoption"]
        else {
            "path": p["parent112_adoption"]["promotion_path"],
            "file_sha": p["parent112_adoption"]["promotion_file_sha"],
        },
        "promotion_sha",
    )
    require(parent.get("model_shas") == p["parent112_model_shas"], "SK_FIXED112_PARENT_CHANGED")
    return p


def validate_adoption(activation, *, day):
    """Return None outside effective dates so old CLR receipts remain resolvable."""
    descriptor = activation.get("jrdb_sk_adoption")
    if descriptor is None:
        return None
    p = validate_promotion(descriptor)
    require(
        activation.get("registration_sha") == p["baseline_registration_sha"]
        and activation.get("jrdb112_adoption") == p["parent112_adoption"],
        "SK_ACTIVATION_PARENT_CHANGED",
    )
    require(type(day) is dt.date, "SK_SERVING_DAY_INVALID")
    try:
        first = dt.date.fromisoformat(p["effective_from"])
        authorized = dt.date.fromisoformat(p["authorized_jst_date"])
        last = dt.date.fromisoformat(p["effective_through"])
    except (KeyError, TypeError, ValueError):
        require(False, "SK_EFFECTIVE_DATE_INVALID")
    require(
        dt.date(2026, 11, 19) <= authorized <= first <= last == dt.date(2026, 12, 31),
        "SK_EFFECTIVE_DATE_INVALID",
    )
    return p if first <= day <= last else None
