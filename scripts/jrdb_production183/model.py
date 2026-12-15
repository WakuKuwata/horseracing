"""Explicit promotion of the immutable 182 research models; no fit or remapping."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.production import (
    NativeSeed,
    NativeUnavailable,
)
from scripts.jrdb_feature_probe182 import evaluate as E
from scripts.jrdb_feature_probe182 import runner as R

ROOT = Path(R.__file__).resolve().parents[2]
EXPECTED_REGISTRATION_SHA = (
    "02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9"
)
MODEL_VERSION = "mev-ens15-native183-t2m1t1-v1"
AUTHORIZATION = "ADOPT_SMALL_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
SEEDS = 15


def require(value, reason):
    if not value:
        raise NativeUnavailable(reason)


def _read(path, expected=None):
    value = Path(path)
    require(
        value.is_absolute() and ".." not in value.parts, "JRDB112_ABSOLUTE_PIN_REQUIRED"
    )
    R.regular(value)
    require(
        expected is None or R.file_sha(value) == expected, "JRDB112_PINNED_FILE_CHANGED"
    )
    return R.read(value)


def _seal(value, key):
    require(
        value.get(key) == R.identity_sha({k: v for k, v in value.items() if k != key}),
        "JRDB112_SEMANTIC_SEAL_CHANGED",
    )
    return value


def _research_registration(path):
    return R.validate_registration(path)


def _verified_report(reg, stage):
    return E._verify_report(reg, stage)


def _canonical_paths():
    base = ROOT / "artifacts/jrdb-feature-probe182"
    return {
        "registration_path": base / "training/registration.json",
        "terminal_path": base / "reviews/terminal.json",
        "historical_report_path": base / "training/evaluation/historical/report.json",
        "final_report_path": base / "training/evaluation/final/report.json",
    }


def _terminal_replays(reg, terminal):
    audit = terminal.get("model_replay_audit", [])
    require(
        isinstance(audit, list) and len(audit) == 87, "JRDB112_87_REPLAY_AUDIT_REQUIRED"
    )
    reference_reg = _seal(
        _read(
            reg["baseline"]["registration_path"],
            reg["baseline"]["registration_file_sha"],
        ),
        "registration_sha",
    )
    require(
        reference_reg["registration_sha"] == reg["baseline"]["registration_sha"],
        "JRDB112_REFERENCE_REGISTRATION_CHANGED",
    )
    expected = {}
    for job in R.stage_jobs(reg, "historical") + R.stage_jobs(reg, "final"):
        expected[(False, tuple(sorted(job.items())))] = (
            Path(reg["artifact_root"]) / f"completed/{R.job_id(job)}.json"
        )
    for year in range(2019, 2027):
        for seed in range(1, (15 if year == 2026 else 3) + 1):
            job = {"head": "win100", "year": year, "seed": seed}
            key = f"win100/year={year}/seed={seed}"
            expected[(True, tuple(sorted(job.items())))] = (
                Path(reference_reg["artifact_root"]) / f"completed/{key}.json"
            )
    for seed in range(1, 16):
        job = {"head": "win77", "year": 2026, "seed": seed}
        expected[(True, tuple(sorted(job.items())))] = (
            Path(reference_reg["artifact_root"])
            / f"completed/win77/year=2026/seed={seed}.json"
        )
    seen = set()
    for record in audit:
        require(
            isinstance(record, dict)
            and type(record.get("reference")) is bool
            and isinstance(record.get("job"), dict),
            "JRDB112_REPLAY_RECORD_INVALID",
        )
        key = (record["reference"], tuple(sorted(record["job"].items())))
        maximum = record.get("native_max_abs_diff")
        require(
            key in expected
            and key not in seen
            and type(maximum) in (int, float)
            and np.isfinite(maximum)
            and 0 <= maximum <= 1e-12
            and R.file_sha(R.regular(expected[key])) == record.get("receipt_file_sha"),
            "JRDB112_REPLAY_CLOSURE_CHANGED",
        )
        if record["reference"]:
            job = record["job"]
            receipt_key = f"{job['head']}/year={job['year']}/seed={job['seed']}"
            require(
                reg["baseline"]["receipts"].get(receipt_key)
                == record["receipt_file_sha"],
                "JRDB112_REFERENCE_RECEIPT_CHANGED",
            )
        seen.add(key)
    require(seen == set(expected), "JRDB112_REPLAY_POPULATION_INCOMPLETE")


def _validate_documents(descriptor):
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"}
        and R.SHA.fullmatch(str(descriptor["promotion_file_sha"])) is not None,
        "JRDB112_PROMOTION_DESCRIPTOR_REQUIRED",
    )
    promotion_path = Path(descriptor["promotion_path"])
    require(
        promotion_path.is_relative_to(ROOT / "artifacts/source-adoption183"),
        "JRDB112_PROMOTION_LOCATION_INVALID",
    )
    promotion = _seal(
        _read(promotion_path, descriptor["promotion_file_sha"]), "promotion_sha"
    )
    require(
        promotion.get("status") == "PROMOTED"
        and promotion.get("model_version") == MODEL_VERSION
        and promotion.get("user_authorization") == AUTHORIZATION
        and promotion.get("automatic_adoption") is False
        and promotion.get("research_improvement_supported") is False
        and promotion.get("source_contract_sha") == CONTRACT_SHA
        and promotion.get("source_contract_version") == VERSION,
        "JRDB112_EXPLICIT_PROMOTION_REQUIRED",
    )
    effective = dt.date.fromisoformat(promotion["effective_from"])
    require(
        promotion["effective_from"] == effective.isoformat()
        and dt.date(2026, 11, 16) <= effective <= dt.date(2026, 12, 31),
        "JRDB112_PROMOTION_DATE_INVALID",
    )
    documents = {}
    for key, path in _canonical_paths().items():
        require(
            promotion.get(key) == str(path), "JRDB112_CANONICAL_RESEARCH_PATH_REQUIRED"
        )
        digest = promotion.get(key.removesuffix("_path") + "_file_sha")
        require(
            R.SHA.fullmatch(str(digest)) is not None, "JRDB112_EXPLICIT_PIN_REQUIRED"
        )
        documents[key] = _read(path, digest)
    reg = _research_registration(promotion["registration_path"])
    require(
        reg == documents["registration_path"]
        and reg["registration_sha"] == EXPECTED_REGISTRATION_SHA
        and promotion.get("registration_sha") == reg["registration_sha"]
        and len(reg.get("code_hashes", {})) == 31
        and reg.get("runtime") == R.runtime()
        and reg.get("evaluation_gate") == E.GATE
        and reg.get("automatic_adoption") is False,
        "JRDB112_ORIGINAL_REGISTRATION_REQUIRED",
    )
    _seal(reg, "registration_sha")
    for path, digest in reg["code_hashes"].items():
        require(
            R.file_sha(R.regular(path)) == digest, "JRDB112_RESEARCH_SOURCE_CHANGED"
        )
    data, numeric, categorical = R.input_schema(reg, "C112")
    require(
        R.file_sha(R.regular(data["path"])) == data["file_sha"]
        and len(numeric) == 86
        and len(categorical) == 26
        and promotion.get("feature_numeric") == numeric
        and promotion.get("feature_categorical") == categorical,
        "JRDB112_FEATURE_DATA_OR_SCHEMA_CHANGED",
    )
    reports = {stage: _verified_report(reg, stage) for stage in ("historical", "final")}
    historical, final = reports["historical"], reports["final"]
    require(
        historical == documents["historical_report_path"]
        and final == documents["final_report_path"]
        and final.get("historical_report_sha") == historical["report_sha"]
        and final.get("historical_report_file_sha")
        == promotion["historical_report_file_sha"],
        "JRDB112_REPORT_BINDING_CHANGED",
    )
    for result in (
        historical["arms"]["C112"]["pooled_2021_2025"],
        final["arms"]["C112"]["pooled"],
    ):
        require(
            result.get("confidence") == 0.99
            and result.get("bootstrap_replicates") == 20000
            and result.get("bootstrap_seed") == 20261116
            and result.get("bootstrap_unit") == "paired_race_day"
            and result.get("coverage") == 1.0
            and result.get("sufficient_population") is True
            and result.get("raw_quality_pass") is True
            and result.get("noninferiority_pass") is True
            and np.isfinite(result.get("delta_nll"))
            and result["delta_nll"] < -1e-12
            and np.isfinite(result.get("ci_high"))
            and result["ci_high"] < 0.002 - 1e-12,
            "JRDB112_NEGATIVE_POINT_AND_99_NONINFERIORITY_REQUIRED",
        )
    overall = E.overall_conclusion(historical, final)
    require(
        overall == final.get("overall_conclusion")
        and overall.get("noninferiority_pass") is True
        and overall.get("improvement_supported") is False
        and overall.get("all_2021_2026_year_raw_quality_pass") is True,
        "JRDB112_RESEARCH_CONCLUSION_CHANGED",
    )
    terminal = _seal(documents["terminal_path"], "review_sha")
    budget = terminal.get("budget", {})
    require(
        terminal.get("status") == "PASS"
        and terminal.get("registration_sha") == reg["registration_sha"]
        and terminal.get("overall_conclusion") == overall
        and terminal.get("new_model_count") == 36
        and terminal.get("reference_model_count") == 51
        and terminal.get("new_fits") == 0
        and terminal.get("source_edits") == 0
        and R.SHA.fullmatch(str(terminal.get("cycle_complete_file_sha"))) is not None
        and type(terminal.get("maximum_native_abs_diff")) in (int, float)
        and 0 <= terminal["maximum_native_abs_diff"] <= 1e-12
        and budget.get("actual_starts") == 36
        and budget.get("charged_starts") == 42
        and budget.get("failed_starts") == 0
        and 0 <= budget.get("charged_worker_seconds", -1) <= R.LIMITS["worker_seconds"]
        and R.file_sha(
            R.regular(
                ROOT / "artifacts/jrdb-feature-probe182/reviews/independent-oracle.py"
            )
        )
        == terminal.get("oracle_source_sha"),
        "JRDB112_INDEPENDENT_TERMINAL_REQUIRED",
    )
    _terminal_replays(reg, terminal)
    complete_path = Path(reg["artifact_root"]) / "cycle-complete.json"
    complete = _seal(
        _read(complete_path, terminal.get("cycle_complete_file_sha")), "complete_sha"
    )
    require(
        complete.get("registration_sha") == reg["registration_sha"]
        and complete.get("status") == "RESEARCH_CYCLE_COMPLETE"
        and complete.get("overall_conclusion") == overall
        and complete.get("budget") == budget
        and all(
            complete.get("phases", {}).get(stage, {}).get("report_sha")
            == report["report_sha"]
            for stage, report in reports.items()
        ),
        "JRDB112_CYCLE_TERMINAL_BINDING_CHANGED",
    )
    return promotion, reg


def _model_documents(promotion, reg):
    require(
        set(promotion.get("receipt_file_shas", {}))
        == {str(s) for s in range(1, SEEDS + 1)}
        and len(promotion.get("model_manifest_shas", [])) == SEEDS
        and len(promotion.get("model_shas", [])) == SEEDS,
        "JRDB112_PROMOTED_SEED_SET_INCOMPLETE",
    )
    _data, numeric, categorical = R.input_schema(reg, "C112")
    result = []
    root = Path(reg["artifact_root"])
    for seed in range(1, SEEDS + 1):
        job = {"arm": "C112", "year": 2026, "seed": seed}
        done = R.completed_job(reg, job, replay=False)
        require(done is not None, "JRDB112_COMPLETED_MODEL_REQUIRED")
        receipt_path = root / f"completed/{R.job_id(job)}.json"
        require(
            R.file_sha(R.regular(receipt_path))
            == promotion["receipt_file_shas"][str(seed)],
            "JRDB112_PROMOTED_RECEIPT_CHANGED",
        )
        directory = root / done["output"]
        manifest = _read(directory / "manifest.json")
        _seal(manifest, "manifest_sha")
        require(
            manifest.get("schema_version") == "jrdb-feature-probe182-model-v1"
            and manifest.get("production_activation_allowed") is False
            and manifest.get("legacy_mapping_dependency") is False
            and manifest.get("source_contract_sha") == CONTRACT_SHA
            and manifest.get("source_contract_version") == VERSION
            and manifest.get("arm") == "C112"
            and manifest.get("year") == 2026
            and manifest.get("seed") == seed
            and manifest.get("features") == numeric + categorical
            and manifest.get("training_cutoff") == "2025-12-31"
            and manifest.get("train_from") == "2007-01-01"
            and manifest.get("rounds") == 300
            and manifest.get("params") == {**R.FIXED_PARAMS, "seed": seed}
            and manifest.get("runtime") == R.runtime()
            and type(manifest.get("training_rows")) is int
            and manifest["training_rows"] >= 50000
            and type(manifest.get("target_rows")) is int
            and manifest["target_rows"] > 0
            and type(manifest.get("native_roundtrip_max_abs_diff")) in (int, float)
            and 0 <= manifest["native_roundtrip_max_abs_diff"] <= 1e-12
            and manifest.get("manifest_sha")
            == promotion["model_manifest_shas"][seed - 1]
            and manifest.get("model_sha") == promotion["model_shas"][seed - 1],
            "JRDB112_NATIVE_MODEL_PROFILE_CHANGED",
        )
        maps, observed = (
            manifest.get("cat_maps", {}),
            manifest.get("observed_categories", {}),
        )
        require(
            set(maps) == set(observed) == set(categorical),
            "JRDB112_TRAIN_ONLY_MAPS_REQUIRED",
        )
        for column in categorical:
            mapping, values = maps[column], observed[column]
            require(
                isinstance(mapping, dict)
                and isinstance(values, dict)
                and set(values.values()) <= set(mapping)
                and all(type(code) is int for code in mapping.values())
                and sorted(mapping.values()) == list(range(len(mapping))),
                "JRDB112_CATEGORY_MAP_INVALID",
            )
        raw = (directory / "model.txt").read_bytes()
        result.append((manifest, raw, done["receipt_sha"]))
    return tuple(result)


def validate_promotion(descriptor):
    """Verify the promotion, original evidence and model files without constructing boosters."""
    try:
        promotion, reg = _validate_documents(descriptor)
        _model_documents(promotion, reg)
        return promotion
    except NativeUnavailable:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        raise NativeUnavailable("JRDB112_PROMOTION_INVALID") from None


def load_head(adoption, booster_factory=None):
    """Load the promoted 15 seeds while preserving each immutable research manifest."""
    try:
        promotion, reg = _validate_documents(adoption)
        documents = _model_documents(promotion, reg)
        factory = booster_factory or (
            lambda raw: lgb.Booster(model_str=raw.decode("utf-8"))
        )
        seeds = []
        for manifest, raw, receipt_sha in documents:
            booster = factory(raw)
            require(
                booster.feature_name() == manifest["features"]
                and booster.num_feature() == 112
                and booster.current_iteration() == manifest.get("actual_iterations")
                and 1 <= booster.current_iteration() <= 300,
                "JRDB112_NATIVE_BOOSTER_PROFILE_CHANGED",
            )
            seeds.append(NativeSeed(manifest, booster, receipt_sha))
        return tuple(seeds)
    except NativeUnavailable:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        raise NativeUnavailable("JRDB112_PROMOTION_INVALID") from None
