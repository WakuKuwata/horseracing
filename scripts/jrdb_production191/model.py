"""Read-only191 promotion of frozen CLR146; explicit user adoption of noninferiority."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.production import (
    NativeSeed,
    NativeUnavailable,
)
from scripts.jrdb_feature_probe185 import evaluate as E185
from scripts.jrdb_race_probe190 import (
    evaluate as E190,
    objective as O190,
    runner as R190,
)
from scripts.jrdb_production183 import model as P183
from scripts.jrdb_production187 import model as P187

ROOT = Path(__file__).resolve().parents[2]
REGISTRATION_SHA = "b9bb520ac8d0ae906e5843c3451fa68f83504cb87a83ac7a25ab6e2f3298fa1d"
MODEL_VERSION = "mev-ens15-native191-clr-v1"
AUTHORIZATION = "ADOPT_CLR_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
WEIGHTS = {"win112": 0.5, "winCLR": 0.5}
SEEDS = 15
EXPECTED_EVIDENCE_SHAS = {
    "registration": "764567776649befe075866646f7b66d7da43eb370f027d166097c0d908f4e4ce",
    "acceptance": "2342030e0bdb1b85025fd2a7bf91aac94c8e1492b815d6479844f6bc24319600",
    "scientific_terminal": "2d9965a234b669b0af615e872ed9ecdfd478e5adea3135858a52324f726c0d02",
    "operational_terminal": "a542465ff38e1e37ee92d4ef470df4700959cc5a425deb486efce76c14051a50",
}


def require(value, code):
    if not value:
        raise NativeUnavailable(code)


def read(path, expected=None):
    path = Path(path)
    require(path.is_absolute() and ".." not in path.parts, "CLR_ABSOLUTE_PIN_REQUIRED")
    R190.regular(path)
    require(
        expected is None or R190.file_sha(path) == expected, "CLR_PINNED_FILE_CHANGED"
    )
    return R190.read(path)


def sealed(value, key):
    require(
        value.get(key)
        == R190.identity_sha({k: v for k, v in value.items() if k != key}),
        "CLR_SEMANTIC_SEAL_CHANGED",
    )
    return value


def canonical_paths(root=None):
    base = Path(ROOT if root is None else root) / "artifacts/jrdb-race-probe190"
    return {
        "registration": base / "training/registration.json",
        **{
            s + "_report": base / f"training/evaluation/{s}/report.json"
            for s in ("screen", "confirm", "final")
        },
        "selection": base / "training/selection.json",
        "cycle_complete": base / "training/cycle-complete.json",
        "scientific_terminal": base / "reviews/scientific-terminal.json",
        "operational_terminal": base / "reviews/operational-terminal.json",
        "acceptance": base / "acceptance.json",
    }


def _report(reg, stage, path):
    report = sealed(read(path), "report_sha")
    root = Path(reg["artifact_root"])
    closure_path = root / f"stages/{stage}.json"
    closure = sealed(read(closure_path), "stage_sha")
    arms = list(R190.ARMS) if stage == "screen" else ["CLR"]
    jobs = R190.stage_jobs(reg, stage, arms)
    require(
        report["stage"] == closure["stage"] == stage
        and report["registration_sha"]
        == closure["registration_sha"]
        == REGISTRATION_SHA
        and report["gate"] == E190.GATE
        and closure["status"] == "STAGE_COMPLETE"
        and closure["jobs"]
        == len(jobs)
        == {"screen": 27, "confirm": 6, "final": 15}[stage]
        and report["stage_file_sha"] == R190.file_sha(closure_path)
        and set(report["arms"]) == set(arms),
        "CLR_STAGE_REPORT_BINDING_CHANGED",
    )
    receipts = []
    for job in jobs:
        receipt = sealed(
            read(root / f"completed/{R190.job_id(job)}.json"), "receipt_sha"
        )
        require(
            receipt["status"] == "COMPLETED"
            and receipt["job"] == job
            and receipt["registration_sha"] == REGISTRATION_SHA,
            "CLR_STAGE_RECEIPT_CHANGED",
        )
        receipts.append(receipt["receipt_sha"])
    require(closure["receipts"] == receipts, "CLR_STAGE_RECEIPT_ORDER_CHANGED")
    expected = {f"evaluation/{stage}/{arm}-ensemble.parquet" for arm in arms}
    expected.update(
        {
            f"evaluation/{stage}/control-ensemble.parquet",
            f"evaluation/{stage}/native112-ensemble.parquet",
        }
    )
    require(
        set(report["ensemble_files"]) == expected, "CLR_RESEARCH_ENSEMBLE_SET_CHANGED"
    )
    for relative, digest in report["ensemble_files"].items():
        require(
            R190.file_sha(R190.regular(root / relative)) == digest,
            "CLR_RESEARCH_ENSEMBLE_CHANGED",
        )
    return report, closure


def research_documents(root=None):
    """Verify frozen research and independent acceptance; no writers, fit, DB or HTTP."""
    paths = canonical_paths(root)
    docs = {
        key: read(path, EXPECTED_EVIDENCE_SHAS.get(key)) for key, path in paths.items()
    }
    reg = R190.validate_registration(paths["registration"])
    require(
        reg == docs["registration"]
        and reg["registration_sha"] == REGISTRATION_SHA
        and len(reg["code_hashes"]) == 47
        and reg["automatic_adoption"] is False
        and reg["conditional_objective_profile"] == O190.PROFILE
        and reg["blend_definitions"]["CLR"] == {"native112": 0.5, "new_parent": 0.5}
        and reg["control_definition"] == {"native112": 0.5, "P128": 0.5},
        "CLR_FROZEN_RESEARCH_REQUIRED",
    )
    reports, closures = {}, {}
    for stage in ("screen", "confirm", "final"):
        reports[stage], closures[stage] = _report(reg, stage, paths[stage + "_report"])
    choice = sealed(docs["selection"], "selection_sha")
    require(
        choice["status"] == "SELECTED"
        and choice["selected_arm"] == "CLR"
        and choice["registration_sha"] == REGISTRATION_SHA
        and choice["screen_report_sha"] == reports["screen"]["report_sha"]
        and choice["screen_report_file_sha"] == R190.file_sha(paths["screen_report"])
        and E190.choose_screen(reports["screen"]) == "CLR",
        "CLR_DEVELOPMENT_SELECTION_CHANGED",
    )
    for stage in ("confirm", "final"):
        require(
            closures[stage]["selection_file_sha"] == R190.file_sha(paths["selection"]),
            "CLR_LATE_SELECTION_CHANGED",
        )
    overall = E185.overall_conclusion(reports["confirm"], reports["final"], "CLR")
    require(
        overall == reports["final"]["overall_conclusion"]
        and overall["noninferiority_pass"] is True
        and overall["improvement_supported"] is False
        and overall["each_confirm_final_year_raw_pass"] is True,
        "CLR_NONINFERIOR_NONSUPERIOR_RESEARCH_REQUIRED",
    )
    for stage in ("confirm", "final"):
        item = reports[stage]["arms"]["CLR"]["pooled"]
        require(
            item["confidence"] == 0.99
            and item["bootstrap_replicates"] == 20000
            and item["bootstrap_seed"] == 20261116
            and item["bootstrap_unit"] == "paired_race_day"
            and item["coverage"] == 1
            and item["sufficient_population"]
            and item["raw_quality_pass"]
            and item["raw_quality_pass_vs_B50"]
            and item["raw_quality_vs_native112"]["raw_quality_pass"]
            and item["noninferiority_pass"]
            and np.isfinite(item["ci_high"])
            and item["ci_high"] < 0.002 - 1e-12,
            "CLR_99PCT_DUAL_RAW_NONINFERIORITY_REQUIRED",
        )
    require(
        reports["final"]["arms"]["CLR"]["pooled"]["delta_nll"] < -1e-12,
        "CLR_FINAL_POINT_IMPROVEMENT_REQUIRED",
    )
    complete = sealed(docs["cycle_complete"], "complete_sha")
    budget = complete["budget"]
    require(
        complete["status"] == "RESEARCH_CYCLE_COMPLETE"
        and complete["registration_sha"] == REGISTRATION_SHA
        and complete["overall_conclusion"] == overall
        and budget["actual_starts"] == 48
        and budget["charged_starts"] == 54
        and budget["failed_starts"] == 0
        and 0 <= budget["charged_worker_seconds"] <= R190.LIMITS["worker_seconds"],
        "CLR_COMPLETE_CYCLE_REQUIRED",
    )
    for stage in reports:
        require(
            complete["phases"][stage]["report_sha"] == reports[stage]["report_sha"]
            and complete["phases"][stage]["stage_sha"] == closures[stage]["stage_sha"],
            "CLR_CYCLE_STAGE_CLOSURE_CHANGED",
        )
    sci = sealed(docs["scientific_terminal"], "review_sha")
    op = sealed(docs["operational_terminal"], "review_sha")
    require(
        sci["registration_sha"] == op["registration_sha"] == REGISTRATION_SHA
        and sci["new_predictive_models_independently_replayed"] == 48
        and sci["maximum_native_probability_abs_diff"] <= 1e-12
        and sci[
            "conditional_gradient_Hessian_and_native_single_softmax_independently_verified"
        ]
        and sci["all_seed_raw_blends_ensembles_and_metrics_independently_reconstructed"]
        and sci["stage_report_selection_completed_receipt_and_cycle_hashes_closed"]
        and sci["overall_conclusion"] == overall
        and sci["budget"] == budget
        and op["status"] == "OPERATIONAL_TERMINAL_PASS"
        and op["predictive_fit_closure"]["budget"] == budget
        and op["protected_production"]["protected_legacy_files"] == 3615
        and op["owned_process_closure"]["remaining"] == [],
        "CLR_INDEPENDENT_TERMINAL_REQUIRED",
    )
    for key, path in paths.items():
        if key not in ("scientific_terminal", "acceptance"):
            require(
                sci["physical_references"][str(path)] == R190.file_sha(path),
                "CLR_INDEPENDENT_RESEARCH_BINDING_CHANGED",
            )
    accepted = sealed(docs["acceptance"], "acceptance_sha")
    require(
        accepted["status"] == "ACCEPTED_RESEARCH_NONINFERIOR_NO_IMPROVEMENT_PROOF"
        and accepted["registration_sha"] == REGISTRATION_SHA
        and accepted["selected_arm"] == "CLR"
        and accepted["overall_conclusion"] == overall
        and accepted["budget"] == budget
        and accepted["automatic_adoption"] is False
        and accepted["real_corpus_LightGBM_fits"] == 48,
        "CLR_RESEARCH_ACCEPTANCE_CHANGED",
    )
    reports["overall"] = overall
    return reg, paths, reports


def model_documents(reg, promotion=None):
    data, numeric, categorical = R190.input_schema(reg, "CLR")
    require(
        len(numeric) == 120
        and len(categorical) == 26
        and len(set(numeric + categorical)) == 146,
        "CLR146_FEATURE_SCHEMA_INVALID",
    )
    if promotion is not None:
        require(
            promotion["feature_numeric"] == numeric
            and promotion["feature_categorical"] == categorical
            and set(promotion["receipt_file_shas"]) == {str(i) for i in range(1, 16)}
            and len(promotion["model_manifest_shas"])
            == len(set(promotion["model_manifest_shas"]))
            == 15
            and len(promotion["model_shas"]) == len(set(promotion["model_shas"])) == 15,
            "CLR_PROMOTED_SEED_SET_INCOMPLETE",
        )
    root = Path(reg["artifact_root"])
    result = []
    for seed in range(1, 16):
        job = {"arm": "CLR", "year": 2026, "seed": seed}
        done = R190.completed_job(reg, job, replay=False)
        require(done is not None, "CLR_COMPLETED_SEED_REQUIRED")
        directory = root / done["output"]
        manifest = sealed(read(directory / "manifest.json"), "manifest_sha")
        receipt_path = root / f"completed/{R190.job_id(job)}.json"
        require(
            manifest["schema_version"] == "jrdb-race-probe190-model-v1"
            and manifest["job"] == job
            and manifest["registration_sha"] == REGISTRATION_SHA
            and manifest["source_contract_sha"] == CONTRACT_SHA
            and manifest["source_contract_version"] == VERSION
            and manifest["features"] == numeric + categorical
            and manifest["numeric"] == numeric
            and manifest["categorical"] == categorical
            and manifest["train_from"] == "2007-01-01"
            and manifest["training_cutoff"] == "2025-12-31"
            and manifest["rounds"] == 300
            and manifest["params"] == {**R190.recipe_for("CLR")["params"], "seed": seed}
            and manifest["objective_profile"] == O190.PROFILE
            and manifest["runtime"] == R190.runtime()
            and manifest["training_group_profile"]["complete_unique_winner_checked"]
            is True
            and manifest["target_group_profile"]["complete_unique_winner_checked"]
            is True
            and manifest["production_activation_allowed"] is False
            and manifest["legacy_mapping_dependency"] is False
            and manifest["training_weights"]["definition"] == "uniform"
            and manifest["training_weights"]["applied_to_dataset"] is False
            and manifest["training_rows"] >= 50000
            and manifest["target_rows"] > 0
            and 0 <= manifest["native_roundtrip_max_abs_diff"] <= 1e-12,
            "CLR_IMMUTABLE_PARENT_PROFILE_CHANGED",
        )
        maps, observed = manifest["cat_maps"], manifest["observed_categories"]
        require(
            set(maps) == set(observed) == set(categorical),
            "CLR_TRAIN_ONLY_MAPS_REQUIRED",
        )
        for name in categorical:
            require(
                isinstance(maps[name], dict)
                and isinstance(observed[name], dict)
                and set(observed[name].values()) <= set(maps[name])
                and all(type(v) is int for v in maps[name].values())
                and sorted(maps[name].values()) == list(range(len(maps[name]))),
                "CLR_CATEGORY_MAP_INVALID",
            )
        if promotion is not None:
            require(
                promotion["receipt_file_shas"][str(seed)] == R190.file_sha(receipt_path)
                and promotion["model_manifest_shas"][seed - 1]
                == manifest["manifest_sha"]
                and promotion["model_shas"][seed - 1] == manifest["model_sha"]
                and promotion["completed_receipt_shas"][seed - 1]
                == done["receipt_sha"],
                "CLR_PROMOTED_MODEL_CHANGED",
            )
        raw = (directory / "model.txt").read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == manifest["model_sha"],
            "CLR_MODEL_BYTES_CHANGED",
        )
        result.append((manifest, raw, done["receipt_sha"], R190.file_sha(receipt_path)))
    return tuple(result)


def validate_promotion(descriptor):
    try:
        require(
            isinstance(descriptor, dict)
            and set(descriptor) == {"promotion_path", "promotion_file_sha"}
            and R190.SHA.fullmatch(str(descriptor["promotion_file_sha"])),
            "CLR_PROMOTION_DESCRIPTOR_REQUIRED",
        )
        path = Path(descriptor["promotion_path"])
        require(
            path.is_relative_to(ROOT / "artifacts/source-adoption191"),
            "CLR_PROMOTION_LOCATION_INVALID",
        )
        p = sealed(read(path, descriptor["promotion_file_sha"]), "promotion_sha")
        require(
            p["schema_version"] == "jrdb-clr-promotion191-v1"
            and p["status"] == "PROMOTED"
            and p["model_version"] == MODEL_VERSION
            and p["user_authorization"] == AUTHORIZATION
            and p["weights"] == WEIGHTS
            and p["source_contract_sha"] == CONTRACT_SHA
            and p["source_contract_version"] == VERSION
            and p["automatic_adoption"] is False
            and p["research_improvement_supported"] is False
            and p["statistical_superiority_claimed"] is False
            and p["noninferiority_pass"] is True
            and p["historical_point_in_time_proven"] is False
            and p["prospective_improvement_proven"] is False
            and p["new_fits"] == 0
            and p["probability_renormalization"] is False
            and p["calibration_fit"] is False
            and p["relative_input_unavailable_fallback"] == "winB50"
            and p["objective_profile"] == O190.PROFILE,
            "CLR_EXPLICIT_USER_PROMOTION_REQUIRED",
        )
        day = dt.date.fromisoformat(p["effective_from"])
        require(
            p["effective_from"] == day.isoformat()
            and dt.date(2026, 11, 17) <= day <= dt.date(2026, 12, 31)
            and p["effective_through"] == "2026-12-31",
            "CLR_PROMOTION_DATE_INVALID",
        )
        calendar = sealed(
            read(p["official_calendar_path"], p["official_calendar_file_sha"]),
            "receipt_sha",
        )
        authorized_day = dt.date.fromisoformat(p["authorized_jst_date"])
        future = sorted(
            d
            for d in calendar["venues_by_day"]
            if authorized_day < dt.date.fromisoformat(d)
        )
        require(
            calendar["status"] == "OFFICIAL_CALENDAR_VERIFIED"
            and future
            and p["effective_from"] == authorized_day.isoformat()
            and p["next_official_meeting_date"] == future[0]
            and p["next_official_meeting_venues"]
            == calendar["venues_by_day"][future[0]],
            "CLR_NEXT_OFFICIAL_MEETING_REQUIRED",
        )
        reg, paths, reports = research_documents()
        for name, source in paths.items():
            require(
                p[name + "_path"] == str(source)
                and p[name + "_file_sha"] == R190.file_sha(source),
                "CLR_PROMOTION_RESEARCH_BINDING_CHANGED",
            )
        require(
            p["registration_sha"] == REGISTRATION_SHA
            and p["overall_conclusion"] == reports["overall"]
            and p["core_research_code_hashes"] == reg["code_hashes"]
            and p["feature_schema_sha"] == reg["feature_schema_sha"]
            and p["feature_definition"] == reg["feature_definition"]
            and p["loaded_model_objects"] == 81,
            "CLR_PROMOTION_CONCLUSION_CHANGED",
        )
        old112 = P183.validate_promotion(p["parent112_adoption"])
        oldb50 = P187.validate_promotion(p["fallback_b50_adoption"])
        require(
            old112["registration_sha"] == reg["baseline"]["registration_sha"]
            and p["parent112_model_shas"] == old112["model_shas"]
            and p["fallback_b50_promotion_sha"] == oldb50["promotion_sha"]
            and oldb50["parent112_adoption"] == p["parent112_adoption"],
            "CLR_FALLBACK_PARENT_BINDING_CHANGED",
        )
        previous = read(p["previous_quality_path"], p["previous_quality_file_sha"])
        require(
            previous["status"] == "PASS"
            and previous["blended_heads"] == {"winB50": "PASS"}
            and previous["jrdb_b50_adoption"] == p["fallback_b50_adoption"],
            "CLR_PREVIOUS_B50_QUALITY_CHANGED",
        )
        model_documents(reg, p)
        return p
    except NativeUnavailable:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
        raise NativeUnavailable("CLR_PROMOTION_INVALID") from None


def load_head(descriptor, booster_factory=None):
    try:
        p = validate_promotion(descriptor)
        reg = R190.validate_registration(p["registration_path"])
        factory = booster_factory or (lambda raw: lgb.Booster(model_str=raw.decode()))
        seeds = []
        for manifest, raw, receipt_sha, _ in model_documents(reg, p):
            booster = factory(raw)
            require(
                booster.feature_name() == manifest["features"]
                and booster.num_feature() == 146
                and booster.current_iteration() == manifest["actual_iterations"]
                and 1 <= booster.current_iteration() <= 300,
                "CLR_BOOSTER_PROFILE_CHANGED",
            )
            seeds.append(NativeSeed(manifest, booster, receipt_sha))
        return tuple(seeds)
    except NativeUnavailable:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
        raise NativeUnavailable("CLR_PROMOTION_INVALID") from None


def _mean_prediction(seeds, rows):
    """Score every complete field: one softmax per seed; no sigmoid or later normalization."""
    require(
        len(seeds) == 15 and len(rows) > 0 and "race_id" in rows,
        "CLR_COMPLETE_SEEDS_AND_ROWS_REQUIRED",
    )
    ids = rows.race_id.astype(str).to_numpy()
    order = np.argsort(ids, kind="stable")
    sizes = O190.sizes_from_ids(ids[order])
    if "horse_id" in rows:
        require(
            not rows.duplicated(["race_id", "horse_id"]).any(),
            "CLR_HORSE_KEYS_DUPLICATED",
        )
    if "field_size" in rows:
        require(
            np.array_equal(
                np.repeat(sizes, sizes), rows.iloc[order].field_size.to_numpy()
            ),
            "CLR_COMPLETE_FIELD_REQUIRED",
        )
    require(
        {s.manifest["seed"] for s in seeds} == set(range(1, 16)),
        "CLR_SEED_SET_INCOMPLETE",
    )
    values = []
    for item in seeds:
        manifest = sealed(item.manifest, "manifest_sha")
        require(
            manifest["objective_profile"] == O190.PROFILE
            and manifest["arm"] == "CLR"
            and len(manifest["features"]) == 146,
            "CLR_LOADED_PROFILE_CHANGED",
        )
        scores = np.asarray(
            item.booster.predict(
                design_matrix(rows, manifest), raw_score=True, num_threads=1
            ),
            dtype=float,
        )
        require(
            scores.shape == (len(rows),) and np.isfinite(scores).all(),
            "CLR_NATIVE_RAW_SCORES_INVALID",
        )
        probability = np.empty(len(rows), dtype=float)
        probability[order] = O190.probabilities(scores[order], sizes)
        values.append(probability)
    return np.mean(values, axis=0)


def mean_prediction(seeds, rows):
    try:
        return _mean_prediction(seeds, rows)
    except NativeUnavailable:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
        raise NativeUnavailable("CLR_NATIVE_PREDICTION_INVALID") from None
