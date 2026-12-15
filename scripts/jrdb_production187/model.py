"""Read-only promotion of P128 for the explicitly adopted raw B50 ensemble."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np

from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.production import (
    NativeSeed,
    NativeUnavailable,
)
from scripts.jrdb_feature_probe185 import evaluate as E185, runner as R185
from scripts.jrdb_feature_probe186 import evaluate as E186, runner as R186
from scripts.jrdb_production183 import model as P183

ROOT = Path(R186.__file__).resolve().parents[2]
REGISTRATION_SHA = "3fd9e841d7f9ddee66480fc901d862fdb38ec95e3476eec5f774cb3bc3ee7586"
P128_REGISTRATION_SHA = (
    "d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585"
)
MODEL_VERSION = "mev-ens15-native187-b50-v1"
AUTHORIZATION = "ADOPT_B50_SMALL_POINT_IMPROVEMENT_WITH_NONINFERIORITY"
WEIGHTS = {"win112": 0.5, "win128": 0.5}
SEEDS = 15
EXPECTED_EVIDENCE_SHAS = {
    "terminal": "0991989e21dfc23cf5ec6937adfb95465ca313e03c701d01b351eed673951cea",
    "acceptance": "d0d468a6303e904a2fe096b3a09477832d9068e750b56d994f6026d047164d0c",
}


def require(condition, code):
    if not condition:
        raise NativeUnavailable(code)


def read(path, expected=None):
    p = Path(path)
    require(p.is_absolute() and ".." not in p.parts, "B50_ABSOLUTE_PIN_REQUIRED")
    R186.regular(p)
    require(expected is None or R186.file_sha(p) == expected, "B50_PINNED_FILE_CHANGED")
    return R186.read(p)


def sealed(value, key):
    require(
        value.get(key)
        == R186.identity_sha({k: v for k, v in value.items() if k != key}),
        "B50_SEMANTIC_SEAL_CHANGED",
    )
    return value


def canonical_paths(root=None):
    root = ROOT if root is None else Path(root)
    base = root / "artifacts/jrdb-feature-probe186"
    return {
        "registration": base / "training/registration.json",
        "parent128_registration": root
        / "artifacts/jrdb-feature-probe185/training/registration.json",
        "screen_report": base / "training/evaluation/screen/report.json",
        "selection": base / "training/selection.json",
        "confirm_report": base / "training/evaluation/confirm/report.json",
        "final_report": base / "training/evaluation/final/report.json",
        "cycle_complete": base / "training/cycle-complete.json",
        "terminal": base / "reviews/terminal.json",
        "acceptance": base / "acceptance-final.json",
    }


def _report(reg, stage, path):
    report = sealed(read(path), "report_sha")
    training = Path(reg["artifact_root"])
    closure_path = training / f"stages/{stage}.json"
    closure = sealed(read(closure_path), "stage_sha")
    require(
        report.get("stage") == stage
        and report.get("registration_sha") == reg["registration_sha"]
        and report.get("gate") == E186.GATE
        and report.get("stage_file_sha") == R186.file_sha(closure_path)
        and closure.get("registration_sha") == reg["registration_sha"]
        and closure.get("stage") == stage,
        "B50_REPORT_CONTEXT_CHANGED",
    )
    if stage == "screen":
        require(
            closure.get("status") == "STAGE_COMPLETE"
            and closure.get("jobs") == 54
            and set(report.get("arms", {})) == set(E186.ALL_ARMS),
            "B50_DEVELOPMENT_SCOPE_CHANGED",
        )
    else:
        require(
            closure.get("status") == "VIRTUAL_STAGE_COMPLETE"
            and closure.get("jobs") == 0
            and closure.get("new_fits") == 0
            and closure.get("selected_arm") == "B50"
            and closure.get("virtual_jobs") == (6 if stage == "confirm" else 15)
            and set(report.get("arms", {})) == {"B50"},
            "B50_VIRTUAL_SCOPE_CHANGED",
        )
    expected = {f"evaluation/{stage}/{a}-ensemble.parquet" for a in report["arms"]}
    expected.add(f"evaluation/{stage}/control-ensemble.parquet")
    require(
        set(report.get("ensemble_files", {})) == expected, "B50_ENSEMBLE_SET_CHANGED"
    )
    for relative, sha in report["ensemble_files"].items():
        require(
            R186.file_sha(R186.regular(training / relative)) == sha,
            "B50_ENSEMBLE_BYTES_CHANGED",
        )
    return report


def research_documents(root=None):
    """Validate immutable evidence only; never call research writers or old live snapshots."""
    paths = canonical_paths(root)
    docs = {k: read(p, EXPECTED_EVIDENCE_SHAS.get(k)) for k, p in paths.items()}
    reg = R186.validate_registration(paths["registration"])
    parent = R185.validate_registration(paths["parent128_registration"])
    require(
        reg == docs["registration"]
        and parent == docs["parent128_registration"]
        and reg["registration_sha"] == REGISTRATION_SHA
        and parent["registration_sha"] == P128_REGISTRATION_SHA
        and len(reg["code_hashes"]) == 47
        and len(parent["code_hashes"]) == 36
        and reg["automatic_adoption"] is False
        and parent["automatic_adoption"] is False
        and reg["blend_definitions"]["B50"] == {"native112": 0.5, "P128": 0.5}
        and reg["blend_parent"]["registration_sha"] == parent["registration_sha"]
        and reg["blend_parent"]["registration_file_sha"]
        == R186.file_sha(paths["parent128_registration"]),
        "B50_IMMUTABLE_RESEARCH_REGISTRATIONS_REQUIRED",
    )
    screen, confirm, final = (
        _report(reg, s, paths[s + "_report"]) for s in ("screen", "confirm", "final")
    )
    choice = sealed(docs["selection"], "selection_sha")
    require(
        choice.get("status") == "SELECTED"
        and choice.get("selected_arm") == "B50"
        and choice.get("registration_sha") == reg["registration_sha"]
        and choice.get("screen_report_sha") == screen["report_sha"]
        and choice.get("screen_report_file_sha")
        == R186.file_sha(paths["screen_report"])
        and E186.choose_screen(screen) == "B50",
        "B50_FIXED_DEVELOPMENT_SELECTION_REQUIRED",
    )
    for stage in ("confirm", "final"):
        closure = read(Path(reg["artifact_root"]) / f"stages/{stage}.json")
        require(
            closure.get("selection_sha") == choice["selection_sha"]
            and closure.get("selection_file_sha") == R186.file_sha(paths["selection"]),
            "B50_SELECTION_CLOSURE_CHANGED",
        )
    overall = E185.overall_conclusion(confirm, final, "B50")
    require(
        overall == final.get("overall_conclusion")
        and overall.get("noninferiority_pass") is True
        and overall.get("improvement_supported") is False
        and overall.get("each_confirm_final_year_raw_pass") is True,
        "B50_NONINFERIOR_NONSUPERIOR_RESEARCH_REQUIRED",
    )
    for report in (confirm, final):
        result = report["arms"]["B50"]["pooled"]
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
            "B50_NEGATIVE_POINT_99_NONINFERIORITY_REQUIRED",
        )
    complete = sealed(docs["cycle_complete"], "complete_sha")
    budget = complete.get("budget", {})
    require(
        complete.get("status") == "RESEARCH_CYCLE_COMPLETE"
        and complete.get("registration_sha") == reg["registration_sha"]
        and complete.get("overall_conclusion") == overall
        and budget.get("actual_starts") == 54
        and budget.get("charged_starts") == 60
        and budget.get("failed_starts") == 0
        and 0
        <= budget.get("charged_worker_seconds", -1)
        <= R186.LIMITS["worker_seconds"]
        and all(
            complete.get("phases", {}).get(s, {}).get("report_sha") == r["report_sha"]
            for s, r in (("screen", screen), ("confirm", confirm), ("final", final))
        ),
        "B50_COMPLETE_CYCLE_REQUIRED",
    )
    terminal = sealed(docs["terminal"], "review_sha")
    require(
        terminal.get("status") == "PASS"
        and terminal.get("registration_sha") == reg["registration_sha"]
        and terminal.get("registration_file_sha")
        == R186.file_sha(paths["registration"])
        and terminal.get("all_native_max_abs_diff") == 0.0
        and terminal.get("new_models_independently_native_verified") == 54
        and terminal.get("parent_models_independently_native_verified_reused") == 60
        and terminal.get("all_virtual_raw_formulas_and_parent_receipts_verified") == 39
        and terminal.get("all_final_15seed_ensembles_independently_reconstructed")
        is True
        and terminal.get("all_probability_metrics_top1_proxy_verified") is True
        and terminal.get("paired_direct_day_bootstrap_99_and_95_verified") is True
        and terminal.get("overall_AND_conclusion_independently_verified") == overall
        and terminal.get("fit") == terminal.get("virtual_new_fits") == 0
        and terminal.get("budget_independently_verified", {}).get("unfinished") == 0,
        "B50_INDEPENDENT_TERMINAL_REQUIRED",
    )
    for name in paths:
        if name not in ("terminal", "acceptance"):
            require(
                terminal.get("physical_references", {}).get(str(paths[name]))
                == R186.file_sha(paths[name]),
                "B50_INDEPENDENT_RESEARCH_BYTES_CHANGED",
            )
    acceptance = sealed(docs["acceptance"], "acceptance_sha")
    require(
        acceptance.get("registration_sha") == reg["registration_sha"]
        and acceptance.get("status") == "RESEARCH_COMPLETE_RETROSPECTIVE_NONINFERIOR"
        and acceptance.get("overall_conclusion") == overall
        and acceptance.get("selected_arm") == "B50"
        and acceptance.get("budget") == budget
        and acceptance.get("automatic_adoption") is False,
        "B50_RESEARCH_ACCEPTANCE_CHANGED",
    )
    # These are the formula-bearing records. Do not re-create a missing virtual record.
    expected = []
    for stage, arms in (
        ("screen", ("B25", "B50")),
        ("confirm", ("B50",)),
        ("final", ("B50",)),
    ):
        receipts = []
        for arm in arms:
            for year in R186.STAGES[stage]["years"]:
                for seed in range(1, R186.STAGES[stage]["seeds"] + 1):
                    p = (
                        Path(reg["artifact_root"])
                        / f"virtual/{arm}/year={year}/seed={seed}/receipt.json"
                    )
                    receipt = sealed(read(p), "virtual_sha")
                    prediction = p.parent / "predictions.parquet"
                    require(
                        receipt.get("kind") == "FIXED_RAW_PREDICTION_BLEND"
                        and receipt.get("job")
                        == {"arm": arm, "year": year, "seed": seed}
                        and receipt.get("registration_sha") == reg["registration_sha"]
                        and receipt.get("definition") == reg["blend_definitions"][arm]
                        and receipt.get("new_fits") == 0
                        and receipt.get("model_artifact_present") is False
                        and receipt.get("probability_renormalization") is False
                        and receipt.get("calibration_fit") is False
                        and receipt.get("prediction_file_sha")
                        == R186.file_sha(prediction),
                        "B50_VIRTUAL_FORMULA_BINDING_CHANGED",
                    )
                    refs = terminal.get("physical_references", {})
                    require(
                        refs.get(str(p)) == R186.file_sha(p)
                        and refs.get(str(prediction)) == R186.file_sha(prediction),
                        "B50_INDEPENDENT_VIRTUAL_BYTES_CHANGED",
                    )
                    for name, meta_key, old_arm in (
                        ("native112", "baseline", "C112"),
                        ("P128", "blend_parent", "P128"),
                    ):
                        parent_ref = receipt.get("parents", {}).get(name, {})
                        meta = reg[meta_key]
                        key = f"{old_arm}/year={year}/seed={seed}"
                        parent_receipt = Path(parent_ref.get("receipt_path", ""))
                        require(
                            parent_ref.get("job")
                            == {"arm": old_arm, "year": year, "seed": seed}
                            and parent_ref.get("parent_registration_sha")
                            == meta["registration_sha"]
                            and parent_ref.get("receipt_file_sha")
                            == meta["receipts"][key]
                            and R186.file_sha(R186.regular(parent_receipt))
                            == meta["receipts"][key],
                            "B50_VIRTUAL_PARENT_CHANGED",
                        )
                    receipts.append(receipt["virtual_sha"])
                    expected.append(p)
        if stage != "screen":
            require(
                read(Path(reg["artifact_root"]) / f"stages/{stage}.json")["receipts"]
                == receipts,
                "B50_VIRTUAL_STAGE_RECEIPTS_CHANGED",
            )
    require(len(expected) == 39, "B50_VIRTUAL_POPULATION_CHANGED")
    return (
        reg,
        parent,
        paths,
        {"screen": screen, "confirm": confirm, "final": final, "overall": overall},
    )


def model_documents(parent, promotion=None):
    """Read all four immutable artifacts and the complete attempt closure for each P128 seed."""
    data, numeric, categorical = R185.input_schema(parent, "P128")
    require(
        len(numeric) == 102
        and len(categorical) == 26
        and len(set(numeric + categorical)) == 128,
        "B50_P128_FEATURE_SCHEMA_INVALID",
    )
    if promotion is not None:
        require(
            promotion.get("feature_numeric") == numeric
            and promotion.get("feature_categorical") == categorical
            and set(promotion.get("receipt_file_shas", {}))
            == {str(x) for x in range(1, SEEDS + 1)}
            and len(promotion.get("model_manifest_shas", [])) == SEEDS
            and len(promotion.get("model_shas", [])) == SEEDS
            and len(set(promotion["model_manifest_shas"])) == SEEDS
            and len(set(promotion["model_shas"])) == SEEDS,
            "B50_PROMOTED_SEED_SET_INCOMPLETE",
        )
    root, result = Path(parent["artifact_root"]), []
    for seed in range(1, SEEDS + 1):
        job = {"arm": "P128", "year": 2026, "seed": seed}
        done = R185.completed_job(parent, job, replay=False)
        require(done is not None, "B50_P128_COMPLETED_SEED_REQUIRED")
        directory = root / done["output"]
        manifest = sealed(read(directory / "manifest.json"), "manifest_sha")
        receipt_path = root / f"completed/{R185.job_id(job)}.json"
        require(
            manifest.get("schema_version") == "jrdb-feature-probe185-model-v1"
            and manifest.get("production_activation_allowed") is False
            and manifest.get("legacy_mapping_dependency") is False
            and manifest.get("job") == job
            and manifest.get("arm") == "P128"
            and manifest.get("year") == 2026
            and manifest.get("seed") == seed
            and manifest.get("registration_sha") == parent["registration_sha"]
            and manifest.get("source_contract_sha") == CONTRACT_SHA
            and manifest.get("source_contract_version") == VERSION
            and manifest.get("features") == numeric + categorical
            and manifest.get("numeric") == numeric
            and manifest.get("categorical") == categorical
            and manifest.get("train_from") == "2007-01-01"
            and manifest.get("training_cutoff") == "2025-12-31"
            and manifest.get("rounds") == 300
            and manifest.get("params") == {**R185.FIXED_PARAMS, "seed": seed}
            and manifest.get("runtime") == R185.runtime()
            and manifest.get("training_weights", {}).get("applied_to_dataset") is False
            and manifest.get("training_weights", {}).get("definition") == "uniform"
            and type(manifest.get("training_rows")) is int
            and manifest["training_rows"] >= 50000
            and type(manifest.get("target_rows")) is int
            and manifest["target_rows"] > 0
            and type(manifest.get("native_roundtrip_max_abs_diff")) in (int, float)
            and 0 <= manifest["native_roundtrip_max_abs_diff"] <= 1e-12,
            "B50_IMMUTABLE_P128_PROFILE_CHANGED",
        )
        maps, observed = (
            manifest.get("cat_maps", {}),
            manifest.get("observed_categories", {}),
        )
        require(
            set(maps) == set(observed) == set(categorical),
            "B50_TRAIN_ONLY_MAPS_REQUIRED",
        )
        for name in categorical:
            require(
                isinstance(maps[name], dict)
                and isinstance(observed[name], dict)
                and set(observed[name].values()) <= set(maps[name])
                and all(type(v) is int for v in maps[name].values())
                and sorted(maps[name].values()) == list(range(len(maps[name]))),
                "B50_CATEGORY_MAP_INVALID",
            )
        if promotion is not None:
            require(
                promotion["receipt_file_shas"][str(seed)] == R186.file_sha(receipt_path)
                and promotion["model_manifest_shas"][seed - 1]
                == manifest["manifest_sha"]
                and promotion["model_shas"][seed - 1] == manifest["model_sha"],
                "B50_PROMOTED_MODEL_BYTES_CHANGED",
            )
        raw = (directory / "model.txt").read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == manifest["model_sha"],
            "B50_MODEL_BYTES_CHANGED",
        )
        result.append((manifest, raw, done["receipt_sha"], R186.file_sha(receipt_path)))
    return tuple(result)


def validate_promotion(descriptor):
    try:
        require(
            isinstance(descriptor, dict)
            and set(descriptor) == {"promotion_path", "promotion_file_sha"}
            and R186.SHA.fullmatch(str(descriptor["promotion_file_sha"])),
            "B50_PROMOTION_DESCRIPTOR_REQUIRED",
        )
        path = Path(descriptor["promotion_path"])
        require(
            path.is_relative_to(ROOT / "artifacts/source-adoption187"),
            "B50_PROMOTION_LOCATION_INVALID",
        )
        p = sealed(read(path, descriptor["promotion_file_sha"]), "promotion_sha")
        require(
            p.get("status") == "PROMOTED"
            and p.get("schema_version") == "jrdb-b50-promotion187-v1"
            and p.get("model_version") == MODEL_VERSION
            and p.get("user_authorization") == AUTHORIZATION
            and p.get("weights") == WEIGHTS
            and p.get("source_contract_sha") == CONTRACT_SHA
            and p.get("source_contract_version") == VERSION
            and p.get("automatic_adoption") is False
            and p.get("research_improvement_supported") is False
            and p.get("noninferiority_pass") is True
            and p.get("research_artifacts_modified") is False,
            "B50_EXPLICIT_PROMOTION_REQUIRED",
        )
        require(
            p.get("probability_renormalization") is False
            and p.get("calibration_fit") is False
            and p.get("new_fits") == 0
            and p.get("effective_through") == "2026-12-31"
            and p.get("p16_unavailable_fallback") == "win112",
            "B50_RESEARCH_ONLY_SEMANTICS_CHANGED",
        )
        day = dt.date.fromisoformat(p["effective_from"])
        require(
            p["effective_from"] == day.isoformat()
            and dt.date(2026, 11, 17) <= day <= dt.date(2026, 12, 31),
            "B50_PROMOTION_DATE_INVALID",
        )
        reg, parent, paths, reports = research_documents()
        for name, source in paths.items():
            require(
                p.get(name + "_path") == str(source)
                and p.get(name + "_file_sha") == R186.file_sha(source),
                "B50_CANONICAL_EVIDENCE_BINDING_CHANGED",
            )
        require(
            p.get("registration_sha") == reg["registration_sha"]
            and p.get("parent128_registration_sha") == parent["registration_sha"]
            and p.get("baseline_registration_sha")
            == R186.read(reg["baseline"]["registration_path"])["baseline"][
                "registration_sha"
            ]
            and p.get("weights") == WEIGHTS
            and p.get("overall_conclusion") == reports["overall"],
            "B50_PROMOTION_RESEARCH_BINDING_CHANGED",
        )
        old = P183.validate_promotion(p["parent112_adoption"])
        require(
            p.get("parent112_model_shas") == old["model_shas"]
            and old["registration_sha"] == reg["baseline"]["registration_sha"]
            and old["baseline_registration_sha"] == p["baseline_registration_sha"],
            "B50_PARENT112_BINDING_CHANGED",
        )
        model_documents(parent, p)
        return p
    except NativeUnavailable:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
        raise NativeUnavailable("B50_PROMOTION_INVALID") from None


def load_head(descriptor, booster_factory=None):
    """Load P128 only; the native112 parent is already loaded by the183 fallback loader."""
    try:
        p = validate_promotion(descriptor)
        parent = R185.validate_registration(p["parent128_registration_path"])
        factory = booster_factory or (
            lambda raw: lgb.Booster(model_str=raw.decode("utf-8"))
        )
        seeds = []
        for manifest, raw, receipt_sha, _ in model_documents(parent, p):
            booster = factory(raw)
            require(
                booster.feature_name() == manifest["features"]
                and booster.num_feature() == 128
                and booster.current_iteration() == manifest["actual_iterations"]
                and 1 <= booster.current_iteration() <= 300,
                "B50_P128_BOOSTER_PROFILE_CHANGED",
            )
            seeds.append(NativeSeed(manifest, booster, receipt_sha))
        return tuple(seeds)
    except NativeUnavailable:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
        raise NativeUnavailable("B50_PROMOTION_INVALID") from None
