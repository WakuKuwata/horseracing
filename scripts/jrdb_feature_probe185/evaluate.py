"""Two fixed hypotheses versus saved native112, with development-only selection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_feature_probe181.evaluate import ensemble, fields
from scripts.jrdb_feature_probe182 import evaluate as old_eval, runner as old_runner

from . import runner as R

GATE = {
    **{
        k: old_eval.GATE[k]
        for k in (
            "bootstrap_replicates",
            "bootstrap_seed",
            "confidence",
            "diagnostic_confidence",
            "nll_noninferiority_margin",
            "numerical_zero_tolerance",
            "ece_ratio_limit",
            "ece_absolute_tolerance",
            "raw_logloss_delta_limit",
            "brier_delta_limit",
            "minimum_races",
            "minimum_days",
            "required_field_coverage",
        )
    },
    "primary_reference": "native182_C112_own_saved_predictions",
    "screen_years": [2021, 2022, 2023],
    "screen_improved_years": 2,
    "screen_requires_negative_pooled_delta": True,
    "tie_tolerance": 1e-12,
    "tie_order": ["P128", "PW128"],
    "confirm_years": [2024, 2025],
    "final_years": [2026],
    "overall_requires_confirm_and_final": True,
    "overall_requires_each_confirm_final_year_raw_quality": True,
    "automatic_adoption": False,
    "unseen_holdout": False,
    "historical_point_in_time_proven": False,
    "multiplicity_adjusted_for_prior_research": False,
}

# All numerical probability/CI rules are reused unchanged from the audited182 evaluator.
compare = old_eval.compare


def baseline_predictions(reg, year, seeds):
    meta = reg["baseline"]
    R.require(
        R.file_sha(meta["registration_path"]) == meta["registration_file_sha"],
        "BASELINE_REGISTRATION_BYTES_CHANGED",
    )
    old = old_runner.validate_registration(meta["registration_path"])
    R.require(
        old["registration_sha"] == meta["registration_sha"],
        "BASELINE_REGISTRATION_CHANGED",
    )
    for seed in range(1, seeds + 1):
        key = f"C112/year={year}/seed={seed}"
        path = Path(old["artifact_root"]) / ("completed/" + key + ".json")
        R.require(R.file_sha(path) == meta["receipts"][key], "BASELINE_RECEIPT_CHANGED")
    result, audits = old_eval.candidate_predictions(old, year, seeds)
    return result, audits


def candidate_predictions(reg, arm, year, seeds):
    parts, audits = [], []
    for seed in range(1, seeds + 1):
        job = {"arm": arm, "year": year, "seed": seed}
        done = R.completed_job(reg, job, replay=True)
        R.require(done is not None, "CANDIDATE_FIT_MISSING")
        path = Path(reg["artifact_root"]) / done["output"] / "predictions.parquet"
        parts.append(pd.read_parquet(path))
        audits.append(
            {
                "job": job,
                "receipt_sha": done["receipt_sha"],
                "native_replay_verified": True,
            }
        )
    return ensemble(parts, list(range(1, seeds + 1))), audits


def selection(reg):
    path = Path(reg["artifact_root"]) / "selection.json"
    value = R.sealed(R.read(path), "selection_sha")
    report_path = Path(reg["artifact_root"]) / "evaluation/screen/report.json"
    report = R.sealed(R.read(report_path), "report_sha")
    R.require(
        value["registration_sha"] == reg["registration_sha"]
        and value["screen_report_file_sha"] == R.file_sha(report_path)
        and value["screen_report_sha"] == report["report_sha"],
        "SELECTION_CHANGED",
    )
    return value


def selected_arms(reg, stage):
    if stage == "screen":
        return list(R.ARMS)
    value = selection(reg)
    R.require(
        value["status"] == "SELECTED" and value["selected_arm"] in R.ARMS,
        "SELECTED_ARM_REQUIRED",
    )
    return [value["selected_arm"]]


def stage_closure(reg, stage):
    path = Path(reg["artifact_root"]) / f"stages/{stage}.json"
    value = R.sealed(R.read(path), "stage_sha")
    jobs = R.stage_jobs(reg, stage, arms=selected_arms(reg, stage))
    R.require(
        value["status"] == "STAGE_COMPLETE"
        and value["registration_sha"] == reg["registration_sha"]
        and value["stage"] == stage
        and value["jobs"] == len(jobs),
        "STAGE_CLOSURE_CHANGED",
    )
    receipts = []
    for job in jobs:
        done = R.completed_job(reg, job, replay=False)
        R.require(done is not None, "STAGE_FIT_MISSING")
        receipts.append(done["receipt_sha"])
    R.require(value["receipts"] == receipts, "STAGE_RECEIPTS_CHANGED")
    return path


def read_report(reg, stage):
    path = Path(reg["artifact_root"]) / f"evaluation/{stage}/report.json"
    value = R.sealed(R.read(path), "report_sha")
    R.require(
        value["registration_sha"] == reg["registration_sha"]
        and value["gate"] == GATE
        and value["stage"] == stage
        and value["stage_file_sha"] == R.file_sha(stage_closure(reg, stage)),
        "REPORT_CHANGED",
    )
    arms = selected_arms(reg, stage)
    expected = {f"evaluation/{stage}/{a}-ensemble.parquet" for a in arms}
    expected.add(f"evaluation/{stage}/control-ensemble.parquet")
    R.require(set(value["ensemble_files"]) == expected, "REPORT_FILES_CHANGED")
    for name, sha in value["ensemble_files"].items():
        R.require(
            R.file_sha(Path(reg["artifact_root"]) / name) == sha, "ENSEMBLE_CHANGED"
        )
    return value


def choose_screen(report):
    """Only predeclared development years may choose one arm, including choosing none."""
    eligible = []
    for arm in R.ARMS:
        item = report["arms"][arm]
        R.require(
            set(item["by_year"]) == {"2021", "2022", "2023"}, "SCREEN_YEARS_CHANGED"
        )
        annual = list(item["by_year"].values())
        if (
            all(x["raw_quality_pass"] and x["sufficient_population"] for x in annual)
            and item["pooled"]["raw_quality_pass"]
            and item["pooled"]["sufficient_population"]
            and item["pooled"]["delta_nll"] < -GATE["tie_tolerance"]
            and sum(x["delta_nll"] < -GATE["tie_tolerance"] for x in annual) >= 2
        ):
            eligible.append(arm)
    if not eligible:
        return None
    best = min(report["arms"][a]["pooled"]["delta_nll"] for a in eligible)
    return next(
        a
        for a in GATE["tie_order"]
        if a in eligible
        and report["arms"][a]["pooled"]["delta_nll"] <= best + GATE["tie_tolerance"]
    )


def select_screen(reg, report):
    chosen = choose_screen(report)
    path = Path(reg["artifact_root"]) / "evaluation/screen/report.json"
    value = {
        "status": "SELECTED" if chosen else "NO_SELECTION",
        "selected_arm": chosen,
        "registration_sha": reg["registration_sha"],
        "screen_report_sha": report["report_sha"],
        "screen_report_file_sha": R.file_sha(path),
        "development_only": True,
        "automatic_adoption": False,
    }
    value["selection_sha"] = identity_sha(value)
    ArtifactStore(reg["artifact_root"]).write_json("selection.json", value)
    return value


def top1(frame):
    f = fields(frame).sort_values(
        ["race_id", "p_raw", "horse_number"], ascending=[True, False, True]
    )
    best = f.groupby("race_id", sort=False).head(1)
    return {
        "correct": int(best.won.sum()),
        "races": len(best),
        "rate": float(best.won.mean()),
        "selection_input": False,
    }


def overall_conclusion(confirm, final, arm):
    previous, current = confirm["arms"][arm], final["arms"][arm]
    R.require(
        set(previous["by_year"]) == {"2024", "2025"}
        and set(current["by_year"]) == {"2026"},
        "OVERALL_YEARS_CHANGED",
    )
    annual = all(
        x["raw_quality_pass"] and x["sufficient_population"]
        for item in (previous, current)
        for x in item["by_year"].values()
    )
    supported = (
        annual
        and previous["pooled"]["improvement_supported"]
        and current["pooled"]["improvement_supported"]
    )
    ni = (
        annual
        and previous["pooled"]["noninferiority_pass"]
        and current["pooled"]["noninferiority_pass"]
    )
    return {
        "status": "RETROSPECTIVE_IMPROVEMENT_SUPPORTED"
        if supported
        else "RETROSPECTIVE_NONINFERIOR"
        if ni
        else "NOT_SUPPORTED",
        "selected_arm": arm,
        "improvement_supported": bool(supported),
        "noninferiority_pass": bool(ni),
        "confirm_improvement_pass": previous["pooled"]["improvement_supported"],
        "final_improvement_pass": current["pooled"]["improvement_supported"],
        "each_confirm_final_year_raw_pass": bool(annual),
        "automatic_adoption": False,
        "unseen_holdout": False,
        "multiplicity_adjusted_for_prior_research": False,
        "prospective_improvement_proven": False,
        "historical_point_in_time_proven": False,
    }


def evaluate_stage(registration_path, stage):
    reg = R.validate_registration(registration_path)
    R.require(reg["evaluation_gate"] == GATE, "GATE_CHANGED")
    spec, arms = R.STAGES[stage], selected_arms(reg, stage)
    stage_path = stage_closure(reg, stage)
    store = ArtifactStore(reg["artifact_root"])
    existing = store.path(f"evaluation/{stage}/report.json")
    if existing.exists():
        return read_report(reg, stage)
    result = {
        "status": "SCORED",
        "stage": stage,
        "registration_sha": reg["registration_sha"],
        "stage_file_sha": R.file_sha(stage_path),
        "gate": GATE,
        "arms": {},
        "fit_audit": [],
        "baseline_audit": [],
        "automatic_adoption": False,
        "historical_revised": True,
        "unseen_holdout": False,
    }
    controls, candidates, by_year = [], {a: [] for a in arms}, {a: {} for a in arms}
    weight_effect = {}
    for year in spec["years"]:
        control, audit = baseline_predictions(reg, year, spec["seeds"])
        result["baseline_audit"].extend(audit)
        controls.append(control)
        annual = {}
        for arm in arms:
            candidate, audit = candidate_predictions(reg, arm, year, spec["seeds"])
            result["fit_audit"].extend(audit)
            by_year[arm][str(year)] = compare(candidate, control, bootstrap=True)
            candidates[arm].append(candidate)
            annual[arm] = candidate
        if stage == "screen":
            weight_effect[str(year)] = compare(
                annual["PW128"], annual["P128"], bootstrap=True
            )
    control = pd.concat(controls, ignore_index=True)
    names = {f"evaluation/{stage}/control-ensemble.parquet": control}
    combined = {}
    for arm in arms:
        combined[arm] = pd.concat(candidates[arm], ignore_index=True)
        result["arms"][arm] = {
            "by_year": by_year[arm],
            "pooled": compare(combined[arm], control, bootstrap=True),
            "top1_candidate": top1(combined[arm]),
            "top1_control": top1(control),
        }
        names[f"evaluation/{stage}/{arm}-ensemble.parquet"] = combined[arm]
    if stage == "screen":
        result["weight_effect_PW128_minus_P128"] = {
            "by_year": weight_effect,
            "pooled": compare(combined["PW128"], combined["P128"], bootstrap=True),
            "selection_input": False,
        }
    if stage == "final":
        previous = read_report(reg, "confirm")
        result["confirm_report_sha"] = previous["report_sha"]
        result["overall_conclusion"] = overall_conclusion(previous, result, arms[0])
    result["ensemble_files"] = {
        name: R.file_sha(store.write_parquet(name, f)) for name, f in names.items()
    }
    R.validate_registration(registration_path)
    result["report_sha"] = identity_sha(result)
    store.write_json(f"evaluation/{stage}/report.json", result)
    return result
