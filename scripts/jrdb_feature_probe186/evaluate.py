"""Eight predeclared patterns; six fitted recipes and two honest virtual blends."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_feature_probe181.evaluate import FIELDS, ensemble, fields
from scripts.jrdb_feature_probe182 import runner as R182
from scripts.jrdb_feature_probe185 import evaluate as E185, runner as R185

from . import runner as R

BLENDS = {
    "B25": {"native112": 0.75, "P128": 0.25},
    "B50": {"native112": 0.5, "P128": 0.5},
}
ALL_ARMS = ("F", "D", "FD", "PF", "L31", "FF1", "B25", "B50")
GATE = {
    **E185.GATE,
    "hypotheses": list(ALL_ARMS),
    "tie_order": ["L31", "FF1", "F", "D", "FD", "PF", "B25", "B50"],
    "confirm_selects_again": False,
    "virtual_blends_refit": False,
}
compare, top1 = E185.compare, E185.top1


def parent_context(reg):
    result = {}
    for name, field, module, arm in (
        ("native112", "baseline", R182, "C112"),
        ("P128", "blend_parent", R185, "P128"),
    ):
        meta = reg[field]
        R.require(
            R.file_sha(meta["registration_path"]) == meta["registration_file_sha"],
            "PARENT_REGISTRATION_BYTES_CHANGED",
        )
        old = module.validate_registration(meta["registration_path"])
        R.require(
            old["registration_sha"] == meta["registration_sha"],
            "PARENT_REGISTRATION_CHANGED",
        )
        result[name] = (old, meta, module, arm)
    return result


def mix_raw(control, parent, definition):
    a, b = fields(control), fields(parent)
    R.require(a[FIELDS].equals(b[FIELDS]), "BLEND_PARENT_FIELDS_DIFFER")
    R.require(
        set(definition) == {"native112", "P128"}
        and sum(definition.values()) == 1
        and all(0 < x < 1 for x in definition.values()),
        "BLEND_WEIGHTS_INVALID",
    )
    result = a[FIELDS].copy()
    result["p_raw"] = (
        definition["native112"] * a.p_raw.to_numpy()
        + definition["P128"] * b.p_raw.to_numpy()
    )
    return fields(result)


def virtual_prediction(reg, arm, year, seed, contexts=None):
    R.require(
        arm in BLENDS and reg["blend_definitions"] == BLENDS, "BLEND_NOT_REGISTERED"
    )
    contexts = parent_context(reg) if contexts is None else contexts
    parts, refs = {}, {}
    for name, (old, meta, module, old_arm) in contexts.items():
        job = {"arm": old_arm, "year": year, "seed": seed}
        key = module.job_id(job)
        receipt_path = Path(old["artifact_root"]) / ("completed/" + key + ".json")
        R.require(
            R.file_sha(receipt_path) == meta["receipts"][key], "PARENT_RECEIPT_CHANGED"
        )
        done = module.completed_job(old, job, replay=False)
        R.require(done is not None, "PARENT_FIT_MISSING")
        path = Path(old["artifact_root"]) / done["output"] / "predictions.parquet"
        parts[name] = pd.read_parquet(path)
        refs[name] = {
            "job": job,
            "receipt_path": str(receipt_path),
            "receipt_file_sha": R.file_sha(receipt_path),
            "receipt_sha": done["receipt_sha"],
            "prediction_file_sha": R.file_sha(path),
            "parent_registration_sha": old["registration_sha"],
        }
    result = mix_raw(parts["native112"], parts["P128"], BLENDS[arm])
    store = ArtifactStore(reg["artifact_root"])
    directory = f"virtual/{arm}/year={year}/seed={seed}"
    bound = {
        "kind": "FIXED_RAW_PREDICTION_BLEND",
        "job": {"arm": arm, "year": year, "seed": seed},
        "registration_sha": reg["registration_sha"],
        "definition": BLENDS[arm],
        "parents": refs,
        "new_fits": 0,
        "model_artifact_present": False,
        "probability_renormalization": False,
        "calibration_fit": False,
    }
    receipt_path = store.path(directory + "/receipt.json")
    prediction_path = store.path(directory + "/predictions.parquet")
    if receipt_path.exists():
        receipt = R.sealed(R.read(receipt_path), "virtual_sha")
        R.require(
            all(receipt.get(k) == v for k, v in bound.items())
            and receipt["prediction_file_sha"] == R.file_sha(prediction_path)
            and pd.read_parquet(prediction_path).equals(result),
            "VIRTUAL_PREDICTION_CHANGED",
        )
    else:
        store.write_parquet(directory + "/predictions.parquet", result)
        receipt = {**bound, "prediction_file_sha": R.file_sha(prediction_path)}
        receipt["virtual_sha"] = identity_sha(receipt)
        store.write_json(directory + "/receipt.json", receipt)
    return result, {
        "job": bound["job"],
        "virtual_sha": receipt["virtual_sha"],
        "new_fits": 0,
        "receipt_file_sha": R.file_sha(receipt_path),
    }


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
        return list(ALL_ARMS)
    selected = selection(reg)
    R.require(
        selected["status"] == "SELECTED" and selected["selected_arm"] in ALL_ARMS,
        "SELECTED_ARM_REQUIRED",
    )
    return [selected["selected_arm"]]


def virtual_stage(registration_path, stage):
    reg = R.validate_registration(registration_path)
    arm = selected_arms(reg, stage)[0]
    R.require(stage in ("confirm", "final") and arm in BLENDS, "VIRTUAL_STAGE_INVALID")
    previous = "screen" if stage == "confirm" else "confirm"
    read_report(reg, previous)
    contexts, receipts = parent_context(reg), []
    for year in R.STAGES[stage]["years"]:
        for seed in range(1, R.STAGES[stage]["seeds"] + 1):
            _, audit = virtual_prediction(reg, arm, year, seed, contexts)
            receipts.append(audit["virtual_sha"])
    choice = selection(reg)
    report = {
        "status": "VIRTUAL_STAGE_COMPLETE",
        "stage": stage,
        "registration_sha": reg["registration_sha"],
        "selected_arm": arm,
        "selection_file_sha": R.file_sha(Path(reg["artifact_root"]) / "selection.json"),
        "selection_sha": choice["selection_sha"],
        "jobs": 0,
        "virtual_jobs": len(receipts),
        "receipts": receipts,
        "new_fits": 0,
    }
    report["stage_sha"] = identity_sha(report)
    store = ArtifactStore(reg["artifact_root"])
    store.write_json(f"stages/{stage}.json", report)
    return {**report, "budget": R.budget(store, reg)}


def stage_closure(reg, stage):
    path = Path(reg["artifact_root"]) / f"stages/{stage}.json"
    report = R.sealed(R.read(path), "stage_sha")
    arms = selected_arms(reg, stage)
    R.require(
        report["stage"] == stage
        and report["registration_sha"] == reg["registration_sha"],
        "STAGE_CONTEXT_CHANGED",
    )
    if stage != "screen" and arms[0] in BLENDS:
        expected = len(R.STAGES[stage]["years"]) * R.STAGES[stage]["seeds"]
        R.require(
            report["status"] == "VIRTUAL_STAGE_COMPLETE"
            and report["jobs"] == 0
            and report["virtual_jobs"] == expected
            and report["selected_arm"] == arms[0]
            and report["selection_sha"] == selection(reg)["selection_sha"]
            and report["selection_file_sha"]
            == R.file_sha(Path(reg["artifact_root"]) / "selection.json"),
            "VIRTUAL_STAGE_CHANGED",
        )
        contexts, receipts = parent_context(reg), []
        for year in R.STAGES[stage]["years"]:
            for seed in range(1, R.STAGES[stage]["seeds"] + 1):
                _, audit = virtual_prediction(reg, arms[0], year, seed, contexts)
                receipts.append(audit["virtual_sha"])
    else:
        jobs = R.stage_jobs(
            reg, stage, arms=list(R.ARMS) if stage == "screen" else arms
        )
        R.require(
            report["status"] == "STAGE_COMPLETE" and report["jobs"] == len(jobs),
            "STAGE_JOBS_CHANGED",
        )
        receipts = []
        for job in jobs:
            done = R.completed_job(reg, job, replay=False)
            R.require(done is not None, "FIT_MISSING")
            receipts.append(done["receipt_sha"])
    R.require(report["receipts"] == receipts, "STAGE_RECEIPTS_CHANGED")
    return path


def read_report(reg, stage):
    path = Path(reg["artifact_root"]) / f"evaluation/{stage}/report.json"
    value = R.sealed(R.read(path), "report_sha")
    R.require(
        value["registration_sha"] == reg["registration_sha"]
        and value["gate"] == GATE
        and value["stage_file_sha"] == R.file_sha(stage_closure(reg, stage)),
        "REPORT_CHANGED",
    )
    expected = {
        f"evaluation/{stage}/{a}-ensemble.parquet" for a in selected_arms(reg, stage)
    }
    expected.add(f"evaluation/{stage}/control-ensemble.parquet")
    R.require(set(value["ensemble_files"]) == expected, "REPORT_FILES_CHANGED")
    for name, sha in value["ensemble_files"].items():
        R.require(
            R.file_sha(Path(reg["artifact_root"]) / name) == sha, "ENSEMBLE_CHANGED"
        )
    return value


def choose_screen(report):
    eligible = []
    for arm in ALL_ARMS:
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


def candidate_predictions(reg, arm, year, seeds, contexts):
    parts, audits = [], []
    for seed in range(1, seeds + 1):
        if arm in BLENDS:
            part, audit = virtual_prediction(reg, arm, year, seed, contexts)
        else:
            job = {"arm": arm, "year": year, "seed": seed}
            done = R.completed_job(reg, job, replay=True)
            R.require(done is not None, "CANDIDATE_FIT_MISSING")
            part = pd.read_parquet(
                Path(reg["artifact_root"]) / done["output"] / "predictions.parquet"
            )
            audit = {
                "job": job,
                "receipt_sha": done["receipt_sha"],
                "native_replay_verified": True,
            }
        parts.append(part)
        audits.append(audit)
    return ensemble(parts, list(range(1, seeds + 1))), audits


def evaluate_stage(registration_path, stage):
    reg = R.validate_registration(registration_path)
    R.require(
        reg["evaluation_gate"] == GATE and reg["blend_definitions"] == BLENDS,
        "GATE_CHANGED",
    )
    store = ArtifactStore(reg["artifact_root"])
    if store.path(f"evaluation/{stage}/report.json").exists():
        return read_report(reg, stage)
    stage_path = stage_closure(reg, stage)
    spec, arms, contexts = (
        R.STAGES[stage],
        selected_arms(reg, stage),
        parent_context(reg),
    )
    result = {
        "status": "SCORED",
        "stage": stage,
        "registration_sha": reg["registration_sha"],
        "stage_file_sha": R.file_sha(stage_path),
        "gate": GATE,
        "arms": {},
        "fit_audit": [],
        "baseline_audit": [],
        "historical_revised": True,
        "unseen_holdout": False,
        "automatic_adoption": False,
    }
    controls, candidates, by_year = [], {a: [] for a in arms}, {a: {} for a in arms}
    for year in spec["years"]:
        control, audit = E185.baseline_predictions(reg, year, spec["seeds"])
        result["baseline_audit"].extend(audit)
        controls.append(control)
        # Parent128 is replayed once per year before virtual blends read its immutable outputs.
        if any(a in BLENDS for a in arms):
            old185 = contexts["P128"][0]
            _, audit = E185.candidate_predictions(old185, "P128", year, spec["seeds"])
            result["baseline_audit"].extend(audit)
        for arm in arms:
            candidate, audit = candidate_predictions(
                reg, arm, year, spec["seeds"], contexts
            )
            result["fit_audit"].extend(audit)
            candidates[arm].append(candidate)
            by_year[arm][str(year)] = compare(candidate, control, bootstrap=True)
    control = pd.concat(controls, ignore_index=True)
    names = {f"evaluation/{stage}/control-ensemble.parquet": control}
    for arm in arms:
        combined = pd.concat(candidates[arm], ignore_index=True)
        result["arms"][arm] = {
            "by_year": by_year[arm],
            "pooled": compare(combined, control, bootstrap=True),
            "top1_candidate": top1(combined),
            "top1_control": top1(control),
            "recipe_kind": "FIXED_RAW_BLEND" if arm in BLENDS else "FITTED_LGBM",
        }
        names[f"evaluation/{stage}/{arm}-ensemble.parquet"] = combined
    if stage == "final":
        previous = read_report(reg, "confirm")
        result["confirm_report_sha"] = previous["report_sha"]
        result["overall_conclusion"] = E185.overall_conclusion(
            previous, result, arms[0]
        )
    result["ensemble_files"] = {
        name: R.file_sha(store.write_parquet(name, f)) for name, f in names.items()
    }
    R.validate_registration(registration_path)
    result["report_sha"] = identity_sha(result)
    store.write_json(f"evaluation/{stage}/report.json", result)
    return result
