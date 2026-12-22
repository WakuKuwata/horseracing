"""Fixed189 text comparisons versus B50 and matched metadata-only control."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_feature_probe181.evaluate import FIELDS, ensemble, fields
from scripts.jrdb_feature_probe182 import runner as R182
from scripts.jrdb_feature_probe185 import evaluate as E185
from scripts.jrdb_feature_probe185 import runner as R185

from . import runner as R

ALL_ARMS = R.ARMS
CONTROL_DEFINITION = {"native112": 0.5, "P128": 0.5}
BLENDS = {a: {"native112": 0.5, "new_parent": 0.5} for a in R.FIT_ARMS}

GATE = {
    **E185.GATE,
    "primary_reference": "native187_B50_fixed_raw_50pct112_50pctP128",
    "raw_quality_references": ["current_B50", "original_native112"],
    "raw_quality_requires_both": True,
    "hypotheses": list(ALL_ARMS),
    "tie_order": list(R.TEXT_ARMS),
    "metadata_control": "META",
    "text_selection_requires_beating_B50_and_META": True,
    "META_selectable": False,
    "metadata_comparison_adds_raw_quality_ceiling": False,
    "overall_requires_confirm_and_final_vs_B50_and_META": True,
    "confirm_selects_again": False,
    "fit_candidates_are_fixed_parent_substitutions": True,
    "probability_renormalization": False,
    "calibration_fit": False,
}
top1 = E185.top1


def parent_context(reg):
    result = {}
    for name, field, module in (
        ("native112", "baseline", R182),
        ("P128", "blend_parent", R185),
    ):
        meta = reg[field]
        R.require(
            R.file_sha(meta["registration_path"]) == meta["registration_file_sha"],
            "PARENT_REGISTRATION_BYTES_CHANGED",
        )
        old = module.validate_registration(meta["registration_path"])
        R.require(
            old["registration_sha"] == meta["registration_sha"], "PARENT_REGISTRATION_CHANGED"
        )
        result[name] = (old, meta, module)
    return result


def weighted_raw(parts, definition):
    """Blend only complete identical fields, never renormalize race probability mass."""
    R.require(set(parts) == set(definition) and len(parts) >= 2, "BLEND_PARENT_SET_INVALID")
    R.require(
        all(type(x) is float and 0 < x < 1 for x in definition.values())
        and sum(definition.values()) == 1,
        "BLEND_WEIGHTS_INVALID",
    )
    checked = {name: fields(frame) for name, frame in parts.items()}
    first = next(iter(checked.values()))
    R.require(
        all(x[FIELDS].equals(first[FIELDS]) for x in checked.values()), "BLEND_PARENT_FIELDS_DIFFER"
    )
    result = first[FIELDS].copy()
    result["p_raw"] = sum(
        definition[name] * checked[name].p_raw.to_numpy(float) for name in definition
    )
    return fields(result)


def _saved(reg, which, arm, year, seed, contexts, cache, *, replay):
    key_cache = (which, arm, year, seed)
    if key_cache in cache:
        return cache[key_cache]
    old, meta, module = contexts[which]
    job = {"arm": arm, "year": year, "seed": seed}
    key = module.job_id(job)
    path = Path(old["artifact_root"]) / f"completed/{key}.json"
    R.require(R.file_sha(path) == meta["receipts"][key], "PARENT_RECEIPT_CHANGED")
    done = module.completed_job(old, job, replay=replay)
    R.require(done is not None, "PARENT_FIT_MISSING")
    prediction = Path(old["artifact_root"]) / done["output"] / "predictions.parquet"
    value = (
        pd.read_parquet(prediction),
        {
            "job": job,
            "receipt_path": str(path),
            "receipt_file_sha": R.file_sha(path),
            "receipt_sha": done["receipt_sha"],
            "prediction_path": str(prediction),
            "prediction_file_sha": R.file_sha(prediction),
            "registration_sha": old["registration_sha"],
            "native_replay_verified": bool(replay),
        },
    )
    cache[key_cache] = value
    return value


def _new(reg, arm, year, seed, *, replay):
    job = {"arm": arm, "year": year, "seed": seed}
    done = R.completed_job(reg, job, replay=replay)
    R.require(done is not None, "CANDIDATE_FIT_MISSING")
    path = Path(reg["artifact_root"]) / f"completed/{R.job_id(job)}.json"
    prediction = Path(reg["artifact_root"]) / done["output"] / "predictions.parquet"
    return pd.read_parquet(prediction), {
        "job": job,
        "receipt_path": str(path),
        "receipt_file_sha": R.file_sha(path),
        "receipt_sha": done["receipt_sha"],
        "prediction_path": str(prediction),
        "prediction_file_sha": R.file_sha(prediction),
        "registration_sha": reg["registration_sha"],
        "native_replay_verified": bool(replay),
    }


def virtual_prediction(
    reg, arm, year, seed, contexts=None, cache=None, *, create=True, replay=False
):
    R.require(arm in ALL_ARMS or arm == "CONTROL_B50", "BLEND_NOT_REGISTERED")
    R.require(
        type(year) is int
        and 2021 <= year <= 2026
        and type(seed) is int
        and 1 <= seed <= (15 if year == 2026 else 3),
        "VIRTUAL_JOB_NOT_REGISTERED",
    )
    R.require(
        reg["blend_definitions"] == BLENDS and reg["control_definition"] == CONTROL_DEFINITION,
        "BLEND_DEFINITION_CHANGED",
    )
    contexts = parent_context(reg) if contexts is None else contexts
    cache = {} if cache is None else cache
    definition = CONTROL_DEFINITION if arm == "CONTROL_B50" else BLENDS[arm]
    parts, refs = {}, {}
    for name in definition:
        if name == "native112":
            part, audit = _saved(
                reg, "native112", "C112", year, seed, contexts, cache, replay=replay
            )
        elif name == "P128":
            part, audit = _saved(reg, "P128", "P128", year, seed, contexts, cache, replay=replay)
        elif name == "new_parent":
            part, audit = _new(reg, arm, year, seed, replay=replay)
        else:
            R.require(False, "UNEXPECTED_PARENT")
        parts[name], refs[name] = (
            part,
            {k: v for k, v in audit.items() if k != "native_replay_verified"},
        )
    result = weighted_raw(parts, definition)
    directory = f"virtual/{arm}/year={year}/seed={seed}"
    root = Path(reg["artifact_root"]).absolute()
    R.require(not any(p.is_symlink() for p in (root, *root.parents)), "VIRTUAL_ROOT_INVALID")
    bound = {
        "kind": "FIXED_RAW_PREDICTION_BLEND189",
        "job": {"arm": arm, "year": year, "seed": seed},
        "registration_sha": reg["registration_sha"],
        "definition": definition,
        "parents": refs,
        "new_fits": 0,
        "model_artifact_present": False,
        "probability_renormalization": False,
        "calibration_fit": False,
    }
    receipt_path, prediction_path = (
        root / directory / "receipt.json",
        root / directory / "predictions.parquet",
    )
    if not receipt_path.exists():
        R.require(create, "VIRTUAL_PREDICTION_MISSING")
        store = ArtifactStore(root)
        store.write_parquet(directory + "/predictions.parquet", result)
        receipt = {**bound, "prediction_file_sha": R.file_sha(prediction_path)}
        receipt["virtual_sha"] = identity_sha(receipt)
        store.write_json(directory + "/receipt.json", receipt)
    else:
        receipt = R.sealed(R.read(receipt_path), "virtual_sha")
        R.require(
            all(receipt.get(k) == v for k, v in bound.items())
            and receipt["prediction_file_sha"] == R.file_sha(prediction_path)
            and pd.read_parquet(prediction_path).equals(result),
            "VIRTUAL_PREDICTION_CHANGED",
        )
    return result, {
        "job": bound["job"],
        "virtual_sha": receipt["virtual_sha"],
        "receipt_file_sha": R.file_sha(receipt_path),
        "native_replay_verified": bool(replay),
        "new_fits": 0,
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
    chosen = choose_screen(report)
    R.require(
        value.get("selected_arm") == chosen
        and value.get("status") == ("SELECTED" if chosen else "NO_SELECTION"),
        "SCREEN_SELECTION_RULE_CHANGED",
    )
    return value


def selected_arms(reg, stage):
    if stage == "screen":
        return list(ALL_ARMS)
    value = selection(reg)
    R.require(
        value["status"] == "SELECTED" and value["selected_arm"] in R.TEXT_ARMS,
        "SELECTED_ARM_REQUIRED",
    )
    return ["META", value["selected_arm"]]


def stage_closure(reg, stage):
    path = Path(reg["artifact_root"]) / f"stages/{stage}.json"
    value = R.sealed(R.read(path), "stage_sha")
    arms = list(R.FIT_ARMS) if stage == "screen" else selected_arms(reg, stage)
    jobs = R.stage_jobs(reg, stage, arms)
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
    """Strictly read-only validation: missing virtual/report files are never recreated."""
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
    expected = {f"evaluation/{stage}/{a}-ensemble.parquet" for a in arms} | {
        f"evaluation/{stage}/control-ensemble.parquet",
        f"evaluation/{stage}/native112-ensemble.parquet",
    }
    R.require(set(value["ensemble_files"]) == expected, "REPORT_FILES_CHANGED")
    for name, sha in value["ensemble_files"].items():
        R.require(R.file_sha(Path(reg["artifact_root"]) / name) == sha, "ENSEMBLE_CHANGED")
    contexts, cache = parent_context(reg), {}
    for year in R.STAGES[stage]["years"]:
        for seed in range(1, R.STAGES[stage]["seeds"] + 1):
            for arm in ["CONTROL_B50", *arms]:
                virtual_prediction(reg, arm, year, seed, contexts, cache, create=False)
    return value


def compare(candidate, control, native112, *, bootstrap=True):
    result = E185.compare(candidate, control, bootstrap=bootstrap)
    original = E185.compare(candidate, native112, bootstrap=False)
    result["raw_quality_pass_vs_B50"] = result["raw_quality_pass"]
    result["raw_quality_vs_native112"] = original
    result["raw_quality_pass"] = bool(result["raw_quality_pass"] and original["raw_quality_pass"])
    result["improvement_supported"] = bool(
        result["improvement_supported"] and result["raw_quality_pass"]
    )
    result["noninferiority_pass"] = bool(
        result["noninferiority_pass"] and result["raw_quality_pass"]
    )
    if not result["raw_quality_pass"]:
        result["status"] = "RAW_QUALITY_FAILED"
    return result


def compare_metadata(candidate, metadata, primary, *, bootstrap=True):
    """Matched content ablation; do not invent a third calibration ceiling."""
    result = E185.compare(candidate, metadata, bootstrap=bootstrap)
    result["diagnostic_raw_quality_pass_vs_META"] = result["raw_quality_pass"]
    result["raw_quality_pass"] = primary["raw_quality_pass"]
    enough = result["sufficient_population"] and primary["sufficient_population"]
    hi = result["ci_high"]
    valid = bootstrap and enough and hi is not None
    result["improvement_supported"] = bool(
        valid and primary["raw_quality_pass"] and hi < -GATE["numerical_zero_tolerance"]
    )
    result["noninferiority_pass"] = bool(
        valid
        and primary["raw_quality_pass"]
        and hi < GATE["nll_noninferiority_margin"] - GATE["numerical_zero_tolerance"]
    )
    result["status"] = (
        "RAW_QUALITY_FAILED"
        if not primary["raw_quality_pass"]
        else "RETROSPECTIVE_IMPROVEMENT_SUPPORTED"
        if result["improvement_supported"]
        else "RETROSPECTIVE_NONINFERIOR"
        if result["noninferiority_pass"]
        else "NOT_SUPPORTED"
    )
    return result


def overall_conclusion(confirm, final, arm):
    primary = E185.overall_conclusion(confirm, final, arm)
    items = [confirm["arms"][arm]["pooled"], final["arms"][arm]["pooled"]]
    supported = primary["improvement_supported"] and all(
        x["vs_meta"]["improvement_supported"] for x in items
    )
    ni = primary["noninferiority_pass"] and all(x["vs_meta"]["noninferiority_pass"] for x in items)
    return {
        **primary,
        "B50_comparison": primary,
        "status": "RETROSPECTIVE_IMPROVEMENT_SUPPORTED"
        if supported
        else "RETROSPECTIVE_NONINFERIOR"
        if ni
        else "NOT_SUPPORTED",
        "improvement_supported": bool(supported),
        "noninferiority_pass": bool(ni),
        "confirm_improvement_vs_META": items[0]["vs_meta"]["improvement_supported"],
        "final_improvement_vs_META": items[1]["vs_meta"]["improvement_supported"],
        "text_content_increment_supported": bool(supported),
    }


def choose_screen(report):
    eligible = []
    for arm in R.TEXT_ARMS:
        item = report["arms"][arm]
        R.require(set(item["by_year"]) == {"2021", "2022", "2023"}, "SCREEN_YEARS_CHANGED")
        annual = list(item["by_year"].values())
        if (
            all(x["raw_quality_pass"] and x["sufficient_population"] for x in annual)
            and item["pooled"]["raw_quality_pass"]
            and item["pooled"]["sufficient_population"]
            and item["pooled"]["delta_nll"] < -GATE["tie_tolerance"]
            and sum(x["delta_nll"] < -GATE["tie_tolerance"] for x in annual) >= 2
            and item["pooled"]["vs_meta"]["sufficient_population"]
            and item["pooled"]["vs_meta"]["delta_nll"] < -GATE["tie_tolerance"]
            and all(x["vs_meta"]["sufficient_population"] for x in annual)
            and sum(x["vs_meta"]["delta_nll"] < -GATE["tie_tolerance"] for x in annual) >= 2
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


def evaluate_stage(registration_path, stage):
    reg = R.validate_registration(registration_path)
    R.require(
        reg["evaluation_gate"] == GATE
        and reg["blend_definitions"] == BLENDS
        and reg["control_definition"] == CONTROL_DEFINITION,
        "GATE_CHANGED",
    )
    store = ArtifactStore(reg["artifact_root"])
    if store.path(f"evaluation/{stage}/report.json").exists():
        return read_report(reg, stage)
    stage_path, arms = stage_closure(reg, stage), selected_arms(reg, stage)
    contexts, cache = parent_context(reg), {}
    spec = R.STAGES[stage]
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
    controls, native112s = [], []
    candidates, annual = {a: [] for a in arms}, {a: {} for a in arms}
    for year in spec["years"]:
        control_parts, native_parts = [], []
        for seed in range(1, spec["seeds"] + 1):
            part, audit = virtual_prediction(
                reg, "CONTROL_B50", year, seed, contexts, cache, replay=True
            )
            control_parts.append(part)
            result["baseline_audit"].append(audit)
            native_parts.append(
                _saved(reg, "native112", "C112", year, seed, contexts, cache, replay=True)[0]
            )
        control = ensemble(control_parts, list(range(1, spec["seeds"] + 1)))
        native112 = ensemble(native_parts, list(range(1, spec["seeds"] + 1)))
        controls.append(control)
        native112s.append(native112)
        for arm in arms:
            parts = []
            for seed in range(1, spec["seeds"] + 1):
                part, audit = virtual_prediction(reg, arm, year, seed, contexts, cache, replay=True)
                parts.append(part)
                result["fit_audit"].append(audit)
            candidate = ensemble(parts, list(range(1, spec["seeds"] + 1)))
            candidates[arm].append(candidate)
            annual[arm][str(year)] = compare(candidate, control, native112)
        meta = candidates["META"][-1]
        for arm in arms:
            annual[arm][str(year)]["vs_meta"] = compare_metadata(
                candidates[arm][-1], meta, annual[arm][str(year)]
            )
    control, native112 = (
        pd.concat(controls, ignore_index=True),
        pd.concat(native112s, ignore_index=True),
    )
    names = {
        f"evaluation/{stage}/control-ensemble.parquet": control,
        f"evaluation/{stage}/native112-ensemble.parquet": native112,
    }
    meta = pd.concat(candidates["META"], ignore_index=True)
    for arm in arms:
        combined = pd.concat(candidates[arm], ignore_index=True)
        result["arms"][arm] = {
            "by_year": annual[arm],
            "pooled": compare(combined, control, native112),
            "top1_candidate": top1(combined),
            "top1_control": top1(control),
            "recipe_kind": "FIXED_RAW_PARENT_SUBSTITUTION"
            if arm in R.FIT_ARMS
            else "FIXED_RAW_DIVERSITY_BLEND",
        }
        result["arms"][arm]["pooled"]["vs_meta"] = compare_metadata(
            combined, meta, result["arms"][arm]["pooled"]
        )
        result["arms"][arm]["top1_metadata"] = top1(meta)
        names[f"evaluation/{stage}/{arm}-ensemble.parquet"] = combined
    if stage == "final":
        previous = read_report(reg, "confirm")
        result["confirm_report_sha"] = previous["report_sha"]
        result["overall_conclusion"] = overall_conclusion(previous, result, arms[1])
    result["ensemble_files"] = {
        name: R.file_sha(store.write_parquet(name, frame)) for name, frame in names.items()
    }
    R.validate_registration(registration_path)
    result["report_sha"] = identity_sha(result)
    store.write_json(f"evaluation/{stage}/report.json", result)
    return result
