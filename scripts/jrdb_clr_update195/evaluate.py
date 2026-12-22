"""Fixed-old112 comparisons; selection reads early outcomes only."""
from __future__ import annotations

import copy
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_race_probe190 import objective as O
from scripts.jrdb_refresh193 import evaluate as scoring

CONFIGS = ("FULL_STD", "Y7_STD", "FULL_SMALL", "Y7_SMALL")
FIELDS, KEYS = scoring.FIELDS, scoring.KEYS
GATE = copy.deepcopy(scoring.GATE)
GATE.update(
    primary_comparisons={name: "FROZEN_CLR" for name in CONFIGS},
    raw_secondary_references={name: "FROZEN_112" for name in CONFIGS},
    primary_inferential_stage="h2",
    early_results="selection_only_historically_seen",
)
BLENDS = {name: {"frozen112": 0.5, "conditional_parent": 0.5} for name in CONFIGS}
CONTROL_DEFINITION = {"frozen112": 0.5, "frozen_year_start_CLR": 0.5}
SELECTION_POLICY = {
    "version": "jrdb195-early-two-fold-fixed-old112-v1",
    "folds": ["h1_2025", "h1_2026"],
    "configs": list(CONFIGS),
    "fallback": "FULL_STD",
    "tie_order": list(CONFIGS),
    "tie_tolerance": 1e-12,
    "eligibility": "both folds and pooled dual raw pass; both folds and pooled deltaNLL < -1e-12",
    "objective": "minimum pooled winnerNLL of eligible fixed-old112 half blends",
    "h2_or_latest_results_read_for_selection": False,
}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def selection_from_report(report):
    require(report.get("stage") == "early", "EARLY_REPORT_REQUIRED")
    require(report.get("selection_policy") == SELECTION_POLICY, "SELECTION_POLICY_CHANGED")
    require(set(report["by_fold"]) == set(SELECTION_POLICY["folds"]), "EARLY_FOLD_SET_CHANGED")
    eligibility, scores = {}, {}
    for config in CONFIGS:
        pooled = report["comparisons"][config]
        parts = [report["by_fold"][f]["comparisons"][config] for f in SELECTION_POLICY["folds"]]
        require(all(q["coverage"] == 1 and q["sufficient_population"] for q in [pooled, *parts]),
                "SELECTION_FIELD_OR_POPULATION_INVALID")
        scores[config] = float(pooled["candidate"]["winner_nll"])
        require(np.isfinite(scores[config]), "SELECTION_SCORE_INVALID")
        if config == "FULL_STD":
            require(all(q["raw_quality"]["primary_reference"]["pass"] for q in parts),
                    "EARLY_CONTROL_INVALID")
            require(all(abs(q["delta_nll"]) <= 1e-12 for q in parts),
                    "EARLY_STANDARD_NOT_NEGATIVE_CONTROL")
            eligibility[config] = True
        else:
            eligibility[config] = all(q["raw_quality_pass"] and q["delta_nll"] < -1e-12
                                      for q in [pooled, *parts])
    # FULL_STD is a conservative fallback, not an improvement claim.
    best = min(scores[c] for c in CONFIGS if eligibility[c])
    chosen = next(c for c in CONFIGS if eligibility[c] and scores[c] <= best + 1e-12)
    return {
        "selected_config": chosen, "eligibility": eligibility, "scores": scores,
        "reason": "CONSERVATIVE_FULL_STD_FALLBACK" if chosen == "FULL_STD" else "EARLY_ELIGIBLE_MINIMUM_NLL",
        "selection_policy": SELECTION_POLICY,
    }


def _target(rows, fold, reg):
    window = reg["folds"][fold]
    dates = pd.to_datetime(rows.race_date)
    return rows.loc[dates.between(window["target_start"], window["target_end"])].sort_values(
        ["race_id", "horse_number"]
    ).reset_index(drop=True)


def _saved_predictions(reg, fold, kind, target, seeds, cache):
    from . import runner as R
    descriptors = reg["saved_parents"][fold][kind]
    require([x["seed"] for x in descriptors[:len(seeds)]] == seeds, "SAVED_SEED_ORDER_INVALID")
    parts, evidence = [], []
    for item in descriptors[:len(seeds)]:
        for name in ("registration", "manifest", "model", "receipt"):
            require(R.file_sha(item[name + "_path"]) == item[name + "_file_sha"], "SAVED_PARENT_BYTES_CHANGED")
        manifest = R.sealed(R.read(item["manifest_path"]), "manifest_sha")
        require(manifest["training_cutoff"] == item["training_cutoff"], "SAVED_CUTOFF_CHANGED")
        require(manifest["actual_iterations"] == manifest["rounds"] == 300, "SAVED_ROUNDS_CHANGED")
        key = (fold, item["model_file_sha"], item["manifest_file_sha"])
        if key not in cache:
            booster = lgb.Booster(model_file=item["model_path"])
            require(booster.feature_name() == manifest["features"] and booster.current_iteration() == 300,
                    "SAVED_NATIVE_SCHEMA_CHANGED")
            values = booster.predict(design_matrix(target, manifest), raw_score=(kind != "112"), num_threads=1)
            if kind != "112":
                values = O.probabilities(values, O.sizes_from_ids(target.race_id.to_numpy()))
            cache[key] = values
        part = target[FIELDS].copy()
        part["p_raw"], part["seed"] = cache[key], item["seed"]
        parts.append(part)
        evidence.append({**item, "native_target_replay": True, "fits": 0})
    return scoring.ensemble(parts, seeds), evidence


def _new_predictions(reg, config, fold, seeds):
    from . import runner as R
    parts, evidence = [], []
    for seed in seeds:
        job = {"config": config, "fold": fold, "seed": seed}
        done = R.completed_job(reg, job, replay=False)
        require(done is not None, "CONFIG_FIT_NOT_COMPLETED")
        path = Path(reg["artifact_root"]) / done["output"] / "predictions.parquet"
        parts.append(pd.read_parquet(path))
        evidence.append({"job": job, "receipt_sha": done["receipt_sha"],
                         "prediction_path": str(path), "prediction_file_sha": R.file_sha(path)})
    return scoring.ensemble(parts, seeds), evidence


def _score(outputs, configs, inferential):
    return {c: scoring.compare(outputs[c], outputs["FROZEN_CLR"], outputs["FROZEN_112"],
                               inferential=inferential, primary=True) for c in configs}


def read_report(reg, stage):
    from . import runner as R
    require(stage in R.STAGES, "EVALUATION_STAGE_INVALID")
    root = Path(reg["artifact_root"])
    path = root / f"evaluation/{stage}/report.json"
    report = R.sealed(R.read(path), "report_sha")
    require(report["status"] == "SCORED" and report["stage"] == stage
            and report["registration_sha"] == reg["registration_sha"]
            and report["gate"] == GATE and report["selection_policy"] == SELECTION_POLICY,
            "EVALUATION_REPORT_CONTRACT_CHANGED")
    closure_path = root / f"stages/{stage}.json"
    require(R.file_sha(closure_path) == report["stage_file_sha"], "EVALUATED_STAGE_CLOSURE_CHANGED")
    closure = R.sealed(R.read(closure_path), "stage_sha")
    selected = None if stage == "early" else R.load_selection(reg)
    expected_binding = {} if selected is None else {
        "path": str(root / "selection.json"), "file_sha": R.file_sha(root / "selection.json"),
        "selection_sha": selected["selection_sha"], "selected_config": selected["selected_config"]}
    jobs = R.stage_jobs(reg, stage, selected)
    expected_receipts = [R.completed_job(reg, job, replay=False)["receipt_sha"] for job in jobs]
    require(closure["status"] == "STAGE_COMPLETE" and closure["stage"] == stage
            and closure["registration_sha"] == reg["registration_sha"]
            and closure["jobs"] == len(jobs) and closure["receipts"] == expected_receipts
            and closure["selection_binding"] == expected_binding
            and report["selection_binding"] == expected_binding,
            "EVALUATED_STAGE_OR_SELECTION_CHANGED")
    configs = list(CONFIGS) if stage != "latest" else list(dict.fromkeys(["FULL_STD", selected["selected_config"]]))
    folds = list(reg["stages"][stage]["folds"])
    require(set(report["by_fold"]) == set(folds) and set(report["comparisons"]) == set(configs),
            "REPORT_FOLD_OR_CONFIG_SET_CHANGED")
    names = ["FROZEN_112", "FROZEN_CLR", *configs]
    if stage == "h2":
        names += ["FROZEN_112_15", "FROZEN_CLR_15"]
    expected_files = {f"evaluation/{stage}/{fold}/{name}-ensemble.parquet" for fold in folds for name in names}
    require(set(report["ensemble_files"]) == expected_files, "REPORT_ENSEMBLE_SET_CHANGED")
    pooled_parts = {}
    for relative, digest in report["ensemble_files"].items():
        require(R.file_sha(root / relative) == digest, "EVALUATION_VECTOR_CHANGED")
    for fold in folds:
        outputs = {name: scoring.fields(pd.read_parquet(root / f"evaluation/{stage}/{fold}/{name}-ensemble.parquet"))
                   for name in names}
        base_fields = outputs["FROZEN_CLR"][FIELDS]
        window = reg["folds"][fold]
        for name, frame in outputs.items():
            require(frame[FIELDS].equals(base_fields)
                    and frame.race_date.between(window["target_start"], window["target_end"]).all(),
                    "REPORT_PAIRED_FIELD_OR_DATE_CHANGED")
            if not name.endswith("_15"):
                pooled_parts.setdefault(name, []).append(frame)
        expected_summaries = {name: {**scoring.summary(frame)[0], "top1": scoring.top1(frame)}
                              for name, frame in outputs.items()}
        expected_comparisons = _score(outputs, configs, stage == "h2")
        expected_factor = {c: scoring.compare(outputs[c], outputs["FULL_STD"], outputs["FROZEN_112"],
                                             inferential=False, primary=False) for c in configs}
        part = report["by_fold"][fold]
        require(identity_sha(part["summaries"]) == identity_sha(expected_summaries)
                and identity_sha(part["comparisons"]) == identity_sha(expected_comparisons)
                and identity_sha(part["factor_diagnostics_vs_updated_standard"]) == identity_sha(expected_factor)
                and part["seeds"] == reg["stages"][stage]["seeds"],
                "REPORT_METRIC_OR_GATE_CHANGED")
        if stage == "early":
            require(np.max(np.abs(outputs["FULL_STD"].p_raw.to_numpy()-outputs["FROZEN_CLR"].p_raw.to_numpy())) <= 1e-12,
                    "EARLY_SAVED_STANDARD_NEGATIVE_CONTROL_FAILED")
    pooled = {name: scoring.fields(pd.concat(parts, ignore_index=True)) for name, parts in pooled_parts.items()}
    expected_comparisons = _score(pooled, configs, stage == "h2") if stage == "early" else report["by_fold"][folds[0]]["comparisons"]
    require(identity_sha(report["comparisons"]) == identity_sha(expected_comparisons)
            and report["overall_conclusion"] == _conclusion(stage, selected, expected_comparisons)
            and report["latest_input_and_score_provisional"] is (stage == "latest")
            and report["automatic_adoption"] is False and report["unseen_holdout"] is False,
            "REPORT_CONCLUSION_CHANGED")
    return report


def _conclusion(stage, selected, comparisons):
    return {
        "status": "EARLY_SELECTION_INPUT_ONLY" if stage == "early" else "LATEST_PROVISIONAL_DESCRIPTIVE_ONLY" if stage == "latest" else "H2_FAMILY4_EVALUATED",
        "selected_config": None if selected is None else selected["selected_config"],
        "by_comparison": {c: {k: q[k] for k in ("status", "raw_quality_pass", "noninferiority_pass", "improvement_supported")} for c, q in comparisons.items()},
        "automatic_adoption": False,
    }


def evaluate_stage(registration_path, stage):
    from . import runner as R
    reg = R.validate_registration(registration_path)
    require(stage in R.STAGES, "EVALUATION_STAGE_INVALID")
    root = Path(reg["artifact_root"])
    store = ArtifactStore(root)
    closure_path = root / f"stages/{stage}.json"
    closure = R.sealed(R.read(closure_path), "stage_sha")
    jobs = R.stage_jobs(reg, stage)
    receipts = [R.completed_job(reg, j, replay=False)["receipt_sha"] for j in jobs]
    require(closure["registration_sha"] == reg["registration_sha"]
            and closure["receipts"] == receipts and closure["jobs"] == len(jobs),
            "EVALUATED_STAGE_NOT_COMPLETE")
    if (root / f"evaluation/{stage}/report.json").exists():
        return read_report(reg, stage)
    selected = None if stage == "early" else R.load_selection(reg)
    configs = list(CONFIGS) if stage != "latest" else list(dict.fromkeys(["FULL_STD", selected["selected_config"]]))
    rows = R.load_rows(reg)
    by_fold, ensemble_files, native_audit, new_audit, pooled_parts = {}, {}, [], [], {}
    cache = {}
    for fold in reg["stages"][stage]["folds"]:
        target = _target(rows, fold, reg)
        seeds = list(range(1, reg["stages"][stage]["seeds"] + 1))
        b, ba = _saved_predictions(reg, fold, "112", target, seeds, cache)
        control, ca = _saved_predictions(reg, fold, "business_clr", target, seeds, cache)
        std, sa = _saved_predictions(reg, fold, "standard_clr", target, seeds, cache)
        outputs = {"FROZEN_112": b, "FROZEN_CLR": scoring.mix(b, control), "FULL_STD": scoring.mix(b, std)}
        native_audit.extend([*ba, *ca, *sa])
        for config in configs:
            if config == "FULL_STD":
                continue
            parent, audit = _new_predictions(reg, config, fold, seeds)
            outputs[config] = scoring.mix(b, parent)
            new_audit.extend(audit)
        if stage == "early":
            require(np.max(np.abs(outputs["FULL_STD"].p_raw.to_numpy()-outputs["FROZEN_CLR"].p_raw.to_numpy())) <= 1e-12,
                    "EARLY_SAVED_STANDARD_NEGATIVE_CONTROL_FAILED")
        if stage == "h2":
            fullseeds = list(range(1, 16))
            fullb, auditb = _saved_predictions(reg, fold, "112", target, fullseeds, cache)
            fullc, auditc = _saved_predictions(reg, fold, "business_clr", target, fullseeds, cache)
            outputs["FROZEN_112_15"] = fullb
            outputs["FROZEN_CLR_15"] = scoring.mix(fullb, fullc)
            native_audit.extend([*auditb, *auditc])
        for name, frame in outputs.items():
            relative = f"evaluation/{stage}/{fold}/{name}-ensemble.parquet"
            store.write_parquet(relative, frame)
            ensemble_files[relative] = R.file_sha(root / relative)
            if not name.endswith("_15"):
                pooled_parts.setdefault(name, []).append(frame)
        comparison = _score(outputs, configs, stage == "h2")
        summaries = {name: {**scoring.summary(frame)[0], "top1": scoring.top1(frame)} for name, frame in outputs.items()}
        by_fold[fold] = {"summaries": summaries, "comparisons": comparison,
                         "factor_diagnostics_vs_updated_standard": {
                             c: scoring.compare(outputs[c], outputs["FULL_STD"], b, inferential=False, primary=False)
                             for c in configs}, "seeds": len(seeds)}
    pooled = {name: scoring.fields(pd.concat(parts, ignore_index=True)) for name, parts in pooled_parts.items()}
    comparisons = _score(pooled, configs, stage == "h2") if stage == "early" else by_fold[reg["stages"][stage]["folds"][0]]["comparisons"]
    selection_binding = {} if selected is None else {
        "path": str(root / "selection.json"), "file_sha": R.file_sha(root / "selection.json"),
        "selection_sha": selected["selection_sha"], "selected_config": selected["selected_config"]}
    report = {
        "status": "SCORED", "registration_sha": reg["registration_sha"], "stage": stage,
        "stage_file_sha": R.file_sha(closure_path), "gate": GATE, "selection_policy": SELECTION_POLICY,
        "selection_binding": selection_binding, "by_fold": by_fold, "comparisons": comparisons,
        "native_parent_audit": native_audit, "new_fit_audit": new_audit, "ensemble_files": ensemble_files,
        "historical_revised": True, "unseen_holdout": False, "automatic_adoption": False,
        "latest_input_and_score_provisional": stage == "latest",
        "overall_conclusion": _conclusion(stage, selected, comparisons),
    }
    report["report_sha"] = identity_sha(report)
    store.write_json(f"evaluation/{stage}/report.json", report)
    return read_report(reg, stage)


def select_config(registration_path):
    from . import runner as R
    reg = R.validate_registration(registration_path)
    report = read_report(reg, "early")
    decision = selection_from_report(report)
    root = Path(reg["artifact_root"])
    document = {
        "status": "SELECTED", "registration_sha": reg["registration_sha"], **decision,
        "early_report_file_shas": {"early": R.file_sha(root / "evaluation/early/report.json")},
        "early_report_shas": {"early": report["report_sha"]},
    }
    document["selection_sha"] = identity_sha(document)
    path = root / "selection.json"
    if path.exists():
        require(R.read(path) == document, "SELECTION_REWRITE_REFUSED")
    else:
        ArtifactStore(root).write_json("selection.json", document)
    return R.load_selection(reg)
