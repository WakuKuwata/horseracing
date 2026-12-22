"""Matched15-seed, fixed112 half blends; posthoc nominal intervals are descriptive."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from scripts.jrdb_refresh193 import evaluate as S

from . import common as C

NAMES = ("FROZEN_112", "FROZEN_CLR", "FULL_SMALL")
FIELDS = S.FIELDS


def summarize(frame):
    return {**S.summary(frame)[0], "top1": S.top1(frame)}


def comparison(candidate, control, old112, *, inferential):
    a, b = S.fields(candidate), S.fields(control)
    C.require(a[FIELDS].equals(b[FIELDS]), "PAIRED_FIELDS_DIFFER")
    ca, la = S.summary(a)
    cb, lb = S.summary(b)
    qualities = {"primary_reference": S.raw_quality(a, b),
                 "secondary_reference": S.raw_quality(a, old112)}
    passed = all(x["pass"] for x in qualities.values())
    enough = ca["n_races"] >= C.GATE["minimum_races"] and ca["n_days"] >= C.GATE["minimum_days"]
    q = {"candidate": ca, "control": cb, "delta_nll": ca["winner_nll"]-cb["winner_nll"],
         "candidate_top1": S.top1(a), "control_top1": S.top1(b),
         "raw_quality": qualities, "raw_quality_pass": passed, "coverage": 1.0,
         "sufficient_population": bool(enough), "nominal_99_ci": None,
         "sensitivity_9975_ci": None, "noninferiority_pass": None,
         "nominal_improvement_supported": None, "posthoc_followup": True,
         "independent_confirmatory_claim": False, "prior_research_multiplicity_adjusted": False,
         "status": "POINT_ONLY" if enough else "INSUFFICIENT_STATISTICAL_POPULATION"}
    if not inferential or not enough:
        return q
    C.require(la[["race_id", "race_date"]].equals(lb[["race_id", "race_date"]]),
              "PAIRED_RACES_DIFFER")
    diff = la.assign(difference=la.nll.to_numpy()-lb.nll.to_numpy())
    diff["day"] = diff.race_date.dt.date.astype(str)
    daily = diff.groupby("day").difference.agg(["sum", "size"]).sort_index()
    for key, confidence in (("nominal_99_ci", 0.99), ("sensitivity_9975_ci", 0.9975)):
        ci = race_block_ratio_bootstrap_ci_v1(
            daily["sum"].to_numpy(), daily["size"].to_numpy(), list(daily.index),
            b=C.GATE["bootstrap_replicates"], seed=C.GATE["bootstrap_seed"],
            alpha=round(1-confidence, 10)).row(0)
        q[key] = {"ci_low": float(ci.ci_low), "ci_high": float(ci.ci_high),
                  "confidence": confidence, "bootstrap_replicates": C.GATE["bootstrap_replicates"],
                  "bootstrap_seed": C.GATE["bootstrap_seed"], "bootstrap_unit": "paired_race_day",
                  "prior_research_multiplicity_adjusted": False}
    upper = q["nominal_99_ci"]["ci_high"]
    q["noninferiority_pass"] = bool(passed and upper < C.GATE["noninferiority_margin"]-C.GATE["zero_tolerance"])
    q["nominal_improvement_supported"] = bool(passed and upper < -C.GATE["zero_tolerance"])
    q["status"] = "POSTHOC_NOMINAL_IMPROVEMENT" if q["nominal_improvement_supported"] else "POSTHOC_NONINFERIOR" if q["noninferiority_pass"] else "POSTHOC_NOT_SUPPORTED"
    return q


def _saved(reg, stage, role, target):
    parts, audit = [], []
    for item in reg["fixed_parents"][stage][role]:
        for key in ("registration", "manifest", "receipt", "model"):
            C.require(C.sha(item[key+"_path"]) == item[key+"_file_sha"], "SAVED_PARENT_BYTES_CHANGED")
        m = C.sealed(C.read(item["manifest_path"]), "manifest_sha")
        C.require(m["training_cutoff"] == "2025-12-31" and m["actual_iterations"] == m["rounds"] == 300,
                  "SAVED_PARENT_PROFILE_CHANGED")
        booster = lgb.Booster(model_file=item["model_path"])
        C.require(booster.feature_name() == m["features"] and booster.current_iteration() == 300,
                  "SAVED_NATIVE_SCHEMA_CHANGED")
        p = booster.predict(C.design_matrix(target, m), raw_score=role != "112", num_threads=1)
        if role != "112":
            p = C.O.probabilities(p, C.O.sizes_from_ids(target.race_id.to_numpy()))
        frame = target[FIELDS].copy()
        frame["p_raw"], frame["seed"] = p, item["seed"]
        parts.append(frame)
        audit.append({**item, "native_target_replay": True, "new_fits": 0})
    return S.ensemble(parts, list(range(1, 16))), audit


def _small(reg, stage, target):
    from . import runner as R
    parts, audit = [], []
    for job in C.all_jobs(reg, stage):
        reused = stage == "h2_2026" and job["seed"] <= 3
        if reused:
            item = reg["reused_small"][job["seed"]-1]
            C.require(item["job"] == job, "REUSED_JOB_CHANGED")
            ref = item["predictions"]
            path, digest = ref["path"], ref["file_sha"]
            binding = {"foreign_reused": True, "source": item}
        else:
            done = R.completed_job(reg, job, replay=False)
            C.require(done is not None, "NEW_FIT_INCOMPLETE")
            relative = done["output"] + "/predictions.parquet"
            path, digest = C.TRAIN / relative, done["files"][relative]
            binding = {"foreign_reused": False, "receipt_sha": done["receipt_sha"]}
        C.require(C.sha(path) == digest, "SMALL_PREDICTION_BYTES_CHANGED")
        f = pd.read_parquet(path)
        C.require(f.seed.eq(job["seed"]).all() and S.fields(f)[FIELDS].equals(S.fields(target.assign(p_raw=0.1))[FIELDS]),
                  "SMALL_TARGET_FIELDS_DIFFER")
        C.require(np.allclose(f.groupby("race_id").p_raw.sum(), 1, rtol=0, atol=1e-12),
                  "CONDITIONAL_RACE_MASS_CHANGED")
        parts.append(f)
        audit.append({"job": job, **binding, "prediction_path": str(path), "prediction_file_sha": digest})
    return S.ensemble(parts, list(range(1, 16))), audit


def _verify_control_replay(reg, stage, outputs):
    ref = reg["guard"]
    C.require(C.sha(ref["path"]) == ref["file_sha"], "CONTROL_GUARD_CHANGED")
    guard = C.sealed(C.read(ref["path"]), "guard_sha")
    folder = "h2/h2_2026" if stage == "h2_2026" else "latest/latest"
    for name in ("FROZEN_112", "FROZEN_CLR"):
        oldname = name+"_15" if stage == "h2_2026" else name
        path = C.ROOT / f"artifacts/jrdb-clr-update195/training/evaluation/{folder}/{oldname}-ensemble.parquet"
        C.require(C.sha(path) == guard["protected_files"].get(str(path)), "CONTROL_SOURCE_BYTES_CHANGED")
        saved = S.fields(pd.read_parquet(path))
        actual = S.fields(outputs[name])
        C.require(saved[FIELDS].equals(actual[FIELDS])
                  and np.max(np.abs(saved.p_raw.to_numpy()-actual.p_raw.to_numpy())) <= 1e-12,
                  "SAME_INPUT_CURRENT15_NEGATIVE_CONTROL_FAILED")


def conclusion(q):
    return {k: q[k] for k in ("status", "raw_quality_pass", "noninferiority_pass",
                               "nominal_improvement_supported", "posthoc_followup",
                               "independent_confirmatory_claim")}


def verify_stage(reg, stage, closure):
    from . import runner as R
    done = [R.completed_job(reg, j, replay=False) for j in C.new_jobs(reg, stage)]
    C.require(all(x is not None for x in done), "STAGE_FIT_INCOMPLETE")
    C.require(closure["status"] == "STAGE_COMPLETE" and closure["stage"] == stage
              and closure["registration_sha"] == reg["registration_sha"]
              and closure["jobs"] == len(done)
              and closure["receipts"] == [x["receipt_sha"] for x in done]
              and closure["logical_parent_jobs"] == 15
              and closure["foreign_reused_jobs"] == (3 if stage == "h2_2026" else 0),
              "EVALUATED_STAGE_CLOSURE_CHANGED")


def read_report(reg, stage):
    C.require(stage in C.STAGES, "STAGE_INVALID")
    path = C.TRAIN / f"evaluation/{stage}/report.json"
    r = C.sealed(C.read(path), "report_sha")
    C.require(r["status"] == "SCORED" and r["stage"] == stage
              and r["registration_sha"] == reg["registration_sha"]
              and r["comparison_profile"] == C.COMPARISON_PROFILE
              and r["evaluation_gate"] == C.GATE and r["automatic_adoption"] is False
              and r["posthoc_followup"] is True and r["unseen_holdout"] is False,
              "REPORT_CONTRACT_CHANGED")
    cp = C.TRAIN / f"stages/{stage}.json"
    closure = C.sealed(C.read(cp), "stage_sha")
    verify_stage(reg, stage, closure)
    C.require(C.sha(cp) == r["stage_file_sha"] and closure["registration_sha"] == reg["registration_sha"]
              and closure["status"] == "STAGE_COMPLETE" and closure["jobs"] == len(C.new_jobs(reg, stage)),
              "REPORT_STAGE_CHANGED")
    expected = {f"evaluation/{stage}/{name}-ensemble.parquet" for name in NAMES}
    C.require(set(r["ensembles"]) == expected, "ENSEMBLE_FILE_SET_CHANGED")
    outputs = {}
    for name in NAMES:
        rel = f"evaluation/{stage}/{name}-ensemble.parquet"
        C.require(C.sha(C.TRAIN/rel) == r["ensembles"][rel], "ENSEMBLE_BYTES_CHANGED")
        outputs[name] = S.fields(pd.read_parquet(C.TRAIN/rel))
    for name in NAMES:
        C.require(outputs[name][FIELDS].equals(outputs["FROZEN_112"][FIELDS]), "REPORT_FIELD_PAIRING_CHANGED")
    _verify_control_replay(reg, stage, outputs)
    small, audit = _small(reg, stage, outputs["FROZEN_112"])
    rebuilt = S.mix(outputs["FROZEN_112"], small)
    C.require(np.max(np.abs(rebuilt.p_raw.to_numpy()-outputs["FULL_SMALL"].p_raw.to_numpy())) <= 1e-12
              and C.identity_sha(audit) == C.identity_sha(r["small_parent_audit"]),
              "SMALL_PREDICTION_PROVENANCE_CHANGED")
    native = [{**p, "native_target_replay": True, "new_fits": 0}
              for role in ("112", "business_clr") for p in reg["fixed_parents"][stage][role]]
    C.require(C.identity_sha(native) == C.identity_sha(r["native_parent_audit"]),
              "SAVED_NATIVE_PARENT_AUDIT_CHANGED")
    w = C.FOLDS[stage]
    C.require(outputs["FULL_SMALL"].race_date.between(w["target_start"], w["target_end"]).all(),
              "REPORT_TARGET_WINDOW_CHANGED")
    summaries = {name: summarize(f) for name, f in outputs.items()}
    q = comparison(outputs["FULL_SMALL"], outputs["FROZEN_CLR"], outputs["FROZEN_112"], inferential=stage == "h2_2026")
    C.require(C.identity_sha(summaries) == C.identity_sha(r["summaries"])
              and C.identity_sha(q) == C.identity_sha(r["comparison"])
              and r["overall_conclusion"] == conclusion(q)
              and r["latest_input_and_score_provisional"] is (stage == "latest"),
              "REPORT_METRIC_OR_CONCLUSION_CHANGED")
    return r


def evaluate_stage(registration_path, stage):
    C.require(stage in C.STAGES, "STAGE_INVALID")
    reg = C.validate_registration(registration_path)
    if (C.TRAIN/f"evaluation/{stage}/report.json").exists():
        return read_report(reg, stage)
    cp = C.TRAIN/f"stages/{stage}.json"
    closure = C.sealed(C.read(cp), "stage_sha")
    verify_stage(reg, stage, closure)
    C.require(closure["status"] == "STAGE_COMPLETE" and closure["registration_sha"] == reg["registration_sha"],
              "EVALUATED_STAGE_INCOMPLETE")
    rows = C.load_rows(reg)
    w = C.FOLDS[stage]
    dates = pd.to_datetime(rows.race_date)
    target = rows.loc[dates.between(w["target_start"], w["target_end"])].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    b, ba = _saved(reg, stage, "112", target)
    c, ca = _saved(reg, stage, "business_clr", target)
    small, sa = _small(reg, stage, target)
    outputs = {"FROZEN_112": b, "FROZEN_CLR": S.mix(b, c), "FULL_SMALL": S.mix(b, small)}
    _verify_control_replay(reg, stage, outputs)
    store, files = C.ArtifactStore(C.TRAIN), {}
    for name, frame in outputs.items():
        rel = f"evaluation/{stage}/{name}-ensemble.parquet"
        store.write_parquet(rel, frame)
        files[rel] = C.sha(C.TRAIN/rel)
    q = comparison(outputs["FULL_SMALL"], outputs["FROZEN_CLR"], b, inferential=stage == "h2_2026")
    result = {"status": "SCORED", "stage": stage, "registration_sha": reg["registration_sha"],
              "stage_file_sha": C.sha(cp), "comparison_profile": C.COMPARISON_PROFILE,
              "evaluation_gate": C.GATE, "ensembles": files,
              "summaries": {name: summarize(f) for name, f in outputs.items()}, "comparison": q,
              "overall_conclusion": conclusion(q),
              "native_parent_audit": [*ba, *ca], "small_parent_audit": sa,
              "latest_input_and_score_provisional": stage == "latest",
              "posthoc_followup": True, "unseen_holdout": False, "automatic_adoption": False}
    C.write_sealed(store, f"evaluation/{stage}/report.json", result, "report_sha")
    return read_report(reg, stage)
