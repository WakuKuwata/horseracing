"""Fixed193 predictive comparisons; latest raw quotes are explicitly provisional."""

from __future__ import annotations

import numpy as np
import pandas as pd

from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_eval.metrics import ece_equal_mass

KEYS = ["race_id", "horse_id", "horse_number"]
FIELDS = [
    *KEYS,
    "race_date",
    "won",
    "finish_order",
    "result_status",
    "odds",
    "field_size",
]
GATE = {
    "bootstrap_replicates": 20000,
    "bootstrap_seed": 20261118,
    "confidence": 0.99,
    "familywise_alpha": 0.01,
    "family_hypotheses": 4,
    "per_hypothesis_alpha": 0.0025,
    "improvement_confidence": 0.9975,
    "nll_noninferiority_margin": 0.002,
    "numerical_zero_tolerance": 1e-12,
    "raw_logloss_delta_limit": 0.0002,
    "brier_delta_limit": 0.0001,
    "ece_ratio_limit": 1.5,
    "ece_absolute_tolerance": 0.001,
    "minimum_races": 100,
    "minimum_days": 20,
    "required_field_coverage": 1.0,
    "primary_comparisons": {
        "CLR": "FROZEN_CLR",
        "RND": "CLR",
        "W": "CLR",
        "OPP": "CLR",
    },
    "raw_secondary_references": {
        "CLR": "FROZEN_112",
        "RND": "UPDATED_112",
        "W": "UPDATED_112",
        "OPP": "UPDATED_112",
    },
    "latest_inference": "INSUFFICIENT_STATISTICAL_POPULATION",
    "latest_quote": "速報SED記載単勝オッズ（確定未証明）",
    "automatic_adoption": False,
    "calibration_fit": False,
    "post_blend_probability_normalization": False,
    "ROI_decision_input": False,
    "unseen_holdout": False,
    "historical_point_in_time_proven": False,
    "multiplicity_adjusted_for_prior_research": False,
}
BLENDS = {
    arm: {"updated112": 0.5, "updated_parent": 0.5}
    for arm in ("CLR", "RND", "W", "OPP")
}
CONTROL_DEFINITION = {"frozen112": 0.5, "frozenCLR": 0.5}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def fields(frame):
    require(set(FIELDS + ["p_raw"]) <= set(frame), "193_FIELDS_REQUIRED")
    result = frame.sort_values(KEYS).reset_index(drop=True).copy()
    require(
        len(result) > 0
        and not result.duplicated(["race_id", "horse_id"]).any()
        and not result.duplicated(["race_id", "horse_number"]).any(),
        "193_KEYS_INVALID",
    )
    for name in ("p_raw", "odds", "won", "field_size"):
        require(np.isfinite(result[name].to_numpy(float)).all(), "193_NONFINITE_INPUT")
    groups = result.groupby("race_id", sort=False)
    require(
        result.p_raw.between(0, 1).all()
        and result.odds.ge(1).all()
        and result.won.isin([0, 1]).all()
        and result.field_size.ge(2).all()
        and groups.horse_id.transform("size").eq(result.field_size).all()
        and groups.won.sum().eq(1).all()
        and groups.p_raw.sum().gt(0).all()
        and groups.race_date.nunique().eq(1).all(),
        "193_COMPLETE_FIELD_INVALID",
    )
    dates = pd.to_datetime(result.race_date, errors="raise")
    require(dates.between("2007-01-01", "2026-11-15").all(), "193_TARGET_DATE_INVALID")
    result["race_date"] = dates
    ranks = pd.to_numeric(result.finish_order, errors="coerce")
    finished = result.result_status.eq("finished")
    valid_rank = (ranks.between(1, 18) & ranks.eq(np.floor(ranks))).fillna(False)
    expected_winner = (finished & ranks.eq(1)).fillna(False)
    require(
        result.result_status.isin(["finished", "stopped", "disqualified"]).all()
        and (~finished | valid_rank).all()
        and result.won.eq(expected_winner).fillna(False).all()
        and result.groupby("race_id").field_size.nunique().eq(1).all(),
        "193_STATUS_RANK_LABEL_CONFLICT",
    )
    return result


def ensemble(parts, seeds):
    require(
        len(parts) == len(seeds) > 0 and len(set(seeds)) == len(seeds),
        "193_SEED_SET_INVALID",
    )
    clean = [fields(p) for p in parts]
    first = clean[0]
    for p, seed in zip(clean, seeds, strict=True):
        require(p[FIELDS].equals(first[FIELDS]), "193_SEED_FIELDS_DIFFER")
        require("seed" not in p or p.seed.eq(seed).all(), "193_SEED_IDENTITY_DIFFER")
    result = first[FIELDS].copy()
    result["p_raw"] = np.mean([p.p_raw.to_numpy(float) for p in clean], axis=0)
    return fields(result)


def mix(left, right):
    a, b = fields(left), fields(right)
    require(a[FIELDS].equals(b[FIELDS]), "193_BLEND_FIELDS_DIFFER")
    result = a[FIELDS].copy()
    result["p_raw"] = 0.5 * a.p_raw.to_numpy(float) + 0.5 * b.p_raw.to_numpy(float)
    return fields(result)


def summary(frame):
    f = fields(frame)
    p, y = f.p_raw.to_numpy(float), f.won.to_numpy(float)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    sums = f.groupby("race_id").p_raw.transform("sum")
    winners = f.loc[f.won.eq(1), ["race_id", "race_date"]].copy()
    winners["nll"] = -np.log(np.clip((f.p_raw / sums)[f.won.eq(1)], 1e-15, 1 - 1e-15))
    total = f.groupby("race_id").p_raw.sum()
    return {
        "winner_nll": float(winners.nll.mean()),
        "logloss": float(
            np.mean(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))
        ),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": float(ece_equal_mass(p, y, bins=10)["ece"]),
        "mean_sum_p": float(total.mean()),
        "min_sum_p": float(total.min()),
        "max_sum_p": float(total.max()),
        "n_horses": len(f),
        "n_races": len(total),
        "n_days": int(f.race_date.dt.date.nunique()),
    }, winners


def top1(frame):
    f = fields(frame).sort_values(
        ["race_id", "p_raw", "horse_number"], ascending=[True, False, True]
    )
    chosen = f.groupby("race_id", sort=False).head(1)
    return {
        "correct": int(chosen.won.sum()),
        "races": len(chosen),
        "rate": float(chosen.won.mean()),
        "selection_input": False,
    }


def raw_quality(candidate, reference):
    a, b = fields(candidate), fields(reference)
    require(a[FIELDS].equals(b[FIELDS]), "193_RAW_REFERENCE_FIELDS_DIFFER")
    ca, _ = summary(a)
    cb, _ = summary(b)
    limit = max(
        cb["ece"] * GATE["ece_ratio_limit"], cb["ece"] + GATE["ece_absolute_tolerance"]
    )
    passed = (
        ca["logloss"] - cb["logloss"] <= GATE["raw_logloss_delta_limit"]
        and ca["brier"] - cb["brier"] <= GATE["brier_delta_limit"]
        and ca["ece"] <= limit
    )
    return {
        "pass": bool(passed),
        "logloss_delta": ca["logloss"] - cb["logloss"],
        "brier_delta": ca["brier"] - cb["brier"],
        "ece_limit": limit,
        "candidate": ca,
        "control": cb,
    }


def compare(candidate, reference, secondary, *, inferential, primary=True):
    a, b = fields(candidate), fields(reference)
    require(a[FIELDS].equals(b[FIELDS]), "193_PAIRED_FIELDS_DIFFER")
    ca, la = summary(a)
    cb, lb = summary(b)
    qualities = {
        "primary_reference": raw_quality(a, b),
        "secondary_reference": raw_quality(a, secondary),
    }
    passed = all(v["pass"] for v in qualities.values())
    enough = (
        ca["n_races"] >= GATE["minimum_races"] and ca["n_days"] >= GATE["minimum_days"]
    )
    result = {
        "candidate": ca,
        "control": cb,
        "delta_nll": ca["winner_nll"] - cb["winner_nll"],
        "candidate_top1": top1(a),
        "control_top1": top1(b),
        "coverage": 1.0,
        "raw_quality": qualities,
        "raw_quality_pass": passed,
        "primary_comparison": primary,
        "sufficient_population": bool(enough),
        "ordinary_99_ci": None,
        "familywise_improvement_ci": None,
        "noninferiority_pass": None,
        "improvement_supported": None,
        "status": "POINT_ONLY" if enough else "INSUFFICIENT_STATISTICAL_POPULATION",
    }
    if not inferential or not enough or not primary:
        return result
    require(
        la[["race_id", "race_date"]].equals(lb[["race_id", "race_date"]]),
        "193_PAIRED_RACES_DIFFER",
    )
    differences = la.assign(difference=la.nll.to_numpy() - lb.nll.to_numpy())
    differences["day"] = differences.race_date.dt.date.astype(str)
    daily = differences.groupby("day").difference.agg(["sum", "size"]).sort_index()
    for label, alpha in [
        ("ordinary_99_ci", 0.01),
        ("familywise_improvement_ci", GATE["per_hypothesis_alpha"]),
    ]:
        ci = race_block_ratio_bootstrap_ci_v1(
            daily["sum"].to_numpy(),
            daily["size"].to_numpy(),
            list(daily.index),
            b=GATE["bootstrap_replicates"],
            seed=GATE["bootstrap_seed"],
            alpha=alpha,
        ).row(0)
        result[label] = {
            "ci_low": float(ci.ci_low),
            "ci_high": float(ci.ci_high),
            "confidence": 1 - alpha,
            "bootstrap_replicates": GATE["bootstrap_replicates"],
            "bootstrap_seed": GATE["bootstrap_seed"],
            "bootstrap_unit": "paired_race_day",
        }
    result["familywise_improvement_ci"].update(
        {"family_hypotheses": 4, "familywise_alpha": 0.01}
    )
    result["noninferiority_pass"] = bool(
        passed and result["ordinary_99_ci"]["ci_high"] < 0.002 - 1e-12
    )
    result["improvement_supported"] = bool(
        passed and result["familywise_improvement_ci"]["ci_high"] < -1e-12
    )
    result["status"] = (
        "BROAD_FAMILYWISE_IMPROVEMENT_SUPPORTED"
        if result["improvement_supported"]
        else "BROAD_NONINFERIOR"
        if result["noninferiority_pass"]
        else "BROAD_NOT_SUPPORTED"
    )
    return result


def _target(reg, cohort):
    from horseracing_training.source_exclusive180.runner import _eligible
    from . import runner as R

    spec = R.COHORTS[cohort]
    ref = reg["dataset"]["C112"]
    require(R.file_sha(ref["path"]) == ref["file_sha"], "193_TARGET_DATA_CHANGED")
    all_rows = _eligible(pd.read_parquet(ref["path"]))
    dates = pd.to_datetime(all_rows.race_date)
    return (
        all_rows.loc[dates.between(spec["target_start"], spec["target_end"])]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )


def _frozen_predictions(reg, target, arm, seeds):
    from pathlib import Path
    import lightgbm as lgb
    from horseracing_training.jrdb_feature_cycle179.model import design_matrix
    from scripts.jrdb_race_probe190 import objective as O
    from . import runner as R

    meta = reg["baseline" if arm == "C112" else "blend_parent"]
    require(
        R.file_sha(meta["registration_path"]) == meta["registration_file_sha"],
        "193_FROZEN_REG_BYTES_CHANGED",
    )
    old = R.sealed(R.read(meta["registration_path"]), "registration_sha")
    require(
        old["registration_sha"] == meta["registration_sha"], "193_FROZEN_REG_CHANGED"
    )
    parts, audits = [], []
    for seed in seeds:
        key = f"{arm}/year=2026/seed={seed}"
        path = Path(old["artifact_root"]) / f"completed/{key}.json"
        require(R.file_sha(path) == meta["receipts"][key], "193_FROZEN_RECEIPT_CHANGED")
        done = R.sealed(R.read(path), "receipt_sha")
        require(
            done["job"] == {"arm": arm, "year": 2026, "seed": seed}
            and done["registration_sha"] == old["registration_sha"]
            and done["status"] == "COMPLETED",
            "193_FROZEN_JOB_CHANGED",
        )
        for relative, digest in done["files"].items():
            require(
                R.file_sha(Path(old["artifact_root"]) / relative) == digest,
                "193_FROZEN_NATIVE_BYTES_CHANGED",
            )
        folder = Path(old["artifact_root"]) / done["output"]
        manifest = R.sealed(R.read(folder / "manifest.json"), "manifest_sha")
        require(
            manifest["training_cutoff"] == "2025-12-31"
            and manifest["train_from"] == "2007-01-01"
            and manifest["job"] == done["job"]
            and manifest["registration_sha"] == old["registration_sha"],
            "193_FROZEN_PROFILE_CHANGED",
        )
        model = lgb.Booster(model_file=str(folder / "model.txt"))
        require(
            model.feature_name() == manifest["features"]
            and model.current_iteration() == manifest["actual_iterations"] == 300,
            "193_FROZEN_MODEL_CHANGED",
        )
        prediction = model.predict(
            design_matrix(target, manifest), raw_score=(arm == "CLR"), num_threads=1
        )
        if arm == "CLR":
            prediction = O.probabilities(
                prediction, O.sizes_from_ids(target.race_id.to_numpy())
            )
        part = target[FIELDS].copy()
        part["p_raw"], part["seed"] = prediction, seed
        parts.append(fields(part))
        audits.append(
            {
                "arm": arm,
                "seed": seed,
                "receipt_path": str(path),
                "receipt_file_sha": R.file_sha(path),
                "model_file_sha": R.file_sha(folder / "model.txt"),
                "manifest_file_sha": R.file_sha(folder / "manifest.json"),
                "native_replay_on_193_target": True,
                "fits": 0,
            }
        )
    return ensemble(parts, list(seeds)), audits


def _updated_predictions(reg, cohort, arm, seeds):
    from pathlib import Path
    from . import runner as R

    parts, audits = [], []
    for seed in seeds:
        job = {"arm": arm, "cohort": cohort, "seed": seed}
        done = R.completed_job(reg, job, replay=True)
        require(done is not None, "193_UPDATED_FIT_MISSING")
        path = Path(reg["artifact_root"]) / done["output"] / "predictions.parquet"
        parts.append(pd.read_parquet(path))
        audits.append(
            {
                "job": job,
                "receipt_sha": done["receipt_sha"],
                "prediction_file_sha": R.file_sha(path),
                "native_replay_verified": True,
            }
        )
    return ensemble(parts, list(seeds)), audits


def read_report(reg, cohort):
    from pathlib import Path
    from . import runner as R

    require(
        cohort in R.COHORTS and reg["evaluation_gate"] == GATE,
        "193_REPORT_COHORT_OR_GATE_CHANGED",
    )
    root = Path(reg["artifact_root"])
    closure_path = root / f"cohorts/{cohort}.json"
    closure = R.sealed(R.read(closure_path), "cohort_sha")
    jobs = R.cohort_jobs(reg, cohort)
    receipts = []
    for job in jobs:
        path = root / f"completed/{R.job_id(job)}.json"
        receipt = R.sealed(R.read(path), "receipt_sha")
        require(
            receipt["registration_sha"] == reg["registration_sha"]
            and receipt["job"] == job
            and receipt["status"] == "COMPLETED",
            "193_REPORT_JOB_RECEIPT_CHANGED",
        )
        for relative, digest in receipt["files"].items():
            require(
                not Path(relative).is_absolute() and ".." not in Path(relative).parts,
                "193_REPORT_OUTPUT_PATH_INVALID",
            )
            require(
                R.file_sha(R.regular(root / relative)) == digest,
                "193_REPORT_NATIVE_FILE_CHANGED",
            )
        receipts.append(receipt["receipt_sha"])
    require(
        closure["status"] == "COHORT_COMPLETE"
        and closure["registration_sha"] == reg["registration_sha"]
        and closure["cohort"] == cohort
        and closure["jobs"] == len(jobs)
        and closure["receipts"] == receipts,
        "193_REPORT_COHORT_CLOSURE_CHANGED",
    )
    report = R.sealed(R.read(root / f"evaluation/{cohort}/report.json"), "report_sha")
    require(
        report["registration_sha"] == reg["registration_sha"]
        and report["gate"] == GATE
        and report["cohort"] == cohort
        and report["cohort_file_sha"] == R.file_sha(closure_path),
        "193_REPORT_BINDING_CHANGED",
    )
    require(
        set(report["primary_comparisons"]) == set(GATE["primary_comparisons"])
        and report["latest_input_and_score_provisional"] is (cohort == "latest")
        and report["quote_status"]
        == (GATE["latest_quote"] if cohort == "latest" else "FROZEN_FORMAL_HISTORICAL"),
        "193_REPORT_PROVISIONAL_SCOPE_CHANGED",
    )
    if cohort == "latest":
        require(
            all(
                x["noninferiority_pass"] is None
                and x["improvement_supported"] is None
                and x["ordinary_99_ci"] is None
                and x["familywise_improvement_ci"] is None
                for x in report["primary_comparisons"].values()
            ),
            "193_LATEST_CANNOT_CLAIM_INFERENCE",
        )
    expected = {
        f"evaluation/{cohort}/{a}-ensemble.parquet"
        for a in ("FROZEN_112", "FROZEN_CLR", "UPDATED_112", "CLR", "RND", "W", "OPP")
    }
    if cohort == "broad":
        expected.update(
            f"evaluation/{cohort}/{a}-ensemble.parquet"
            for a in ("FROZEN_112_15", "FROZEN_CLR_15")
        )
    require(
        set(report["ensemble_files"]) == expected, "193_REPORT_ENSEMBLE_SET_CHANGED"
    )
    for relative, digest in report["ensemble_files"].items():
        require(
            R.file_sha(R.regular(root / relative)) == digest,
            "193_REPORT_ENSEMBLE_CHANGED",
        )
    return report


def evaluate_cohort(registration_path, cohort):
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from . import runner as R

    reg = R.validate_registration(registration_path)
    require(
        cohort in R.COHORTS
        and reg["evaluation_gate"] == GATE
        and reg["blend_definitions"] == BLENDS
        and reg["control_definition"] == CONTROL_DEFINITION,
        "193_GATE_CHANGED",
    )
    store = ArtifactStore(reg["artifact_root"])
    closure_path = store.path(f"cohorts/{cohort}.json")
    closure = R.sealed(R.read(closure_path), "cohort_sha")
    jobs = R.cohort_jobs(reg, cohort)
    receipts = []
    for job in jobs:
        done = R.completed_job(reg, job, replay=False)
        require(done is not None, "193_COHORT_FIT_MISSING")
        receipts.append(done["receipt_sha"])
    require(
        closure["status"] == "COHORT_COMPLETE"
        and closure["cohort"] == cohort
        and closure["registration_sha"] == reg["registration_sha"]
        and closure["jobs"] == len(jobs)
        and closure["receipts"] == receipts,
        "193_COHORT_CLOSURE_CHANGED",
    )
    report_path = store.path(f"evaluation/{cohort}/report.json")
    if report_path.exists():
        return read_report(reg, cohort)
    target = _target(reg, cohort)
    seeds = list(range(1, R.COHORTS[cohort]["seeds"] + 1))
    frozen112, frozen112_audit = _frozen_predictions(reg, target, "C112", seeds)
    frozen_conditional, frozenCLR_audit = _frozen_predictions(reg, target, "CLR", seeds)
    outputs = {
        "FROZEN_112": frozen112,
        "FROZEN_CLR": mix(frozen112, frozen_conditional),
    }
    updated112, audit = _updated_predictions(reg, cohort, "C112", seeds)
    outputs["UPDATED_112"] = updated112
    fit_audit = list(audit)
    for arm in ("CLR", "RND", "W", "OPP"):
        conditional, audit = _updated_predictions(reg, cohort, arm, seeds)
        fit_audit.extend(audit)
        outputs[arm] = mix(updated112, conditional)
    baseline_audit = frozen112_audit + frozenCLR_audit
    if cohort == "broad":
        full112, audit112 = _frozen_predictions(reg, target, "C112", list(range(1, 16)))
        fullCLR, auditCLR = _frozen_predictions(reg, target, "CLR", list(range(1, 16)))
        outputs.update(FROZEN_112_15=full112, FROZEN_CLR_15=mix(full112, fullCLR))
        baseline_audit.extend(audit112 + auditCLR)
    primary, diagnostics = {}, {}
    for arm, reference in GATE["primary_comparisons"].items():
        primary[arm] = compare(
            outputs[arm],
            outputs[reference],
            outputs[GATE["raw_secondary_references"][arm]],
            inferential=(cohort == "broad"),
            primary=True,
        )
    for arm in ("RND", "W", "OPP"):
        diagnostics[arm] = compare(
            outputs[arm],
            outputs["FROZEN_CLR"],
            outputs["FROZEN_112"],
            inferential=False,
            primary=False,
        )
    references = {}
    for name, output in outputs.items():
        relative = f"evaluation/{cohort}/{name}-ensemble.parquet"
        store.write_parquet(relative, output)
        references[relative] = R.file_sha(store.path(relative))
    latest = cohort == "latest"
    conclusion = {
        "status": "LATEST_PROVISIONAL_DESCRIPTIVE_ONLY"
        if latest
        else "BROAD_2026_TEMPORAL_EVALUATED",
        "by_comparison": {
            a: {
                k: x[k]
                for k in (
                    "status",
                    "improvement_supported",
                    "noninferiority_pass",
                    "raw_quality_pass",
                )
            }
            for a, x in primary.items()
        },
        "latest_input_and_score_provisional": latest,
        "automatic_adoption": False,
        "unseen_holdout": False,
        "historical_point_in_time_proven": False,
    }
    report = {
        "status": "SCORED",
        "cohort": cohort,
        "registration_sha": reg["registration_sha"],
        "cohort_file_sha": R.file_sha(closure_path),
        "gate": GATE,
        "primary_comparisons": primary,
        "direct_frozen_diagnostics": diagnostics,
        "ensemble_files": references,
        "baseline_audit": baseline_audit,
        "fit_audit": fit_audit,
        "overall_conclusion": conclusion,
        "round_choice": closure["round_choice"],
        "latest_input_and_score_provisional": latest,
        "quote_status": GATE["latest_quote"] if latest else "FROZEN_FORMAL_HISTORICAL",
        "historical_revised": True,
        "automatic_adoption": False,
        "unseen_holdout": False,
    }
    report["report_sha"] = identity_sha(report)
    store.write_json(f"evaluation/{cohort}/report.json", report)
    return report
