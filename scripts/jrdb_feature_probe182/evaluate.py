"""Fixed C112 versus native100 retrospective comparisons; no fitting or adoption."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_feature_probe181.evaluate import (
    FIELDS,
    closing_proxy,
    ensemble,
    fields,
    summary,
)
from scripts.jrdb_feature_probe181.scoring_bridge import (
    baseline_predictions as _saved_baseline_predictions,
)

from . import runner as R

GATE = {
    "primary_reference": "native180_win100_own_saved_predictions",
    "secondary_reference": "native180_win77_2026_own_saved_predictions",
    "bootstrap_replicates": 20000,
    "bootstrap_seed": 20261116,
    "confidence": 0.99,
    "diagnostic_confidence": 0.95,
    "nll_noninferiority_margin": 0.002,
    "numerical_zero_tolerance": 1e-12,
    "ece_ratio_limit": 1.5,
    "ece_absolute_tolerance": 0.001,
    "raw_logloss_delta_limit": 0.0002,
    "brier_delta_limit": 0.0001,
    "minimum_races": 100,
    "minimum_days": 20,
    "required_field_coverage": 1.0,
    "primary_historical_years": [2021, 2022, 2023, 2024, 2025],
    "primary_final_years": [2026],
    "diagnostic_historical_years": [2019, 2020],
    "diagnostic_pooled_years": [
        [2019, 2020, 2021, 2022, 2023, 2024, 2025],
        [2024, 2025],
    ],
    "overall_requires_historical_and_final": True,
    "overall_requires_each_2021_2026_year_raw_quality": True,
    "diagnostic_95_can_rescue_primary": False,
    "automatic_adoption": False,
    "historical_point_in_time_proven": False,
    "prospective_improvement_proven": False,
}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def compare(candidate, reference, *, bootstrap=False, replicates=None):
    """The raw probabilities stay unchanged; only winner NLL uses race shares."""
    a, b = fields(candidate), fields(reference)
    require(a[FIELDS].equals(b[FIELDS]), "CANDIDATE_REFERENCE_FIELDS_DIFFER")
    ca, la = summary(a)
    cb, lb = summary(b)
    ece_limit = max(
        cb["ece"] * GATE["ece_ratio_limit"],
        cb["ece"] + GATE["ece_absolute_tolerance"],
    )
    raw_ok = (
        ca["ece"] <= ece_limit
        and ca["logloss"] - cb["logloss"] <= GATE["raw_logloss_delta_limit"]
        and ca["brier"] - cb["brier"] <= GATE["brier_delta_limit"]
    )
    enough = (
        ca["n_races"] >= GATE["minimum_races"] and ca["n_days"] >= GATE["minimum_days"]
    )
    result = {
        "candidate": ca,
        "control": cb,
        "delta_nll": ca["winner_nll"] - cb["winner_nll"],
        "raw_quality_pass": bool(raw_ok),
        "ece_limit": ece_limit,
        "coverage": 1.0,
        "sufficient_population": bool(enough),
        "candidate_closing_proxy": closing_proxy(a),
        "control_closing_proxy": closing_proxy(b),
        "ci_low": None,
        "ci_high": None,
        "confidence": GATE["confidence"],
        "improvement_supported": False,
        "noninferiority_pass": False,
        "diagnostic_95": {
            "confidence": GATE["diagnostic_confidence"],
            "ci_low": None,
            "ci_high": None,
            "noninferiority_pass": False,
            "primary_decision_input": False,
        },
        "status": "POINT_ONLY" if enough else "INSUFFICIENT",
    }
    if bootstrap and enough:
        require(
            la[["race_id", "race_date"]].equals(lb[["race_id", "race_date"]]),
            "PAIRED_RACES_DIFFER",
        )
        paired = la.assign(difference=la.nll.to_numpy() - lb.nll.to_numpy())
        paired["day"] = paired.race_date.dt.date.astype(str)
        daily = paired.groupby("day").difference.agg(["sum", "size"]).sort_index()
        draws = GATE["bootstrap_replicates"] if replicates is None else replicates
        require(type(draws) is int and draws >= 2, "BOOTSTRAP_REPLICATES_INVALID")
        ci = race_block_ratio_bootstrap_ci_v1(
            daily["sum"].to_numpy(),
            daily["size"].to_numpy(),
            list(daily.index),
            b=draws,
            seed=GATE["bootstrap_seed"],
            alpha=1 - GATE["confidence"],
        ).row(0)
        require(
            not ci.no_decision
            and ci.ci_low is not None
            and ci.ci_high is not None
            and np.isfinite([ci.ci_low, ci.ci_high, *ci.replicates]).all(),
            "BOOTSTRAP_UNDECIDABLE",
        )
        tolerance = GATE["numerical_zero_tolerance"]
        supported = bool(ci.ci_high < -tolerance and raw_ok)
        ni_limit = GATE["nll_noninferiority_margin"] - tolerance
        noninferior = bool(ci.ci_high < ni_limit and raw_ok)
        alpha95 = 1 - GATE["diagnostic_confidence"]
        lo95, hi95 = np.percentile(
            ci.replicates, [100 * alpha95 / 2, 100 * (1 - alpha95 / 2)]
        )
        result.update(
            ci_low=float(ci.ci_low),
            ci_high=float(ci.ci_high),
            bootstrap_replicates=draws,
            bootstrap_seed=GATE["bootstrap_seed"],
            bootstrap_unit="paired_race_day",
            improvement_supported=supported,
            noninferiority_pass=noninferior,
            diagnostic_95={
                "confidence": GATE["diagnostic_confidence"],
                "ci_low": float(lo95),
                "ci_high": float(hi95),
                "noninferiority_pass": bool(hi95 < ni_limit and raw_ok),
                "primary_decision_input": False,
                "same_bootstrap_draws_as_99": True,
            },
            status="IMPROVEMENT_SUPPORTED"
            if supported
            else "NONINFERIOR"
            if noninferior
            else "NOT_SUPPORTED",
        )
    return result


def baseline_predictions(reg, year, *, head="win100", seeds=3):
    """Replay the incumbent's own input with comparison-only date normalization."""
    require(head in {"win100", "win77"}, "BASELINE_HEAD_INVALID")
    return _saved_baseline_predictions(reg, year, head=head, seeds=seeds)


def candidate_predictions(reg, year, seeds):
    parts, audits = [], []
    for seed in range(1, seeds + 1):
        job = {"arm": "C112", "year": year, "seed": seed}
        done = R.completed_job(reg, job, replay=True)
        require(done is not None, "CANDIDATE_FIT_MISSING")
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


def overall_conclusion(historical, final):
    earlier = historical["arms"]["C112"]
    later = final["arms"]["C112"]
    require(
        set(earlier["by_year"]) == {str(y) for y in range(2019, 2026)}
        and set(later["by_year"]) == {"2026"},
        "OVERALL_YEARS_INCOMPLETE",
    )
    annual_raw = (
        all(earlier["by_year"][str(y)]["raw_quality_pass"] for y in range(2021, 2026))
        and later["by_year"]["2026"]["raw_quality_pass"]
    )
    previous, current = earlier["pooled_2021_2025"], later["pooled"]
    enough = previous["sufficient_population"] and current["sufficient_population"]
    supported = bool(
        enough
        and annual_raw
        and previous["improvement_supported"]
        and current["improvement_supported"]
    )
    noninferior = bool(
        enough
        and annual_raw
        and previous["noninferiority_pass"]
        and current["noninferiority_pass"]
    )
    diagnostic_95 = bool(
        enough
        and annual_raw
        and previous["diagnostic_95"]["noninferiority_pass"]
        and current["diagnostic_95"]["noninferiority_pass"]
    )
    return {
        "status": "RETROSPECTIVE_IMPROVEMENT_SUPPORTED"
        if supported
        else "RETROSPECTIVE_NONINFERIOR"
        if noninferior
        else "NOT_SUPPORTED",
        "improvement_supported": supported,
        "noninferiority_pass": noninferior,
        "historical_2021_2025_improvement_pass": previous["improvement_supported"],
        "final_2026_improvement_pass": current["improvement_supported"],
        "all_2021_2026_year_raw_quality_pass": bool(annual_raw),
        "diagnostic_95_noninferiority_pass": diagnostic_95,
        "diagnostic_95_can_rescue_primary": False,
        "automatic_adoption": False,
        "prospective_improvement_proven": False,
        "historical_point_in_time_proven": False,
        "unseen_holdout": False,
        "multiplicity_adjusted_for_prior_research": False,
        "cha_information_causal_effect_proven": False,
    }


def _stage_closure(reg, stage):
    path = Path(reg["artifact_root"]) / f"stages/{stage}.json"
    report = R.sealed(R.read(R.regular(path)), "stage_sha")
    jobs = R.stage_jobs(reg, stage)
    require(
        report.get("status") == "STAGE_COMPLETE"
        and report.get("stage") == stage
        and report.get("registration_sha") == reg["registration_sha"]
        and report.get("jobs") == len(jobs),
        "FIT_STAGE_CLOSURE_CHANGED",
    )
    receipts = []
    for job in jobs:
        done = R.completed_job(reg, job, replay=False)
        require(done is not None, "CANDIDATE_FIT_MISSING")
        receipts.append(done["receipt_sha"])
    require(report.get("receipts") == receipts, "FIT_STAGE_RECEIPTS_CHANGED")
    return path


def _verify_report(reg, stage):
    root = Path(reg["artifact_root"])
    report = R.sealed(
        R.read(R.regular(root / f"evaluation/{stage}/report.json")), "report_sha"
    )
    require(
        report.get("stage") == stage
        and report.get("registration_sha") == reg["registration_sha"]
        and report.get("gate") == GATE
        and report.get("stage_file_sha") == R.file_sha(_stage_closure(reg, stage)),
        "EVALUATION_REPORT_CHANGED",
    )
    files = report.get("ensemble_files", {})
    require(
        set(files)
        == {
            f"evaluation/{stage}/C112-ensemble.parquet",
            f"evaluation/{stage}/control-ensemble.parquet",
        },
        "EVALUATION_FILES_CHANGED",
    )
    for name, digest in files.items():
        require(
            R.file_sha(R.regular(root / name)) == digest, "EVALUATION_BYTES_CHANGED"
        )
    return report


def evaluate_stage(registration_path, stage):
    reg = R.validate_registration(registration_path)
    require(reg.get("evaluation_gate") == GATE, "EVALUATION_GATE_CHANGED")
    require(stage in R.STAGES, "STAGE_INVALID")
    stage_path = _stage_closure(reg, stage)
    store = ArtifactStore(reg["artifact_root"])
    historical = _verify_report(reg, "historical") if stage == "final" else None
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
        "prospective_roi_proven": False,
        "automatic_adoption": False,
    }
    candidates, controls, by_year = [], [], {}
    for year in spec["years"]:
        control, audits = baseline_predictions(reg, year, seeds=spec["seeds"])
        result["baseline_audit"].extend(audits)
        candidate, audits = candidate_predictions(reg, year, spec["seeds"])
        result["fit_audit"].extend(audits)
        by_year[str(year)] = compare(candidate, control, bootstrap=True)
        candidates.append(candidate)
        controls.append(control)
    combined = pd.concat(candidates, ignore_index=True)
    control = pd.concat(controls, ignore_index=True)
    detail = {"by_year": by_year, "pooled": compare(combined, control, bootstrap=True)}
    if stage == "historical":
        for first, last in ((2021, 2025), (2024, 2025)):
            mask = pd.to_datetime(combined.race_date).dt.year.between(first, last)
            control_mask = pd.to_datetime(control.race_date).dt.year.between(
                first, last
            )
            detail[f"pooled_{first}_{last}"] = compare(
                combined.loc[mask], control.loc[control_mask], bootstrap=True
            )
        detail["pooled"]["primary_decision_input"] = False
        detail["pooled_2024_2025"]["primary_decision_input"] = False
        detail["pooled_2021_2025"]["primary_decision_input"] = True
    else:
        detail["pooled"]["primary_decision_input"] = True
        secondary, audits = baseline_predictions(reg, 2026, head="win77", seeds=15)
        result["baseline_audit"].extend(audits)
        result["secondary_77"] = compare(combined, secondary, bootstrap=True)
        result["secondary_77"]["primary_decision_input"] = False
    result["arms"]["C112"] = detail
    if historical is not None:
        result["historical_report_sha"] = historical["report_sha"]
        result["historical_report_file_sha"] = R.file_sha(
            store.path("evaluation/historical/report.json")
        )
        result["overall_conclusion"] = overall_conclusion(historical, result)
    names = {
        f"evaluation/{stage}/C112-ensemble.parquet": combined,
        f"evaluation/{stage}/control-ensemble.parquet": control,
    }
    result["ensemble_files"] = {
        name: R.file_sha(store.write_parquet(name, frame))
        for name, frame in names.items()
    }
    # Recheck pinned bytes after the potentially long saved-model replays.
    R.validate_registration(registration_path)
    result["report_sha"] = identity_sha(result)
    store.write_json(f"evaluation/{stage}/report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--stage", choices=tuple(R.STAGES), required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate_stage(args.registration, args.stage)
        print(
            json.dumps(
                {k: report[k] for k in ("status", "stage", "report_sha")},
                sort_keys=True,
            )
        )
        return 0
    except Exception as error:
        print(json.dumps({"status": "FAILED", "error_type": type(error).__name__}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
