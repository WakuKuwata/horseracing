"""Preregistered, full-field comparisons with native180's own saved predictions."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_eval.metrics import ece_equal_mass
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180 import runner as incumbent

GATE = {
    "primary_reference": "native180_win77_own_saved_predictions",
    "bootstrap_replicates": 20000,
    "bootstrap_seed": 20261116,
    "confidence": 0.99,
    "nll_noninferiority_margin": 0.002,
    "ece_ratio_limit": 1.5,
    "ece_absolute_tolerance": 0.001,
    "raw_logloss_delta_limit": 0.0002,
    "brier_delta_limit": 0.0001,
    "minimum_races": 100,
    "minimum_days": 20,
    "required_field_coverage": 1.0,
    "screen_improved_years": 2,
    "tie_tolerance": 1e-12,
    "numerical_zero_tolerance": 1e-12,
    "tie_order": ["fewer_features", "longer_training", "P", "T", "PR"],
    "secondary_reference": "native180_win100_conditional_own_saved_predictions",
    "automatic_adoption": False,
    "historical_point_in_time_proven": False,
    "overall_requires_confirm_and_final": True,
    "overall_requires_each_confirm_final_year_raw_quality": True,
}
KEYS = ["race_id", "horse_id", "horse_number"]
FIELDS = [*KEYS, "race_date", "won", "finish_order", "result_status", "odds", "field_size"]


def require(condition, code):
    if not condition:
        raise ValueError(code)


def read(path):
    value = json.loads(Path(path).read_bytes())
    require(isinstance(value, dict), "OBJECT_REQUIRED")
    return value


def fields(frame):
    require(set(FIELDS + ["p_raw"]) <= set(frame), "PREDICTION_FIELDS_MISSING")
    require(len(frame) > 0, "PREDICTION_EMPTY")
    f = frame.sort_values(KEYS).reset_index(drop=True).copy()
    require(
        not f.duplicated(["race_id", "horse_id"]).any()
        and not f.duplicated(["race_id", "horse_number"]).any(),
        "DUPLICATE_FIELD_KEY",
    )
    for name in ("p_raw", "odds", "won", "field_size"):
        require(np.isfinite(f[name].to_numpy(float)).all(), "NONFINITE_FIELD")
    require(
        f.p_raw.between(0, 1).all()
        and f.odds.ge(1).all()
        and f.won.isin([0, 1]).all()
        and f.groupby("race_id").horse_id.transform("size").eq(f.field_size).all()
        and f.field_size.ge(2).all()
        and f.groupby("race_id").won.sum().eq(1).all()
        and f.groupby("race_id").p_raw.sum().gt(0).all()
        and f.groupby("race_id").race_date.nunique().eq(1).all(),
        "FULL_FIELD_INVALID",
    )
    dates = pd.to_datetime(f.race_date, errors="raise")
    require(dates.between("2007-01-01", "2026-11-08").all(), "TARGET_WINDOW_INVALID")
    f["race_date"] = dates
    return f


def ensemble(parts, seeds):
    require(len(parts) == len(seeds) and len(set(seeds)) == len(seeds), "SEED_SET_INCOMPLETE")
    checked = [fields(f) for f in parts]
    first = checked[0]
    for frame, seed in zip(checked, seeds, strict=True):
        require(frame[FIELDS].equals(first[FIELDS]), "SEED_FIELDS_DIFFER")
        if "seed" in frame:
            require(frame.seed.eq(seed).all(), "SEED_IDENTITY_DIFFERS")
    result = first[FIELDS].copy()
    result["p_raw"] = np.mean([p.p_raw.to_numpy(float) for p in checked], axis=0)
    return result


def summary(frame):
    f = fields(frame)
    p, y = f.p_raw.to_numpy(float), f.won.to_numpy(float)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    sums = f.groupby("race_id").p_raw.transform("sum")
    winners = f.loc[f.won.eq(1), ["race_id", "race_date"]].copy()
    winners["nll"] = -np.log(np.clip((f.p_raw / sums)[f.won.eq(1)], 1e-15, 1 - 1e-15))
    totals = f.groupby("race_id").p_raw.sum()
    return {
        "winner_nll": float(winners.nll.mean()),
        "logloss": float(np.mean(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": float(ece_equal_mass(p, y, bins=10)["ece"]),
        "mean_sum_p": float(totals.mean()),
        "min_sum_p": float(totals.min()),
        "max_sum_p": float(totals.max()),
        "n_horses": len(f),
        "n_races": len(totals),
        "n_days": int(pd.to_datetime(f.race_date).dt.date.nunique()),
    }, winners


def closing_proxy(frame):
    """Final-price diagnostic, never a realized strategy return or selection input."""
    f = fields(frame)
    active = f.loc[f.p_raw.mul(f.odds).gt(1.2)].copy()
    active["net_yen"] = 100 * (active.won * active.odds - 1)
    daily = active.groupby(active.race_date.dt.date).net_yen.sum().sort_index()
    cumulative = pd.Series([0.0, *daily.cumsum().to_list()])
    loss_run = loss_max = 0
    for value in daily:
        loss_run = loss_run + 1 if value < 0 else 0
        loss_max = max(loss_max, loss_run)
    stake = len(active) * 100
    profit = float(active.net_yen.sum())
    return {
        "kind": "CLOSING_PRICE_PROXY_NOT_OFFICIAL_SETTLEMENT",
        "selection_input": False,
        "bets": len(active),
        "stake_yen": stake,
        "profit_yen": profit,
        "return_ratio": (profit + stake) / stake if stake else None,
        "hit_rate": float(active.won.mean()) if len(active) else None,
        "max_daily_drawdown_yen": float((cumulative.cummax() - cumulative).max()),
        "max_consecutive_losing_betting_days": loss_max,
        "abstention_race_ratio": 1 - active.race_id.nunique() / f.race_id.nunique(),
    }


def compare(candidate, reference, *, bootstrap=False, replicates=None):
    a, b = fields(candidate), fields(reference)
    require(a[FIELDS].equals(b[FIELDS]), "CANDIDATE_REFERENCE_FIELDS_DIFFER")
    ca, la = summary(a)
    cb, lb = summary(b)
    ece_limit = max(cb["ece"] * GATE["ece_ratio_limit"], cb["ece"] + GATE["ece_absolute_tolerance"])
    raw_ok = (
        ca["ece"] <= ece_limit
        and ca["logloss"] - cb["logloss"] <= GATE["raw_logloss_delta_limit"]
        and ca["brier"] - cb["brier"] <= GATE["brier_delta_limit"]
    )
    enough = ca["n_races"] >= GATE["minimum_races"] and ca["n_days"] >= GATE["minimum_days"]
    result = {
        "candidate": ca, "control": cb,
        "delta_nll": ca["winner_nll"] - cb["winner_nll"],
        "raw_quality_pass": bool(raw_ok), "ece_limit": ece_limit,
        "coverage": 1.0, "sufficient_population": bool(enough),
        "candidate_closing_proxy": closing_proxy(a),
        "control_closing_proxy": closing_proxy(b),
        "ci_low": None, "ci_high": None,
        "improvement_supported": False, "noninferiority_pass": False,
        "status": "POINT_ONLY" if enough else "INSUFFICIENT",
    }
    if bootstrap and enough:
        require(la[["race_id", "race_date"]].equals(lb[["race_id", "race_date"]]), "PAIRED_RACES_DIFFER")
        paired = la.assign(difference=la.nll.to_numpy() - lb.nll.to_numpy())
        paired["day"] = paired.race_date.dt.date.astype(str)
        daily = paired.groupby("day").difference.agg(["sum", "size"]).sort_index()
        ci = race_block_ratio_bootstrap_ci_v1(
            daily["sum"].to_numpy(), daily["size"].to_numpy(), list(daily.index),
            b=replicates or GATE["bootstrap_replicates"], seed=GATE["bootstrap_seed"],
            alpha=1 - GATE["confidence"],
        ).row(0)
        supported = bool(ci.ci_high < -GATE["numerical_zero_tolerance"] and raw_ok)
        noninferior = bool(ci.ci_high < GATE["nll_noninferiority_margin"] - GATE["numerical_zero_tolerance"] and raw_ok)
        result.update(
            ci_low=float(ci.ci_low), ci_high=float(ci.ci_high),
            confidence=GATE["confidence"], bootstrap_replicates=replicates or GATE["bootstrap_replicates"],
            improvement_supported=supported, noninferiority_pass=noninferior,
            status="IMPROVEMENT_SUPPORTED" if supported else "NONINFERIOR" if noninferior else "NOT_SUPPORTED",
        )
    return result


def baseline_predictions(reg, year, *, head="win77", seeds=3):
    info = reg["baseline"]
    require(incumbent.file_sha(info["registration_path"]) == info["registration_file_sha"], "BASELINE_REGISTRATION_CHANGED")
    old = incumbent.validate_registration(info["registration_path"])
    require(old["registration_sha"] == info["registration_sha"], "BASELINE_REGISTRATION_DIFFERS")
    root = Path(old["artifact_root"])
    base = incumbent._eligible(pd.read_parquet(old["rows_path"]))
    target = base.loc[pd.to_datetime(base.race_date).dt.year.eq(year)].reset_index(drop=True)
    parts, audits = [], []
    for seed in range(1, seeds + 1):
        key = f"{head}/year={year}/seed={seed}"
        path = root / ("completed/" + key + ".json")
        require(incumbent.file_sha(path) == info["receipts"][key], "BASELINE_RECEIPT_CHANGED")
        done = read(path)
        require(done["receipt_sha"] == identity_sha({k: v for k, v in done.items() if k != "receipt_sha"}) and done["status"] == "COMPLETED" and done["registration_sha"] == old["registration_sha"] and done["job"] == {"head": head, "year": year, "seed": seed}, "BASELINE_JOB_INVALID")
        prefix = Path(done["output"])
        require(not prefix.is_absolute() and len(prefix.parts) == 3 and prefix.parts[0] == "attempts" and prefix.parts[1].isdigit() and prefix.parts[2] == "fit", "BASELINE_OUTPUT_PATH_INVALID")
        require(set(done["files"]) == {str(prefix / p) for p in incumbent.FIT_FILES}, "BASELINE_FILES_INVALID")
        for name, sha in done["files"].items():
            require(incumbent.file_sha(root / name) == sha, "BASELINE_ARTIFACT_CHANGED")
        directory = root / prefix
        manifest = read(directory / "manifest.json")
        numeric, categorical = incumbent.features_for(head)
        require(manifest["manifest_sha"] == identity_sha({k: v for k, v in manifest.items() if k != "manifest_sha"}) and manifest["registration_sha"] == old["registration_sha"] and manifest["job"] == done["job"] and manifest["features"] == numeric + categorical and manifest["params"] == {**incumbent.FIXED_PARAMS, "seed": seed} and manifest["rounds"] == 300 and manifest["training_cutoff"] == f"{year-1}-12-31", "BASELINE_MODEL_INVALID")
        saved = fields(pd.read_parquet(directory / "predictions.parquet"))
        expected = target.sort_values(KEYS).reset_index(drop=True)
        require(saved[FIELDS].equals(expected[FIELDS]), "BASELINE_TARGET_CHANGED")
        booster = lgb.Booster(model_file=str(directory / "model.txt"))
        require(booster.feature_name() == numeric + categorical and booster.current_iteration() == manifest["actual_iterations"], "BASELINE_BOOSTER_CHANGED")
        prediction = booster.predict(design_matrix(expected, manifest), num_threads=1)
        maximum = float(np.max(np.abs(prediction - saved.p_raw.to_numpy(float))))
        require(maximum <= 1e-12, "BASELINE_REPLAY_FAILED")
        parts.append(saved)
        audits.append({"job": done["job"], "receipt_sha": done["receipt_sha"], "native_max_abs_diff": maximum})
    return ensemble(parts, list(range(1, seeds + 1))), audits


def candidate_predictions(reg, arm, year, seeds):
    from . import runner

    parts, audits = [], []
    for seed in range(1, seeds + 1):
        job = {"arm": arm, "year": year, "seed": seed}
        done = runner.completed_job(reg, job, replay=True)
        require(done is not None, "CANDIDATE_FIT_MISSING")
        path = Path(reg["artifact_root"]) / done["output"] / "predictions.parquet"
        parts.append(pd.read_parquet(path))
        audits.append({"job": job, "receipt_sha": done["receipt_sha"], "native_replay_verified": True})
    return ensemble(parts, list(range(1, seeds + 1))), audits


def select(report, reg):
    eligible = []
    for arm, detail in report["arms"].items():
        per_year = detail["by_year"]
        good = (
            set(per_year) == {"2021", "2022", "2023"}
            and all(v["raw_quality_pass"] and v["sufficient_population"] for v in per_year.values())
            and detail["pooled"]["raw_quality_pass"] and detail["pooled"]["sufficient_population"]
            and sum(v["delta_nll"] < -GATE["numerical_zero_tolerance"] for v in per_year.values()) >= GATE["screen_improved_years"]
            and detail["pooled"]["delta_nll"] < -GATE["numerical_zero_tolerance"]
        )
        detail["screen_eligible"] = bool(good)
        if good:
            eligible.append(arm)
    if not eligible:
        return None
    best = min(report["arms"][a]["pooled"]["delta_nll"] for a in eligible)
    tied = [a for a in eligible if report["arms"][a]["pooled"]["delta_nll"] <= best + GATE["tie_tolerance"]]
    def tie_key(arm):
        data = reg["dataset"]["P" if arm == "PR" else arm]
        return (len(data["numeric"]) + len(data["categorical"]), int(arm == "PR"), ["P", "T", "PR"].index(arm))
    return min(tied, key=tie_key)


def overall_conclusion(confirm, final, selected_arm):
    """A good 2026 diagnostic never rescues a failed earlier confirmation."""
    if selected_arm is None:
        return {"status": "NO_SELECTION", "improvement_supported": False,
                "noninferiority_pass": False, "automatic_adoption": False}
    earlier, later = confirm["arms"][selected_arm], final["arms"][selected_arm]
    annual_raw = all(
        row["raw_quality_pass"] for detail in (earlier, later) for row in detail["by_year"].values()
    )
    supported = bool(earlier["pooled"]["improvement_supported"] and later["pooled"]["improvement_supported"] and annual_raw)
    noninferior = bool(earlier["pooled"]["noninferiority_pass"] and later["pooled"]["noninferiority_pass"] and annual_raw)
    return {
        "status": "RETROSPECTIVE_IMPROVEMENT_SUPPORTED" if supported else "RETROSPECTIVE_NONINFERIOR" if noninferior else "NOT_SUPPORTED",
        "improvement_supported": supported, "noninferiority_pass": noninferior,
        "confirm_improvement_pass": earlier["pooled"]["improvement_supported"],
        "final_diagnostic_improvement_pass": later["pooled"]["improvement_supported"],
        "all_year_raw_quality_pass": bool(annual_raw), "automatic_adoption": False,
        "prospective_improvement_proven": False, "historical_point_in_time_proven": False,
    }


def evaluate_stage(registration_path, stage, selection_path=None):
    from . import runner

    reg = runner.validate_registration(registration_path)
    require(reg.get("evaluation_gate") == GATE, "EVALUATION_GATE_CHANGED")
    require(stage in ("screen", "confirm", "final"), "STAGE_INVALID")
    spec = reg["stages"][stage]
    if stage == "screen":
        arms = spec["arms"]
    else:
        choice = runner.selection(reg, selection_path)
        screen_path = Path(reg["artifact_root"]) / "evaluation/screen/report.json"
        screen = read(screen_path)
        require(
            choice.get("screen_report_file_sha") == incumbent.file_sha(screen_path)
            and screen.get("report_sha") == identity_sha({k: v for k, v in screen.items() if k != "report_sha"})
            and screen.get("registration_sha") == reg["registration_sha"]
            and screen.get("selected_arm") == choice["selected_arm"]
            and choice.get("gate") == GATE,
            "SELECTION_SCREEN_BINDING_CHANGED",
        )
        arms = [choice["selected_arm"]]
    arms = [arm for arm in arms if arm is not None]
    store = ArtifactStore(reg["artifact_root"])
    result = {"status": "SCORED" if arms else "NO_SELECTION", "stage": stage,
              "registration_sha": reg["registration_sha"], "gate": GATE, "arms": {}, "fit_audit": [],
              "baseline_audit": [], "historical_revised": True, "prospective_roi_proven": False,
              "automatic_adoption": False}
    references, all_references = {}, []
    for year in spec["years"] if arms else []:
        references[year], audits = baseline_predictions(reg, year, seeds=spec["seeds"])
        all_references.append(references[year])
        result["baseline_audit"].extend(audits)
    ensembles = {}
    for arm in arms:
        by_year, parts = {}, []
        for year in spec["years"]:
            frame, audits = candidate_predictions(reg, arm, year, spec["seeds"])
            parts.append(frame)
            result["fit_audit"].extend(audits)
            by_year[str(year)] = compare(frame, references[year], bootstrap=stage != "screen")
        combined = pd.concat(parts, ignore_index=True)
        control = pd.concat(all_references, ignore_index=True)
        ensembles[arm] = combined
        detail = {"by_year": by_year, "pooled": compare(combined, control, bootstrap=stage != "screen")}
        result["arms"][arm] = detail
        store.write_parquet(f"evaluation/{stage}/{arm}-ensemble.parquet", combined)
    if stage == "screen":
        chosen = select(result, reg)
        result["selected_arm"] = chosen
        result["period_effect_PR_minus_P"] = compare(ensembles["PR"], ensembles["P"], bootstrap=False)
    if stage == "final" and arms:
        reference100, audits = baseline_predictions(reg, 2026, head="win100", seeds=15)
        result["secondary_100"] = compare(ensembles[arms[0]], reference100, bootstrap=True)
        result["baseline_audit"].extend(audits)
        result["secondary_100"]["selection_input"] = False
    if stage == "final":
        confirm = read(store.path("evaluation/confirm/report.json"))
        require(
            confirm.get("report_sha") == identity_sha({k: v for k, v in confirm.items() if k != "report_sha"})
            and confirm.get("registration_sha") == reg["registration_sha"]
            and confirm.get("gate") == GATE,
            "CONFIRMATION_REPORT_CHANGED",
        )
        result["overall_conclusion"] = overall_conclusion(confirm, result, arms[0] if arms else None)
    if arms:
        store.write_parquet(f"evaluation/{stage}/control-ensemble.parquet", pd.concat(all_references, ignore_index=True))
    result["report_sha"] = identity_sha(result)
    report_path = store.write_json(f"evaluation/{stage}/report.json", result)
    if stage == "screen":
        choice = {"registration_sha": reg["registration_sha"], "selected_arm": chosen,
                  "screen_report_file_sha": incumbent.file_sha(report_path),
                  "gate": GATE, "decision_at": dt.datetime.now(dt.UTC).isoformat(),
                  "selection_uses_2026": False}
        if store.path("selection.json").exists():
            existing = runner.selection(reg, store.path("selection.json"))
            require(all(existing.get(k) == v for k, v in choice.items() if k != "decision_at"), "SELECTION_REPLAY_CHANGED")
        else:
            choice["selection_sha"] = identity_sha(choice)
            store.write_json("selection.json", choice)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("screen", "confirm", "final"))
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args(argv)
    result = evaluate_stage(args.registration, args.stage, args.selection)
    print(json.dumps({"status": result["status"], "stage": result["stage"],
                      "selected_arm": result.get("selected_arm"), "report_sha": result["report_sha"]}))


if __name__ == "__main__":
    main()
