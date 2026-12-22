"""One fixed annual nonlinear q/ability calibrator versus a matched linear control."""
# ruff: noqa: E402 -- numerical thread limits must precede imports.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT/"artifacts/151-roi-prediction-ablation/comparison/predictions.parquet"
POPULATION = SOURCE.with_name("summary.json")
RAW_ROWS = ROOT/"artifacts/market_ev/rows_2007.parquet"
INVENTORY = ROOT/"artifacts/highhit-nonlinear-market-inventory-20261107/inventory.json"
PLAN = ROOT/"docs/plan/highhit-nonlinear-market-20261107.md"
BASE_METRICS = ROOT/"scripts/roi_explore/highhit_20261107/metrics.py"
_spec = importlib.util.spec_from_file_location("highhit_nonlinear_base_metrics", BASE_METRICS)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

MODELS = {"linear": ("a", "c"), "nonlinear": ("a", "c", "c_squared", "a_times_c", "a_squared")}
EVAL_YEARS = (2024, 2025, 2026)
BOOTSTRAP = {"b": 40000, "seed": 20261107, "alpha": .05/55}
L2 = .01
BOUNDS = (-5., 5.)
OPTIONS = {"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8}
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]
INPUT_COLUMNS = [*KEYS, "race_date", "horse_number", "year", "field_size", "won", "odds", "q", "p_pred_preweight"]
RAW_COLUMNS = [*KEYS, "race_date", "horse_number", "year", "field_size", "won", "odds", "race_ok", "dead_heat"]


def save_frame(path, frame):
    with Path(path).open("xb") as handle:
        frame.to_parquet(handle, index=False)


def frame_digest(frame, columns):
    payload = frame[columns].to_json(orient="split", index=False, double_precision=15)
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_inventory(protocol):
    inventory = json.loads(INVENTORY.read_text())
    if (inventory["status"] != "PASS_FOR_FINITE_EXPLORATORY_DESIGN"
            or len(inventory["sixmix_cache_records"]) != 30 or len(inventory["sixmix_coefficient_records"]) != 30
            or inventory["base_input"]["original_sixmix_control_max_absolute_error"] > 1e-12):
        raise ValueError("Original six-member provenance inventory differs")
    bindings = {str((Path(name) if Path(name).is_absolute() else ROOT/name).resolve()): value
                for name, value in protocol["inputs_and_source_sha256"].items()}
    if bindings.get(str(SOURCE.resolve())) != inventory["input_sha256"].get(str(SOURCE.relative_to(ROOT))):
        raise ValueError("Current source does not match the inventoried original six-member parity bytes")
    provenance = []
    for record in inventory["sixmix_cache_records"]:
        if not record["oof_sufficient"] or record["oof_pred_through"] >= f"{record['year']}-01-01":
            raise ValueError("Base calibrator cutoff is not prior to its prediction year")
        prefix = ROOT/"artifacts/130-mixture-preweight-walkforward"
        for folder, expected in (("cache", record["cache_sha256"]), ("receipts", record["receipt_sha256"])):
            path = prefix/folder/f"{record['member']}-{record['year']}.{'pkl' if folder == 'cache' else 'json'}"
            if bindings.get(str(path.resolve())) != expected:
                raise ValueError("Original base cache and receipt must be frozen at verified bytes")
            provenance.append(str(path.relative_to(ROOT)))
    for record in inventory["sixmix_coefficient_records"]:
        if record["fit_last_day"] >= f"{record['year']}-01-01" or not record["exact_original130_coefficients"]:
            raise ValueError("Base correction fit is not prior")
        branch, seed = record["member"].split("-")
        folder = "125-joint-residual-stack" if branch == "joint" else "118-anchor-gap-recheck"
        for filename, expected in (("coefficients.json", record["coefficient_body_sha256"]),
                                   ("coefficients-receipt.json", record["receipt_sha256"])):
            path = ROOT/"artifacts"/folder/f"seed-{seed}"/filename
            if bindings.get(str(path.resolve())) != expected:
                raise ValueError("Original base correction and receipt must be frozen")
            provenance.append(str(path.relative_to(ROOT)))
    return {"cache_cutoffs_checked": 30, "annual_correction_cutoffs_checked": 30,
            "frozen_base_paths": sorted(set(provenance)), "p_mev_used_as_feature": False,
            "original_native_booster_bytes_replayed": False,
            "limitation": "Original annual caches/receipts and source cutoffs are preserved; original booster bytes are not newly available."}


def prepare(source, raw, population):
    frame = source[INPUT_COLUMNS].copy()
    if frame.empty or frame.isna().any().any() or frame.duplicated(KEYS).any() or frame.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("Invalid original starter identities")
    frame.race_date = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    if (not frame.race_id.str.fullmatch(r"\d{12}").all() or not frame.race_date.between("2022-01-01", "2026-06-26").all()
            or not np.array_equal(pd.to_datetime(frame.race_date).dt.year.to_numpy(), frame.year.to_numpy())):
        raise ValueError("Original date/ID scope differs")
    grouped = frame.groupby("race_id")
    if (not grouped.size().eq(grouped.field_size.first()).all() or grouped.field_size.nunique().ne(1).any()
            or grouped.race_date.nunique().ne(1).any() or not grouped.won.sum().eq(1).all()
            or not frame.won.isin([0, 1, False, True]).all()):
        raise ValueError("Original full field or teacher cardinality differs")
    pop = population["population"]
    if (len(frame) != pop["evaluation_rows"] or frame.race_id.nunique() != pop["evaluation_races"]
            or frame.race_date.nunique() != pop["evaluation_days"]
            or frame.race_date.min() != pop["evaluation_from"] or frame.race_date.max() != pop["evaluation_through"]):
        raise ValueError("Original full population metadata differs")
    values = frame[["odds", "q", "p_pred_preweight"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values <= 0).any() or (frame.odds < 1).any()
            or (frame[["q", "p_pred_preweight"]] > 1).any().any()
            or not np.allclose(frame.odds.to_numpy()*100, np.round(frame.odds.to_numpy()*100), rtol=0, atol=1e-6)):
        raise ValueError("Original prices/probabilities invalid")
    if not np.allclose(grouped[["q", "p_pred_preweight"]].sum().to_numpy(), 1, rtol=0, atol=1e-12):
        raise ValueError("Original q/ability probabilities do not sum to one")
    original = raw.loc[raw.race_id.isin(frame.race_id), RAW_COLUMNS].copy()
    original.race_date = pd.to_datetime(original.race_date).dt.strftime("%Y-%m-%d")
    if (original.duplicated(KEYS).any() or len(original) != len(frame)
            or set(map(tuple, original[KEYS].to_numpy())) != set(map(tuple, frame[KEYS].to_numpy()))
            or not original.race_ok.all() or original.dead_heat.any()):
        raise ValueError("Original raw field or source eligibility differs")
    joined = frame.merge(original, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_raw"))
    for column in ("race_date", "horse_number", "year", "field_size", "won", "odds"):
        if not np.array_equal(joined[column].to_numpy(), joined[f"{column}_raw"].to_numpy()):
            raise ValueError(f"Original teacher or source field differs:{column}")
    frame = frame.sort_values(ORDER).reset_index(drop=True)
    inverse = 1/frame.odds
    overround = inverse.groupby(frame.race_id).transform("sum")
    if not np.allclose(frame.q.to_numpy(), (inverse/overround).to_numpy(), rtol=0, atol=1e-12):
        raise ValueError("Market q does not reconstruct from saved prices")
    frame = frame.rename(columns={"field_size": "n", "won": "y_win", "odds": "closing_win_odds", "p_pred_preweight": "p_ability"})
    frame["y_win"] = frame.y_win.astype(int)
    frame["market_overround"], frame["price_consistent"] = overround.to_numpy(), overround.to_numpy() >= 1.
    frame["win_return_yen"] = np.round(frame.closing_win_odds*100)*frame.y_win
    a = np.log(frame.q.to_numpy(float))
    c = np.log(frame.p_ability.to_numpy(float)/frame.q.to_numpy(float))
    for name, values in zip(MODELS["nonlinear"], (a, c, c*c, a*c, a*a), strict=True):
        frame[name] = values
    return frame


def segments(frame):
    rid = frame.race_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])
    if len(starts) != frame.race_id.nunique():
        raise ValueError("Whole race rows must be contiguous")
    codes = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(frame)]))
    return starts, codes


def probabilities(theta, x, offset, starts, codes):
    scores = offset+x@theta
    centered = scores-np.maximum.reduceat(scores, starts)[codes]
    logp = centered-np.log(np.add.reduceat(np.exp(centered), starts))[codes]
    return np.exp(logp), logp


def objective(theta, x, offset, y, starts, codes):
    p, logp = probabilities(theta, x, offset, starts, codes)
    races = len(starts)
    loss = -float(logp[y == 1].sum())/races+L2*float(theta@theta)/2
    gradient = x.T@(p-y)/races+L2*theta
    return loss, gradient


def feature_statistics(train):
    x = train[list(MODELS["nonlinear"])].to_numpy(float)
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=0)
    zero = sd == 0
    sd[zero] = 1.
    return {"mean": mean.tolist(), "std": sd.tolist(), "zero_std": zero.tolist(), "ddof": 0}


def fit_calibrator(train, model, shared_statistics):
    names = MODELS[model]
    k = len(names)
    mean = np.array(shared_statistics["mean"][:k])
    sd = np.array(shared_statistics["std"][:k])
    x = (train[list(names)].to_numpy(float)-mean)/sd
    offset, y = np.log(train.q.to_numpy(float)), train.y_win.to_numpy(float)
    starts, codes = segments(train)
    if not np.add.reduceat(y, starts).tolist() == [1]*len(starts):
        raise ValueError("Training requires exactly one winner per complete race")
    started = time.monotonic()
    result = minimize(objective, np.zeros(k), args=(x, offset, y, starts, codes), method="L-BFGS-B", jac=True,
                      bounds=[BOUNDS]*k, options=OPTIONS)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Fixed calibrator did not converge:{model}:{result.message}")
    value, gradient = objective(result.x, x, offset, y, starts, codes)
    projected = result.x-np.clip(result.x-gradient, BOUNDS[0], BOUNDS[1])
    if not np.isclose(result.fun, value, rtol=0, atol=1e-12) or not np.allclose(result.jac, gradient, rtol=0, atol=1e-12):
        raise ValueError("Saved optimizer objective/gradient inconsistent")
    return {"model": model, "feature_order": list(names), "mean": mean.tolist(), "std": sd.tolist(),
            "zero_std": shared_statistics["zero_std"][:k], "ddof": 0, "theta": result.x.tolist(),
            "offset": "fixed log(q)", "l2": L2, "initial": [0.]*k, "bounds": [list(BOUNDS)]*k,
            "options": OPTIONS, "optimizer": {"success": bool(result.success), "status": int(result.status),
                                               "message": str(result.message), "iterations": int(result.nit),
                                               "evaluations": int(result.nfev), "objective": value,
                                               "gradient": gradient.tolist(), "projected_gradient": projected.tolist(),
                                               "projected_gradient_inf": float(np.abs(projected).max()),
                                               "at_lower_bound": (result.x == BOUNDS[0]).tolist(),
                                               "at_upper_bound": (result.x == BOUNDS[1]).tolist(),
                                               "elapsed_seconds": time.monotonic()-started},
            "train_from": str(train.race_date.min()), "train_through": str(train.race_date.max()),
            "train_rows": len(train), "train_races": int(train.race_id.nunique()),
            "train_identity_sha256": frame_digest(train, [*KEYS, "race_date"]),
            "train_feature_and_teacher_sha256": frame_digest(train, [*KEYS, "q", "p_ability", "y_win"])}


def apply_calibrator(frame, record):
    x = (frame[record["feature_order"]].to_numpy(float)-np.asarray(record["mean"]))/np.asarray(record["std"])
    starts, codes = segments(frame)
    p, _ = probabilities(np.asarray(record["theta"]), x, np.log(frame.q.to_numpy(float)), starts, codes)
    if (not np.isfinite(p).all() or (p <= 0).any() or (p > 1).any()
            or not np.allclose(np.add.reduceat(p, starts), 1, rtol=0, atol=1e-12)):
        raise ValueError("Applied calibrator does not produce finite normalized probabilities")
    return p


def annual_predictions(prepared, out=None, years=EVAL_YEARS):
    valid = prepared.loc[prepared.price_consistent].sort_values(ORDER).reset_index(drop=True)
    evaluated, records = [], []
    for year in years:
        train = valid.loc[valid.year.ge(2022) & valid.year.lt(year)].copy()
        test = valid.loc[valid.year.eq(year)].copy()
        if (train.empty or test.empty or sorted(train.year.unique()) != list(range(2022, year))
                or train.race_date.max() >= f"{year}-01-01" or train.race_date.max() >= test.race_date.min()):
            raise ValueError("Annual calibrator cutoff or warmup population differs")
        shared = feature_statistics(train)
        fitted = {}
        for model in MODELS:
            record = fit_calibrator(train, model, shared)
            record.update({"year": int(year), "apply_from": str(test.race_date.min()), "apply_through": str(test.race_date.max()),
                           "apply_rows": len(test), "apply_races": int(test.race_id.nunique())})
            test[f"p_{model}"] = apply_calibrator(test, record)
            fitted[model] = record
            records.append(record)
            if out is not None:
                directory = Path(out)/"models"/f"year_{year}"
                directory.mkdir(parents=True, exist_ok=True)
                base.write_json(directory/f"{model}.json", record)
        for key in ("mean", "std", "zero_std"):
            if fitted["linear"][key] != fitted["nonlinear"][key][:2]:
                raise ValueError("Linear feature statistics differ across the two calibrators")
        evaluated.append(test)
    return pd.concat(evaluated, ignore_index=True), records


def quality(frame, probability):
    if frame.empty:
        return {"n": 0, "races": 0, "days": 0, "winner_nll": None, "binary_logloss": None, "brier": None, "ece20": None}
    p, y = frame[probability].to_numpy(float), frame.y_win.to_numpy(float)
    c = np.clip(p, 1e-15, 1-1e-15)
    bins = np.minimum((p*20).astype(int), 19)
    return {"n": len(frame), "races": int(frame.race_id.nunique()), "days": int(frame.race_date.nunique()),
            "winner_nll": float(-np.log(p[y == 1]).mean()),
            "binary_logloss": float(-(y*np.log(c)+(1-y)*np.log1p(-c)).mean()),
            "brier": float(np.square(p-y).mean()), "ece20": float(np.abs(np.bincount(bins, weights=y-p, minlength=20)).sum()/len(frame))}


def selectors():
    for model in MODELS:
        for probability in (.2, .3, .4):
            for ev in (1., 1.1, 1.2):
                yield f"{model}__win_ge_{round(probability*100):03d}__ev_ge_{round(ev*100):03d}", model, probability, ev


def select_bets(frame):
    rows = []
    for name, model, probability, ev in selectors():
        p = frame[f"p_{model}"]
        selected = frame.loc[p.ge(probability) & (p*frame.closing_win_odds).ge(ev)]
        bets = selected[ORDER+["horse_id", "n", "closing_win_odds"]].copy()
        bets["policy"], bets["model"] = name, model
        bets["probability_threshold"], bets["ev_threshold"] = probability, ev
        bets["p"] = selected[f"p_{model}"].to_numpy(float)
        bets["ev"] = bets.p.to_numpy()*bets.closing_win_odds.to_numpy()
        bets["hit"], bets["return_yen"], bets["stake_yen"] = selected.y_win.to_numpy(int), selected.win_return_yen.to_numpy(float), 100
        rows.append(bets)
    return pd.concat(rows, ignore_index=True).sort_values(["policy"]+ORDER).reset_index(drop=True)


def gate(full, recent):
    def points(row):
        return {"roi_point_gt_one": row["roi"] is not None and row["roi"] > 1,
                "n_at_least_300": row["n"] >= 300, "purchase_days_at_least_50": row["days"] >= 50,
                "race_coverage_at_least_10pct": row["race_coverage"] is not None and row["race_coverage"] >= .1,
                "observed_hit_rate_at_least_20pct": row["hit_rate"] is not None and row["hit_rate"] >= .2}
    whole, later = points(full), points(recent)
    ci = full["intervals"]["roi"]["ci"]
    whole["multiplicity_roi_lower_gt_one"] = ci is not None and ci[0] > 1
    return {"all_period": whole, "recent_period": later, "historical_candidate": all(whole.values()) and all(later.values()),
            "can_adopt": False, "eligible_for_verdict": False}


def evaluate(frame, b=40000, seed=20261107, alpha=.05/55):
    bets = select_bets(frame)
    days = sorted(frame.race_date.unique())
    weights = base.draws(days, b, seed)
    policies, periods, annual, daily_rows, decisions = [], [], [], [], []
    for name, model, probability, ev in selectors():
        selected = bets.loc[bets.policy.eq(name)]
        row = {"policy": name, "model": model, "probability_threshold": probability, "ev_threshold": ev,
               **base.account(selected, frame)}
        daily = selected.assign(count=1, p_sum=selected.p, gap_sum=selected.hit-selected.p)
        columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
        matrix = base.daily_matrix(daily, days, columns)
        count, hit, _, gap, returns = (weights@matrix).T
        row["intervals"] = {"roi": base.ratio_ci(returns, count*100, alpha),
                            "hit_rate": base.ratio_ci(hit, count, alpha), "gap": base.ratio_ci(gap, count, alpha)}
        daily_rows += [{"policy": name, "model": model, "race_date": str(day), **dict(zip(columns, value.tolist(), strict=True))}
                       for day, value in zip(days, matrix, strict=True)]
        recent = None
        for label, mask in (("all", np.ones(len(frame), dtype=bool)), ("early_2024", frame.year.eq(2024)),
                            ("recent_2025_2026", frame.year.ge(2025))):
            universe = frame.loc[mask]
            part = selected.loc[selected.race_id.isin(universe.race_id)]
            value = {"policy": name, "model": model, "period": label, **base.account(part, universe)}
            periods.append(value)
            if label == "recent_2025_2026":
                recent = value
        decisions.append({"policy": name, "model": model, **gate(row, recent)})
        for year in sorted(frame.year.unique()):
            universe = frame.loc[frame.year.eq(year)]
            part = selected.loc[selected.race_date.str.startswith(str(year))]
            annual.append({"policy": name, "model": model, "year": int(year), **base.account(part, universe)})
        policies.append(row)
    winners = frame.loc[frame.y_win.eq(1), ["race_id", "race_date", "p_linear", "p_nonlinear"]].copy()
    winners["loss_difference"] = np.log(winners.p_linear)-np.log(winners.p_nonlinear)
    winners["race_count"] = 1
    nll_days = winners.groupby("race_date", sort=True)[["loss_difference", "race_count"]].sum().reindex(days).reset_index()
    nll_boot = weights@nll_days[["loss_difference", "race_count"]].to_numpy(float)
    nll_interval = base.ratio_ci(nll_boot[:, 0], nll_boot[:, 1], alpha)
    difference = float(winners.loss_difference.mean())
    accuracy_supported = bool(difference < 0 and nll_interval["ci"] is not None and nll_interval["ci"][1] < 0)
    references = {"q": quality(frame, "q"), "raw_ability": quality(frame, "p_ability")}
    summary = {"scope": "One finite previously observed historical calibration screen; not live-price or untouched confirmation",
               "cohort": {"rows": len(frame), "races": int(frame.race_id.nunique()), "days": len(days),
                          "from": str(frame.race_date.min()), "through": str(frame.race_date.max())},
               "model_quality": {model: quality(frame, f"p_{model}") for model in MODELS},
               "annual_quality": [{"year": int(year), "models": {model: quality(part, f"p_{model}") for model in MODELS},
                                   "references": {"q": quality(part, "q"), "raw_ability": quality(part, "p_ability")}}
                                  for year, part in frame.groupby("year", sort=True)],
               "recent_quality": {"models": {model: quality(frame.loc[frame.year.ge(2025)], f"p_{model}") for model in MODELS},
                                  "references": {"q": quality(frame.loc[frame.year.ge(2025)], "q"),
                                                 "raw_ability": quality(frame.loc[frame.year.ge(2025)], "p_ability")}},
               "references": references,
               "paired_nll": {"difference_nonlinear_minus_linear": difference, "interval": nll_interval,
                              "nonlinear_accuracy_supported": accuracy_supported,
                              "bootstrap_ratio": "day loss-difference sum / day race count"},
               "policies": policies, "bootstrap": {"b": b, "seed": seed, "alpha": alpha,
                                                   "family": "18 policies x ROI/hit_rate/gap plus paired NLL = 55"},
               "price_basis": "stored closing win odds proxy; not executable pre-race quotes or official payout",
               "original_provenance_limitations_inherited": True, "p_mev_used_as_feature": False,
               "can_adopt": False, "new_booster_fits": 0,
               "ordering": ORDER, "ordering_caveat": "within-day race_id order is not verified post time"}
    decision = {"status": "PASS", "cells": decisions, "nonlinear_accuracy_supported": accuracy_supported,
                "any_historical_candidate": any(row["historical_candidate"] for row in decisions),
                "nonlinear_joint_target_supported": accuracy_supported and any(row["historical_candidate"] and row["model"] == "nonlinear" for row in decisions),
                "can_adopt": False, "eligible_for_verdict": False}
    return summary, bets, pd.DataFrame(daily_rows), periods, annual, nll_days, decision


def verify_protocol(protocol):
    if protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("Bootstrap differs from fixed 40000 / 20261107 / 55-family specification")
    bound = set()
    for name, expected in protocol["inputs_and_source_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT/name
        if base.sha(path) != expected:
            raise ValueError(f"Frozen binding changed:{name}")
        bound.add(path.resolve())
    if not {p.resolve() for p in (SOURCE, POPULATION, RAW_ROWS, INVENTORY, PLAN, BASE_METRICS, Path(__file__))}.issubset(bound):
        raise ValueError("Input, source, population, raw source, inventory and plan must be frozen")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("New immutable output directory required")
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    provenance = verify_inventory(protocol)
    prepared = prepare(pd.read_parquet(SOURCE, columns=INPUT_COLUMNS), pd.read_parquet(RAW_ROWS, columns=RAW_COLUMNS), json.loads(POPULATION.read_text()))
    args.out.mkdir(parents=True, exist_ok=False)
    save_frame(args.out/"prepared.parquet", prepared)
    excluded = prepared.loc[~prepared.price_consistent, ["race_id", "race_date", "n", "market_overround"]].drop_duplicates("race_id")
    save_frame(args.out/"excluded-price-races.parquet", excluded)
    predictions, models = annual_predictions(prepared, args.out)
    if len(models) != 6:
        raise ValueError("Exactly six small calibrator fits were registered")
    base.write_json(args.out/"fit-ledger.json", {"main_small_calibrator_fits": len(models), "new_booster_fits": 0,
                                               "records": [{"model": row["model"], "year": row["year"]} for row in models]})
    save_frame(args.out/"predictions.parquet", predictions)
    summary, bets, daily, periods, annual, nll_days, decision = evaluate(predictions, **BOOTSTRAP)
    summary.update({"source_protocol_sha256": base.sha(args.protocol), "provenance": provenance,
                    "main_small_calibrator_fits": len(models), "original_rows": len(prepared),
                    "original_races": int(prepared.race_id.nunique()), "price_excluded_races": len(excluded)})
    for name, frame in (("policy-bets.parquet", bets), ("policy-days.parquet", daily), ("nll-days.parquet", nll_days)):
        save_frame(args.out/name, frame)
    for name, value in (("summary.json", summary), ("periods.json", periods), ("annual.json", annual), ("decision.json", decision)):
        base.write_json(args.out/name, value)
    verify_protocol(protocol)
    base.write_json(args.out/"files-sha256.json", {str(path.relative_to(args.out)): base.sha(path) for path in sorted(args.out.rglob("*")) if path.is_file()})
    print(json.dumps({"status": "PASS", "small_calibrator_fits": len(models), "new_booster_fits": 0,
                      "eval_races": summary["cohort"]["races"], "historical_candidates": sum(row["historical_candidate"] for row in decision["cells"]),
                      "nonlinear_joint_target_supported": decision["nonlinear_joint_target_supported"], "can_adopt": False}))


if __name__ == "__main__":
    main()
