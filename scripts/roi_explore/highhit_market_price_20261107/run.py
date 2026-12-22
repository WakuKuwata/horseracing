"""Fixed high-hit price intersections for saved annual market-aware models; no fitting."""
# ruff: noqa: E402 -- thread limits must precede numerical imports.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "artifacts/151-roi-prediction-ablation/comparison/predictions.parquet"
COEFFICIENTS = SOURCE.with_name("summary.json")
RAW_ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
BASE_METRICS = ROOT / "scripts/roi_explore/highhit_20261107/metrics.py"
SPEC = importlib.util.spec_from_file_location("highhit_market_price_base", BASE_METRICS)
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)

MODELS = {"roi_only": ("q", "p_mev"), "plus_prediction": ("q", "p_mev", "p_pred_preweight")}
P_THRESHOLDS = (.2, .3, .4)
EV_THRESHOLDS = (1., 1.1, 1.2)
BOOTSTRAP = {"b": 40000, "seed": 20261107, "alpha": .05 / 54}
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]
PRICE_BASIS = "saved completed-race closing win odds proxy; not a contemporaneous executable quote"
RAW_COLUMNS = [*KEYS, "race_date", "year", "horse_number", "field_size", "won", "odds", "race_ok", "dead_heat"]


def validate_identity(frame):
    required = {*KEYS, *ORDER, "year", "field_size", "won", "odds", "q", "p_mev", "p_pred_preweight", *MODELS}
    if frame.empty or not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Missing saved market-model identity or probabilities")
    if frame.duplicated(KEYS).any() or frame.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("Duplicate saved started key or horse number")
    if not frame.race_id.astype(str).str.fullmatch(r"\d{12}").all():
        raise ValueError("Invalid race IDs")
    g = frame.groupby("race_id", sort=False)
    if not g.size().eq(g.field_size.first()).all() or g.field_size.nunique().ne(1).any():
        raise ValueError("Incomplete saved field")
    if g.race_date.nunique().ne(1).any() or g.year.nunique().ne(1).any():
        raise ValueError("Mixed race date/year")
    if not frame.won.isin([0, 1, False, True]).all() or not g.won.sum().eq(1).all():
        raise ValueError("Incomplete or tied saved winner labels")
    dates = pd.to_datetime(frame.race_date, errors="raise")
    if (not np.array_equal(dates.dt.year.to_numpy(), frame.year.to_numpy())
            or not dates.between("2022-01-01", "2026-06-26").all()):
        raise ValueError("Saved model dates outside fixed historical evaluation")
    price = frame.odds.to_numpy(float)
    if (not np.isfinite(price).all() or (price < 1).any()
            or not np.allclose(price*100, np.round(price*100), rtol=0, atol=1e-6)):
        raise ValueError("Invalid saved whole-yen closing prices")
    for column in ("q", "p_mev", "p_pred_preweight", *MODELS):
        values = frame[column].to_numpy(float)
        if not np.isfinite(values).all() or (values <= 0).any() or (values > 1).any():
            raise ValueError(f"Invalid saved component/model probability: {column}")
    for column in ("q", "p_pred_preweight", *MODELS):
        if not np.allclose(g[column].sum().to_numpy(), 1., rtol=0, atol=1e-8):
            raise ValueError(f"Saved probability sum is not one: {column}")


def prepare(source, metadata, raw_rows):
    """Verify saved fields, labels, market inputs and annual coefficient reconstruction."""
    validate_identity(source)
    population = metadata["population"]
    if (population["evaluation_rows"] != len(source)
            or population["evaluation_races"] != source.race_id.nunique()
            or population["evaluation_days"] != source.race_date.nunique()
            or population["evaluation_from"] != str(source.race_date.min())
            or population["evaluation_through"] != str(source.race_date.max())):
        raise ValueError("Original saved population metadata differs")
    frame = source[[*KEYS, "race_date", "horse_number", "year", "field_size", "won", "odds",
                    "q", "p_mev", "p_pred_preweight", *MODELS]].copy()
    frame.race_date = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    raw = raw_rows.loc[raw_rows.race_id.isin(frame.race_id), RAW_COLUMNS].copy()
    raw.race_date = pd.to_datetime(raw.race_date).dt.strftime("%Y-%m-%d")
    if raw.duplicated(KEYS).any() or len(raw) != len(frame):
        raise ValueError("Raw source field is incomplete or duplicated")
    if set(map(tuple, raw[KEYS].to_numpy())) != set(map(tuple, frame[KEYS].to_numpy())):
        raise ValueError("Raw source field keys differ")
    if not raw.race_ok.all() or raw.dead_heat.any():
        raise ValueError("Original 151 population contains invalid/tied source race")
    joined = frame.merge(raw, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_raw"))
    for column in ("race_date", "horse_number", "year", "field_size", "won", "odds"):
        if not np.array_equal(joined[column].to_numpy(), joined[f"{column}_raw"].to_numpy()):
            raise ValueError(f"Saved source identity, teacher or odds differ: {column}")
    frame = frame.sort_values(ORDER).reset_index(drop=True)
    inverse = 1/frame.odds.to_numpy(float)
    total = pd.Series(inverse).groupby(frame.race_id, sort=False).transform("sum").to_numpy(float)
    if not np.allclose(frame.q.to_numpy(float), inverse/total, rtol=0, atol=1e-12):
        raise ValueError("Saved q differs from whole-field normalized inverse prices")
    reconstruction = {}
    for year, part in frame.groupby("year", sort=True):
        yearly = metadata["coefficients"].get(str(int(year)))
        if yearly is None:
            raise ValueError("Missing annual coefficients")
        reconstruction[str(int(year))] = {}
        for model, columns in MODELS.items():
            record = yearly[model]
            if (record.get("converged") is not True or record["fit_through"] >= f"{int(year)}-01-01"
                    or record["fit_from"] > record["fit_through"]):
                raise ValueError("Annual coefficients use future data or did not converge")
            if (record["score_from"] != part.race_date.min()
                    or record["score_through"] != part.race_date.max()):
                raise ValueError("Saved annual scoring date metadata differs")
            if set(record["coefficients"]) != set(columns):
                raise ValueError("Unexpected annual coefficient components")
            theta = np.array([record["coefficients"][column] for column in columns], dtype=float)
            if not np.isfinite(theta).all() or (theta < 0).any() or (theta > 5).any():
                raise ValueError("Annual coefficients outside original fixed bounds")
            score = np.log(part[list(columns)].to_numpy(float)) @ theta
            series = pd.Series(score, index=part.index)
            maximum = series.groupby(part.race_id, sort=False).transform("max")
            exponential = np.exp(series-maximum)
            rebuilt = exponential/exponential.groupby(part.race_id, sort=False).transform("sum")
            maximum_error = float(np.max(np.abs(rebuilt.to_numpy()-part[model].to_numpy(float))))
            if maximum_error > 1e-12:
                raise ValueError("Saved annual softmax probabilities do not reproduce")
            reconstruction[str(int(year))][model] = {"maximum_absolute_error": maximum_error,
                                                    "fit_from": record["fit_from"],
                                                    "fit_through": record["fit_through"], "converged": True}
    frame = frame.rename(columns={"field_size": "n", "won": "y_win", "odds": "closing_win_odds",
                                  **{model: f"p_{model}" for model in MODELS}})
    frame["y_win"] = frame.y_win.astype(int)
    frame["market_overround"] = total
    frame["price_consistent"] = total >= 1.
    frame["price_anomaly"] = ~frame.price_consistent
    frame["win_return_yen"] = np.round(frame.closing_win_odds.to_numpy(float)*100)*frame.y_win.to_numpy(int)
    for model in MODELS:
        frame[f"ev_{model}"] = frame[f"p_{model}"]*frame.closing_win_odds
    frame["price_basis"] = PRICE_BASIS
    return frame, reconstruction


def selectors():
    for model in MODELS:
        for probability in P_THRESHOLDS:
            for ev in EV_THRESHOLDS:
                yield f"{model}__win_ge_{round(probability*100):03d}__ev_ge_{round(ev*100):03d}", model, probability, ev


def select_bets(frame, cohort):
    rows = []
    for name, model, probability, ev in selectors():
        selected = frame.loc[frame[f"p_{model}"].ge(probability) & frame[f"ev_{model}"].ge(ev)]
        bets = selected[ORDER + ["horse_id", "n", "closing_win_odds", "market_overround"]].copy()
        bets["policy"], bets["model"], bets["cohort"] = name, model, cohort
        bets["probability_threshold"], bets["ev_threshold"] = probability, ev
        bets["p"] = selected[f"p_{model}"].to_numpy(float)
        bets["ev"] = selected[f"ev_{model}"].to_numpy(float)
        bets["hit"] = selected.y_win.to_numpy(int)
        bets["stake_yen"] = 100
        bets["return_yen"] = selected.win_return_yen.to_numpy(float)
        rows.append(bets)
    return pd.concat(rows, ignore_index=True).sort_values(["policy"]+ORDER).reset_index(drop=True)


def quality(frame, model):
    if frame.empty:
        return {"n": 0, "races": 0, "days": 0, "mean_p": None, "hit_rate": None,
                "binary_logloss": None, "brier": None, "ece_20_equal_width": None}
    p, y = frame[f"p_{model}"].to_numpy(float), frame.y_win.to_numpy(float)
    c = np.clip(p, 1e-15, 1-1e-15)
    bins = np.minimum((p*20).astype(int), 19)
    gap = np.bincount(bins, weights=y-p, minlength=20)
    return {"n": len(frame), "races": int(frame.race_id.nunique()), "days": int(frame.race_date.nunique()),
            "mean_p": float(p.mean()), "hit_rate": float(y.mean()),
            "binary_logloss": float(-(y*np.log(c)+(1-y)*np.log1p(-c)).mean()),
            "brier": float(np.square(p-y).mean()), "ece_20_equal_width": float(np.abs(gap).sum()/len(frame))}


def period_masks(frame):
    yield "all", np.ones(len(frame), dtype=bool)
    yield "early_2022_2024", frame.race_date.lt("2025-01-01").to_numpy()
    yield "recent_2025_2026", frame.race_date.ge("2025-01-01").to_numpy()


def gate(full, recent):
    def points(row):
        return {"roi_point_gt_one": row["roi"] is not None and row["roi"] > 1,
                "n_at_least_300": row["n"] >= 300, "purchase_days_at_least_50": row["days"] >= 50,
                "race_coverage_at_least_10pct": row["race_coverage"] is not None and row["race_coverage"] >= .1,
                "observed_hit_rate_at_least_20pct": row["hit_rate"] is not None and row["hit_rate"] >= .2}
    whole, later = points(full), points(recent)
    ci = full["intervals"]["roi"]["ci"]
    whole["multiplicity_roi_lower_gt_one"] = ci is not None and ci[0] > 1
    return {"all_period": whole, "recent_period": later,
            "historical_candidate": all(whole.values()) and all(later.values()),
            "can_adopt": False, "eligible_for_verdict": False}


def evaluate(frame, b=40000, seed=20261107, alpha=.05/54):
    cohorts = {"priceconsistent": frame.loc[frame.price_consistent].copy(), "alloriginal": frame.copy()}
    summaries, all_bets, daily_rows, periods, annual, decisions = {}, [], [], [], [], []
    for cohort, universe in cohorts.items():
        inferential = cohort == "priceconsistent"
        if universe.empty:
            raise ValueError("Frozen price-consistent cohort is empty")
        bets = select_bets(universe, cohort)
        all_bets.append(bets)
        days = sorted(universe.race_date.unique())
        weights = base.draws(days, b, seed) if inferential else None
        rows = []
        for name, model, probability, ev in selectors():
            selected = bets.loc[bets.policy.eq(name)]
            row = {"policy": name, "model": model, "probability_threshold": probability, "ev_threshold": ev,
                   "cohort": cohort, "can_support": inferential, **base.account(selected, universe)}
            daily = selected.assign(count=1, p_sum=selected.p, gap_sum=selected.hit-selected.p)
            columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
            matrix = base.daily_matrix(daily, days, columns)
            daily_rows += [{"cohort": cohort, "policy": name, "race_date": str(day),
                            **dict(zip(columns, values.tolist(), strict=True))}
                           for day, values in zip(days, matrix, strict=True)]
            row["intervals"] = None
            if inferential:
                count, hit, _, gap, returns = (weights @ matrix).T
                row["intervals"] = {"roi": base.ratio_ci(returns, count*100, alpha),
                                    "hit_rate": base.ratio_ci(hit, count, alpha),
                                    "gap": base.ratio_ci(gap, count, alpha)}
            rows.append(row)
            recent = None
            for period, mask in period_masks(universe):
                sub = universe.loc[mask]
                part = selected.loc[selected.race_id.isin(sub.race_id)]
                value = {"cohort": cohort, "policy": name, "period": period, "model": model,
                         **base.account(part, sub)}
                periods.append(value)
                if period == "recent_2025_2026":
                    recent = value
            if inferential:
                decisions.append({"policy": name, "model": model, **gate(row, recent)})
            for year in sorted(universe.race_date.str[:4].unique()):
                sub = universe.loc[universe.race_date.str.startswith(year)]
                part = selected.loc[selected.race_date.str.startswith(year)]
                annual.append({"cohort": cohort, "policy": name, "model": model, "year": int(year),
                               **base.account(part, sub)})
        summaries[cohort] = {"rows": len(universe), "races": int(universe.race_id.nunique()),
                             "days": len(days), "from": str(universe.race_date.min()), "to": str(universe.race_date.max()),
                             "calibration": {model: quality(universe, model) for model in MODELS},
                             "period_quality": [{"period": period, "models": {model: quality(universe.loc[mask], model)
                                                                                 for model in MODELS}}
                                                for period, mask in period_masks(universe)],
                             "policies": rows, "can_support": inferential}
    summary = {"scope": "Already-observed annual historical OOS diagnostics, not untouched or executable-price confirmation",
               "price_basis": PRICE_BASIS, "models": list(MODELS),
               "bootstrap": {"b": b, "seed": seed, "alpha": alpha, "family": "18 policies x ROI/hit_rate/calibration_gap = 54",
                             "sampling": "all common price-consistent race days; synchronized multinomial counts"},
               "price_rule": "Main: whole-race sum(1/odds)>=1; all original races retained as noninferential sensitivity",
               "cohorts": summaries, "new_model_fits": 0, "new_calibrator_fits": 0,
               "can_adopt": False, "eligible_for_verdict": False, "ordering": ORDER,
               "ordering_caveat": "Within-day race_id order is not verified post-time order"}
    decision = {"status": "PASS", "cells": decisions,
                "any_historical_candidate": any(row["historical_candidate"] for row in decisions),
                "can_adopt": False, "eligible_for_verdict": False,
                "frequency_gate": "provisional >=10% races and >=20% actual hits, not a power guarantee",
                "recent_period_caveat": "2025-2026 was already observed, not an untouched holdout"}
    return summary, pd.concat(all_bets, ignore_index=True), pd.DataFrame(daily_rows), periods, annual, decision


def verify_protocol(protocol):
    if protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("Bootstrap differs from fixed 40000 / 20261107 / 54-family settings")
    bound = set()
    for name, expected in protocol["inputs_and_source_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT/name
        if base.sha(path) != expected:
            raise ValueError(f"Frozen binding changed: {name}")
        bound.add(path.resolve())
    required = {SOURCE.resolve(), COEFFICIENTS.resolve(), RAW_ROWS.resolve(), BASE_METRICS.resolve(), Path(__file__).resolve()}
    if not required.issubset(bound):
        raise ValueError("Saved probabilities, coefficients, raw rows, source and base metrics must be frozen")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory; previous results are immutable")
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    frame, reconstruction = prepare(pd.read_parquet(SOURCE), json.loads(COEFFICIENTS.read_text()),
                                    pd.read_parquet(RAW_ROWS, columns=RAW_COLUMNS))
    summary, bets, daily, periods, annual, decision = evaluate(frame, **BOOTSTRAP)
    summary["protocol_sha256"] = base.sha(args.protocol)
    summary["coefficient_reconstruction"] = reconstruction
    summary["original_whole_field_checks"] = {"keys_numbers_dates_labels_odds_exact": True,
                                               "all_model_probability_sums_one": True,
                                               "rows": len(frame), "races": int(frame.race_id.nunique())}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("prepared.parquet", frame), ("policy-bets.parquet", bets), ("policy-days.parquet", daily)):
        with (args.out/name).open("xb") as handle:
            data.to_parquet(handle, index=False)
    for name, data in (("summary.json", summary), ("periods.json", periods), ("annual.json", annual), ("decision.json", decision)):
        base.write_json(args.out/name, data)
    verify_protocol(protocol)
    base.write_json(args.out/"output-sha256.json", {p.name: base.sha(p) for p in sorted(args.out.iterdir())})
    print(json.dumps({"status": "PASS", "original_races": int(frame.race_id.nunique()),
                      "main_races": int(frame.loc[frame.price_consistent, "race_id"].nunique()),
                      "policies": 18, "historical_candidates": sum(row["historical_candidate"] for row in decision["cells"]),
                      "new_model_fits": 0, "new_calibrator_fits": 0}))


if __name__ == "__main__":
    main()
