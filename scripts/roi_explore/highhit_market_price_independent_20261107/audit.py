"""Independent saved-market-mixture probability / price-policy audit, no model imports."""
# ruff: noqa: E402 -- thread settings before numerical imports.
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"artifacts/highhit-market-price-independent-20261107"
PRED = ROOT/"artifacts/151-roi-prediction-ablation/comparison/predictions.parquet"
FIT = ROOT/"artifacts/151-roi-prediction-ablation/comparison/summary.json"
RAW = ROOT/"artifacts/market_ev/rows_2007.parquet"
ARMS = ("roi_only", "plus_prediction")
ALPHA = .05/54
B = 40_000
SEED = 20261107


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def reconstruct():
    frame = pd.read_parquet(PRED).sort_values(["race_date", "race_id", "horse_number", "horse_id"]).reset_index(drop=True)
    assert len(frame) == 205786 and frame.race_id.nunique() == 14893
    assert not frame.duplicated(["race_id", "horse_id"]).any()
    assert not frame.duplicated(["race_id", "horse_number"]).any()
    raw = pd.read_parquet(RAW, columns=["race_id", "horse_id", "horse_number", "race_date", "odds", "won",
                                        "year", "field_size", "race_ok", "dead_heat"])
    raw = raw.loc[raw.race_id.isin(frame.race_id)]
    assert len(raw) == len(frame)
    aligned = frame.merge(raw, on=["race_id", "horse_id"], suffixes=("", "_raw"), validate="one_to_one")
    assert raw.race_ok.all() and not raw.dead_heat.any()
    for column in ("horse_number", "race_date", "odds", "won", "year", "field_size"):
        assert aligned[column].eq(aligned[column+"_raw"]).all(), column
    assert frame.groupby("race_id").size().eq(frame.groupby("race_id").field_size.first()).all()
    assert frame.groupby("race_id").won.sum().eq(1).all()
    assert np.isfinite(frame.odds).all() and frame.odds.ge(1).all()
    inverse = 1/frame.odds
    overround = inverse.groupby(frame.race_id).transform("sum")
    assert np.allclose(frame.q, inverse/overround, atol=1e-12, rtol=0)
    frame["market_overround"] = overround
    frame["price_consistent"] = overround.ge(1.)
    frame["n"] = frame.groupby("race_id").race_id.transform("size")
    frame["y_win"] = frame.won.astype(int)
    exact_money = [Decimal(str(o))*100 for o in frame.odds]
    assert all(x == x.to_integral_value() for x in exact_money)
    frame["win_return_yen"] = np.asarray([int(x) for x in exact_money], dtype=float)*frame.y_win
    metadata = json.loads(FIT.read_text())
    population = metadata["population"]
    assert population["evaluation_rows"] == len(frame)
    assert population["evaluation_races"] == frame.race_id.nunique()
    assert population["evaluation_days"] == frame.race_date.nunique()
    assert population["evaluation_from"] == frame.race_date.min()
    assert population["evaluation_through"] == frame.race_date.max()
    fits = metadata["coefficients"]
    max_error = 0.
    for year, group in frame.groupby("year", sort=True):
        for arm in ARMS:
            record = fits[str(year)][arm]
            assert record["converged"] and record["fit_through"] < f"{year}-01-01"
            assert record["score_from"] == group.race_date.min()
            assert record["score_through"] == group.race_date.max()
            expected_columns = {"q", "p_mev"} if arm == "roi_only" else {"q", "p_mev", "p_pred_preweight"}
            assert set(record["coefficients"]) == expected_columns
            scores = np.zeros(len(group))
            for column, coefficient in record["coefficients"].items():
                assert np.isfinite(coefficient) and 0 <= coefficient <= 5
                scores += coefficient*np.log(group[column].to_numpy(float))
            scores = pd.Series(scores, index=group.index)
            centered = scores-scores.groupby(group.race_id).transform("max")
            weights = np.exp(centered)
            probability = weights/weights.groupby(group.race_id).transform("sum")
            error = float(np.max(np.abs(probability-group[arm])))
            assert error <= 1e-12
            max_error = max(max_error, error)
    for arm in ARMS:
        frame[f"p_{arm}"] = frame[arm]
        frame[f"ev_{arm}"] = frame[arm]*frame.odds
        assert frame[arm].between(0, 1, inclusive="neither").all()
        assert np.allclose(frame.groupby("race_id")[arm].sum(), 1, atol=1e-12, rtol=0)
    return frame, max_error


def account(selected, universe, p_column):
    n = len(selected)
    hits = int(selected.y_win.sum())
    returns = float(selected.win_return_yen.sum())
    value = peak = dd = 0.
    streak = longest = 0
    for hit, payout in zip(selected.y_win, selected.win_return_yen, strict=True):
        value += payout-100
        peak = max(peak, value)
        dd = max(dd, peak-value)
        streak = 0 if hit else streak+1
        longest = max(streak, longest)
    nr, nd = int(universe.race_id.nunique()), int(universe.race_date.nunique())
    return {"n": n, "hits": hits, "races": int(selected.race_id.nunique()),
            "days": int(selected.race_date.nunique()), "universe_races": nr, "universe_days": nd,
            "stake_yen": n*100, "return_yen": returns, "profit_yen": returns-100*n,
            "roi": returns/(100*n) if n else None, "hit_rate": hits/n if n else None,
            "mean_p": float(selected[p_column].mean()) if n else None,
            "gap_actual_minus_predicted": float((selected.y_win-selected[p_column]).mean()) if n else None,
            "race_coverage": selected.race_id.nunique()/nr,
            "day_coverage": selected.race_date.nunique()/nd, "points_per_100_races": 100*n/nr,
            "max_loss_streak": longest, "max_drawdown_yen": dd,
            "top5_removed_profit_yen": returns-float(selected.win_return_yen.nlargest(5).sum())-100*n}


def ci(numerator, denominator):
    undefined = int((denominator <= 0).sum())
    return {"ci": None if undefined else np.quantile(numerator/denominator, [ALPHA/2, 1-ALPHA/2]).tolist(),
            "undefined_replicates": undefined}


def quality(frame, arm):
    p, y = frame[arm].to_numpy(float), frame.y_win.to_numpy(float)
    clipped = np.clip(p, 1e-15, 1-1e-15)
    errors = []
    counts = []
    for index in range(20):
        mask = (p >= index/20) & ((p < (index+1)/20) if index < 19 else (p <= 1))
        errors.append(abs(float((y[mask]-p[mask]).sum())))
        counts.append(int(mask.sum()))
    return {"n": len(frame), "races": int(frame.race_id.nunique()), "days": int(frame.race_date.nunique()),
            "mean_p": float(p.mean()), "hit_rate": float(y.mean()), "brier": float(((p-y)**2).mean()),
            "binary_logloss": float(-(y*np.log(clipped)+(1-y)*np.log(1-clipped)).mean()),
            "ece_20_equal_width": sum(errors)/len(frame)}


def point_gate(row):
    return {"roi_point_gt_one": row["roi"] is not None and row["roi"] > 1,
            "n_at_least_300": row["n"] >= 300, "purchase_days_at_least_50": row["days"] >= 50,
            "race_coverage_at_least_10pct": row["race_coverage"] >= .1,
            "observed_hit_rate_at_least_20pct": row["hit_rate"] is not None and row["hit_rate"] >= .2}


def run_independent():
    frame, max_error = reconstruct()
    result = {"status": "PASS", "maximum_probability_reconstruction_error": max_error, "cohorts": {}}
    ledgers = []
    daily_records = []
    for cohort in ("priceconsistent", "alloriginal"):
        universe = frame.loc[frame.price_consistent] if cohort == "priceconsistent" else frame
        days = sorted(universe.race_date.unique())
        weights = (np.random.default_rng(SEED).multinomial(len(days), np.full(len(days), 1/len(days)), size=B)
                   if cohort == "priceconsistent" else None)
        scope = {"rows": len(universe), "races": int(universe.race_id.nunique()), "days": len(days),
                 "calibration": {arm: quality(universe, arm) for arm in ARMS}, "policies": [], "periods": [], "annual": []}
        for arm in ARMS:
            column = f"p_{arm}"
            for p_min in (.2, .3, .4):
                for e_min in (1., 1.1, 1.2):
                    policy = f"{arm}__win_ge_{round(p_min*100):03d}__ev_ge_{round(e_min*100):03d}"
                    selected = universe.loc[universe[column].ge(p_min) & universe[f"ev_{arm}"].ge(e_min)].copy()
                    row = {"policy": policy, "model": arm, "p_min": p_min, "ev_min": e_min,
                           **account(selected, universe, column)}
                    selected["count"] = 1.
                    selected["hit"] = selected.y_win
                    selected["p_sum"] = selected[column]
                    selected["gap_sum"] = selected.y_win-selected[column]
                    selected["return_yen"] = selected.win_return_yen
                    columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
                    daily = selected.groupby("race_date")[columns].sum().reindex(days, fill_value=0)
                    if weights is not None:
                        count, hit, _, gap, payout = (weights@daily.to_numpy(float)).T
                        row["intervals"] = {"roi": ci(payout, count*100), "hit_rate": ci(hit, count), "gap": ci(gap, count)}
                    else:
                        row["intervals"] = None
                    scope["policies"].append(row)
                    for day, values in daily.iterrows():
                        daily_records.append({"cohort": cohort, "policy": policy, "race_date": day, **values.to_dict()})
                    for label, data in (("all", universe), ("early_2022_2024", universe.loc[universe.race_date.lt("2025-01-01")]),
                                        ("recent_2025_2026", universe.loc[universe.race_date.ge("2025-01-01")])):
                        part = selected.loc[selected.race_id.isin(data.race_id)]
                        scope["periods"].append({"policy": policy, "period": label, **account(part, data, column)})
                    for year, data in universe.groupby("year", sort=True):
                        part = selected.loc[selected.race_id.isin(data.race_id)]
                        scope["annual"].append({"policy": policy, "year": int(year), **account(part, data, column)})
                    for horse in selected.itertuples():
                        ledgers.append({"cohort": cohort, "policy": policy, "race_id": horse.race_id, "horse_id": horse.horse_id})
        result["cohorts"][cohort] = scope
    return result, pd.DataFrame(ledgers), pd.DataFrame(daily_records), frame


def equal(actual, expected, label):
    if isinstance(expected, dict):
        assert set(expected).issubset(actual), (label, "missing keys", set(expected)-set(actual))
        for key, value in expected.items():
            equal(actual[key], value, f"{label}/{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), (label, "list length")
        for index, value in enumerate(expected):
            equal(actual[index], value, f"{label}/{index}")
    elif expected is None:
        assert actual is None, (label, actual, expected)
    elif isinstance(expected, (int, bool, str)):
        assert actual == expected, (label, actual, expected)
    else:
        assert np.isclose(actual, expected, rtol=0, atol=1e-10), (label, actual, expected)


def verify_outputs(primary, independent, own_keys, own_daily, original):
    prepared = pd.read_parquet(primary/"prepared.parquet")
    expected = original.copy()
    expected["closing_win_odds"] = expected.odds
    expected["price_anomaly"] = ~expected.price_consistent
    expected["price_basis"] = "saved completed-race closing win odds proxy; not a contemporaneous executable quote"
    pd.testing.assert_frame_equal(prepared, expected[prepared.columns], check_dtype=False, check_exact=True)
    summary = json.loads((primary/"summary.json").read_text())
    assert summary["bootstrap"]["b"] == B and summary["bootstrap"]["seed"] == SEED
    assert summary["bootstrap"]["alpha"] == ALPHA
    assert summary["new_model_fits"] == 0 and summary["new_calibrator_fits"] == 0
    for cohort, scope in independent["cohorts"].items():
        main = summary["cohorts"][cohort]
        assert main["rows"] == scope["rows"] and main["races"] == scope["races"] and main["days"] == scope["days"]
        assert main["can_support"] is (cohort == "priceconsistent")
        equal(main["calibration"], scope["calibration"], f"quality/{cohort}")
        universe = original.loc[original.price_consistent] if cohort == "priceconsistent" else original
        for row in main["period_quality"]:
            label = row["period"]
            part = (universe if label == "all" else universe.loc[universe.race_date.lt("2025-01-01")]
                    if label == "early_2022_2024" else universe.loc[universe.race_date.ge("2025-01-01")])
            equal(row["models"], {arm: quality(part, arm) for arm in ARMS}, f"quality/{cohort}/{label}")
        lookup = {cell["policy"]: cell for cell in scope["policies"]}
        assert len(main["policies"]) == 18
        for cell in main["policies"]:
            target = {key: value for key, value in lookup[cell["policy"]].items() if key not in {"p_min", "ev_min"}}
            equal(cell, target, f"policies/{cohort}/{cell['policy']}")
            assert cell["can_support"] is (cohort == "priceconsistent")
    period_map = {(cohort, row["period"], row["policy"]): row for cohort, scope in independent["cohorts"].items() for row in scope["periods"]}
    annual_map = {(cohort, row["year"], row["policy"]): row for cohort, scope in independent["cohorts"].items() for row in scope["annual"]}
    periods = json.loads((primary/"periods.json").read_text())
    annual = json.loads((primary/"annual.json").read_text())
    assert len(periods) == len(period_map) and len(annual) == len(annual_map)
    for row in periods:
        equal(row, period_map[(row["cohort"], row["period"], row["policy"])], "period")
    for row in annual:
        equal(row, annual_map[(row["cohort"], row["year"], row["policy"])], "annual")
    bets = pd.read_parquet(primary/"policy-bets.parquet")
    keys = ["cohort", "policy", "race_id", "horse_id"]
    assert sorted(map(tuple, bets[keys].to_numpy())) == sorted(map(tuple, own_keys[keys].to_numpy()))
    assert bets.stake_yen.eq(100).all()
    linked = bets.merge(original[["race_id", "horse_id", "y_win", "win_return_yen", "odds", *[f"p_{a}" for a in ARMS], *[f"ev_{a}" for a in ARMS]]],
                        on=["race_id", "horse_id"], validate="many_to_one")
    assert np.array_equal(linked.hit, linked.y_win)
    assert np.array_equal(linked.return_yen, linked.win_return_yen)
    assert np.array_equal(linked.closing_win_odds, linked.odds)
    for arm in ARMS:
        sub = linked.loc[linked.model.eq(arm)]
        assert np.array_equal(sub.p, sub[f"p_{arm}"])
        assert np.array_equal(sub.ev, sub[f"ev_{arm}"])
    daily = pd.read_parquet(primary/"policy-days.parquet")
    order = ["cohort", "policy", "race_date"]
    pd.testing.assert_frame_equal(daily.sort_values(order).reset_index(drop=True),
                                  own_daily[daily.columns].sort_values(order).reset_index(drop=True),
                                  check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    decisions = json.loads((primary/"decision.json").read_text())
    target_cells = []
    for cell in independent["cohorts"]["priceconsistent"]["policies"]:
        later = period_map[("priceconsistent", "recent_2025_2026", cell["policy"])]
        a, b = point_gate(cell), point_gate(later)
        interval = cell["intervals"]["roi"]["ci"]
        a["multiplicity_roi_lower_gt_one"] = interval is not None and interval[0] > 1
        target_cells.append({"policy": cell["policy"], "model": cell["model"], "all_period": a,
                             "recent_period": b, "historical_candidate": all(a.values()) and all(b.values()),
                             "can_adopt": False, "eligible_for_verdict": False})
    equal(decisions["cells"], target_cells, "decisions")
    equal(decisions["any_historical_candidate"], any(c["historical_candidate"] for c in target_cells), "any_candidate")
    assert summary["can_adopt"] is False and summary["eligible_for_verdict"] is False
    return {"status": "PASS", "whole_rows": len(original), "whole_races": int(original.race_id.nunique()),
            "main_races": int(original.loc[original.price_consistent].race_id.nunique()), "cohorts": 2,
            "policies": 36, "period_rows": len(periods), "annual_rows": len(annual),
            "bet_rows": len(bets), "daily_rows": len(daily), "bootstrap_repetitions": B,
            "maximum_probability_reconstruction_error": independent["maximum_probability_reconstruction_error"],
            "historical_candidates": sum(c["historical_candidate"] for c in target_cells), "new_fits": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "audit"])
    parser.add_argument("--primary-out", type=Path, required=True)
    parser.add_argument("--primary-protocol", type=Path, required=True)
    args = parser.parse_args()
    primary = args.primary_out.resolve()
    paths = [Path(__file__), PRED, FIT, RAW, args.primary_protocol.resolve(),
             ROOT/"docs/plan/highhit-market-price-20261107.md", ROOT/"scripts/roi_explore/highhit_market_price_20261107/run.py",
             ROOT/"scripts/roi_explore/highhit_20261107/metrics.py"]
    paths += [p for p in primary.iterdir() if p.is_file()]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        write(OUT/"protocol.json", {"inputs_and_source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))},
                                    "b": B, "seed": SEED, "alpha": ALPHA})
        return
    protocol = json.loads((OUT/"protocol.json").read_text())
    for name, expected in protocol["inputs_and_source_sha256"].items():
        assert digest(ROOT/name) == expected, ("before", name)
    independent, keys, daily, frame = run_independent()
    checks = verify_outputs(primary, independent, keys, daily, frame)
    write(OUT/"independent-results.json", independent)
    with (OUT/"independent-bet-keys.parquet").open("xb") as handle:
        keys.to_parquet(handle, index=False)
    with (OUT/"independent-days.parquet").open("xb") as handle:
        daily.to_parquet(handle, index=False)
    for name, expected in protocol["inputs_and_source_sha256"].items():
        assert digest(ROOT/name) == expected, ("after", name)
    checks.update({"protocol_sha256": digest(OUT/"protocol.json"), "source_sha256": digest(Path(__file__)),
                   "frozen_bindings": len(protocol["inputs_and_source_sha256"]), "pre_post_bindings_equal": True})
    write(OUT/"audit.json", checks)
    print(json.dumps(checks))


if __name__ == "__main__":
    main()

