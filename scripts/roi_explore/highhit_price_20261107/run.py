"""Frozen high-probability / closing-price intersections; no fitting or live-price claims."""
# ruff: noqa: E402 -- numerical thread limits must precede imports.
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
SOURCE = ROOT / "artifacts/highhit-win-place-20261107/win_proxy.parquet"
PRICES = ROOT / "artifacts/highhit-inventory-20261107/db-results.parquet"
BASE_METRICS = ROOT / "scripts/roi_explore/highhit_20261107/metrics.py"
SPEC = importlib.util.spec_from_file_location("highhit_price_base_metrics", BASE_METRICS)
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)

BOOTSTRAP = {"b": 20000, "seed": 20261107, "alpha": .05 / 27}
P_THRESHOLDS = (.2, .3, .4)
EV_THRESHOLDS = (1., 1.1, 1.2)
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]
PRICE_BASIS = "stored completed-race closing win odds proxy; not a contemporaneous executable quote"


def prepare(source, prices):
    """Attach all-horse raw odds, never infer losing-horse prices from settled returns."""
    base.validate(source, tickets=("win",))
    source = source.copy()
    source.race_date = source.race_date.astype(str)
    required = {*KEYS, "race_date", "horse_number", "entry_status", "closing_win_odds"}
    if not required.issubset(prices.columns):
        raise ValueError("Missing raw price fields")
    started = prices.loc[prices.entry_status.eq("started") & prices.race_id.isin(source.race_id),
                         list(required)].copy()
    if started.duplicated(KEYS).any() or len(started) != len(source):
        raise ValueError("Raw started field is incomplete or duplicated")
    if set(map(tuple, source[KEYS].to_numpy())) != set(map(tuple, started[KEYS].to_numpy())):
        raise ValueError("Raw started field keys differ")
    joined = source.merge(started, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_price"))
    if (not joined.horse_number.eq(joined.horse_number_price).all()
            or not joined.race_date.eq(joined.race_date_price.astype(str)).all()):
        raise ValueError("Raw price horse number or date differs")
    odds = pd.to_numeric(joined.closing_win_odds, errors="coerce").to_numpy(float)
    cents = odds * 100
    if (not np.isfinite(odds).all() or (odds < 1).any()
            or not np.allclose(cents, np.round(cents), rtol=0, atol=1e-6)):
        raise ValueError("Raw prices must be finite positive whole-yen dividends")
    expected_returns = np.round(cents) * joined.y_win.to_numpy(int)
    if not np.array_equal(expected_returns, joined.win_return_yen.to_numpy(float)):
        raise ValueError("Original win return differs from separately reconstructed closing-price proxy")
    joined["closing_win_odds"] = odds
    joined["ev"] = joined.p_win.to_numpy(float) * odds
    joined["price_basis"] = PRICE_BASIS
    return joined.drop(columns=["horse_number_price", "race_date_price", "entry_status"]).sort_values(ORDER).reset_index(drop=True)


def selectors():
    for probability in P_THRESHOLDS:
        for ev in EV_THRESHOLDS:
            yield f"win_ge_{round(probability*100):03d}__ev_ge_{round(ev*100):03d}", probability, ev


def select_bets(frame):
    rows = []
    for name, probability, ev in selectors():
        selected = frame.loc[frame.p_win.ge(probability) & frame.ev.ge(ev)]
        bets = selected[ORDER + ["horse_id", "n", "closing_win_odds", "ev"]].copy()
        bets["policy"] = name
        bets["probability_threshold"] = probability
        bets["ev_threshold"] = ev
        bets["p"] = selected.p_win.to_numpy(float)
        bets["hit"] = selected.y_win.to_numpy(int)
        bets["stake_yen"] = 100
        bets["return_yen"] = selected.win_return_yen.to_numpy(float)
        rows.append(bets)
    return pd.concat(rows, ignore_index=True).sort_values(["policy"] + ORDER).reset_index(drop=True)


def period_masks(frame):
    yield "all", np.ones(len(frame), dtype=bool)
    yield "early_2021_2024", frame.race_date.lt("2025-01-01").to_numpy()
    yield "recent_2025_2026", frame.race_date.ge("2025-01-01").to_numpy()


def gate(full, recent):
    def point_checks(row):
        return {"roi_point_gt_one": row["roi"] is not None and row["roi"] > 1,
                "n_at_least_300": row["n"] >= 300,
                "purchase_days_at_least_50": row["days"] >= 50,
                "race_coverage_at_least_10pct": row["race_coverage"] is not None and row["race_coverage"] >= .1,
                "observed_hit_rate_at_least_20pct": row["hit_rate"] is not None and row["hit_rate"] >= .2}
    whole = point_checks(full)
    ci = full["intervals"]["roi"]["ci"]
    whole["multiplicity_roi_lower_gt_one"] = ci is not None and ci[0] > 1
    later = point_checks(recent)
    return {"all_period": whole, "recent_period": later,
            "historical_candidate": all(whole.values()) and all(later.values()),
            "can_adopt": False, "eligible_for_verdict": False}


def evaluate(frame, b=20000, seed=20261107, alpha=.05/27):
    base.validate(frame, tickets=("win",))
    if not np.isfinite(frame[["closing_win_odds", "ev"]].to_numpy(float)).all():
        raise ValueError("Invalid attached price or EV")
    frame = frame.copy()
    frame.race_date = frame.race_date.astype(str)
    bets = select_bets(frame)
    days = sorted(frame.race_date.unique())
    weights = base.draws(days, b, seed)
    periods, annual, policies, daily_rows, decisions = [], [], [], [], []
    for name, probability, ev in selectors():
        selected = bets.loc[bets.policy.eq(name)]
        accounting = base.account(selected, frame)
        daily = selected.assign(count=1, p_sum=selected.p, gap_sum=selected.hit-selected.p)
        columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
        matrix = base.daily_matrix(daily, days, columns)
        count, hit, _, gap, returns = (weights @ matrix).T
        row = {"policy": name, "probability_threshold": probability, "ev_threshold": ev,
               **accounting,
               "intervals": {"roi": base.ratio_ci(returns, count*100, alpha),
                             "hit_rate": base.ratio_ci(hit, count, alpha),
                             "gap": base.ratio_ci(gap, count, alpha)}}
        policies.append(row)
        daily_rows += [{"policy": name, "race_date": str(day), **dict(zip(columns, values.tolist(), strict=True))}
                       for day, values in zip(days, matrix, strict=True)]
        recent = None
        for label, mask in period_masks(frame):
            universe = frame.loc[mask]
            period_bets = selected.loc[selected.race_id.isin(universe.race_id)]
            value = {"policy": name, "period": label, **base.account(period_bets, universe)}
            periods.append(value)
            if label == "recent_2025_2026":
                recent = value
        decisions.append({"policy": name, **gate(row, recent)})
        for year in sorted(frame.race_date.str[:4].unique()):
            universe = frame.loc[frame.race_date.str.startswith(year)]
            year_bets = selected.loc[selected.race_date.str.startswith(year)]
            annual.append({"policy": name, "year": int(year), **base.account(year_bets, universe)})
    result = {"scope": "Exploratory historical probability-price intersections; not an unseen or prospective test",
              "price_basis": PRICE_BASIS,
              "bootstrap": {"b": b, "seed": seed, "alpha": alpha,
                            "family": "9 fixed policies x ROI/hit_rate/calibration_gap = 27",
                            "sampling": "all common eligible race days; synchronized multinomial counts"},
              "calibration": base.quality(frame),
              "period_quality": [{"period": label, **base.quality(frame.loc[mask])} for label, mask in period_masks(frame)],
              "policies": policies, "can_adopt": False, "eligible_for_verdict": False,
              "ordering": ORDER, "ordering_caveat": "Within-day race_id order is not actual post-time ordering",
              "new_model_fits": 0, "new_calibrator_fits": 0}
    decision = {"status": "PASS", "cells": decisions,
                "any_historical_candidate": any(value["historical_candidate"] for value in decisions),
                "can_adopt": False, "eligible_for_verdict": False,
                "frequency_gate": "provisional operational target: >=10% races and >=20% actual hits; not a power guarantee",
                "recent_period_caveat": "2025-2026 is already observed historical data, not an untouched holdout"}
    return result, bets, pd.DataFrame(daily_rows), periods, annual, decision


def write_frame(path, frame):
    with Path(path).open("xb") as handle:
        frame.to_parquet(handle, index=False)


def verify_protocol(protocol):
    if protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("Bootstrap does not match fixed 20000 / 20261107 / 27-family specification")
    bound = set()
    for name, expected in protocol["inputs_and_source_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT/name
        if base.sha(path) != expected:
            raise ValueError(f"Frozen binding changed: {name}")
        bound.add(path.resolve())
    required = {SOURCE.resolve(), PRICES.resolve(), BASE_METRICS.resolve(), Path(__file__).resolve()}
    if not required.issubset(bound):
        raise ValueError("Predictions, raw all-horse prices, base metrics and source must be frozen before scoring")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory; previous artifacts are immutable")
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    frame = prepare(pd.read_parquet(SOURCE), pd.read_parquet(PRICES))
    summary, bets, daily, periods, annual, decision = evaluate(frame, **BOOTSTRAP)
    summary["protocol_sha256"] = base.sha(args.protocol)
    summary["price_join"] = {"rows": len(frame), "races": int(frame.race_id.nunique()),
                             "whole_started_field_exact": True, "number_date_exact": True,
                             "settlement_reconstruction_exact": True,
                             "source_sha256": base.sha(SOURCE), "raw_prices_sha256": base.sha(PRICES)}
    args.out.mkdir(parents=True, exist_ok=False)
    write_frame(args.out/"prepared.parquet", frame)
    write_frame(args.out/"policy-bets.parquet", bets)
    write_frame(args.out/"policy-days.parquet", daily)
    for name, value in (("summary.json", summary), ("periods.json", periods),
                        ("annual.json", annual), ("decision.json", decision)):
        base.write_json(args.out/name, value)
    verify_protocol(protocol)
    base.write_json(args.out/"output-sha256.json", {p.name: base.sha(p) for p in sorted(args.out.iterdir())})
    print(json.dumps({"status": "PASS", "rows": len(frame), "policies": len(summary["policies"]),
                      "historical_candidates": sum(v["historical_candidate"] for v in decision["cells"]),
                      "new_model_fits": 0, "new_calibrator_fits": 0}))


if __name__ == "__main__":
    main()
