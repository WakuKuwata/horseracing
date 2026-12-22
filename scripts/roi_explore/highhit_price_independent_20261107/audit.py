"""Independent fixed high-probability/price cross-policy reconstruction (no model code)."""
# ruff: noqa: E402 -- set numerical thread limits before importing numpy/pandas.
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/highhit-price-independent-20261107"
INPUT = ROOT / "artifacts/highhit-win-place-20261107/win_proxy.parquet"
DATABASE = ROOT / "artifacts/highhit-inventory-20261107/db-results.parquet"
B = 20_000
SEED = 20261107
ALPHA = .05 / 27


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def reconstruct():
    original = pd.read_parquet(INPUT)
    db = pd.read_parquet(DATABASE)
    db = db.loc[db.entry_status.eq("started")]
    key = ["race_id", "horse_id"]
    assert not original.duplicated(key).any() and not db.duplicated(key).any()
    merged = original.merge(db[[*key, "horse_number", "race_date", "closing_win_odds"]],
                            on=key, how="left", validate="one_to_one", suffixes=("", "_db"))
    assert len(merged) == len(original)
    assert merged.horse_number.eq(merged.horse_number_db).all()
    assert merged.race_date.astype(str).eq(merged.race_date_db.astype(str)).all()
    merged["odds"] = pd.to_numeric(merged.closing_win_odds)
    assert np.isfinite(merged.odds).all() and merged.odds.ge(1).all()
    assert np.allclose(100 * merged.odds * merged.y_win, merged.win_return_yen, atol=1e-8, rtol=0)
    merged["expected_return"] = merged.p_win * merged.odds
    assert merged.groupby("race_id").size().eq(merged.groupby("race_id").n.first()).all()
    return merged.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)


def interval(numerator, denominator, alpha=ALPHA):
    undefined = int(np.count_nonzero(denominator == 0))
    return {"ci": None if undefined else np.quantile(numerator/denominator, [alpha/2, 1-alpha/2]).tolist(),
            "undefined_replicates": undefined}


def simple_stats(selected, universe):
    n = len(selected)
    nr, nd = universe.race_id.nunique(), universe.race_date.nunique()
    hits = int(selected.y_win.sum())
    returns = float(selected.win_return_yen.sum())
    cumulative = 0.
    peak = 0.
    drawdown = 0.
    streak = longest = 0
    for result, payout in zip(selected.y_win, selected.win_return_yen, strict=True):
        cumulative += payout-100
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak-cumulative)
        streak = 0 if result else streak+1
        longest = max(longest, streak)
    return {"n": n, "hits": hits, "races": int(selected.race_id.nunique()),
            "days": int(selected.race_date.nunique()), "universe_races": int(nr), "universe_days": int(nd),
            "stake_yen": 100*n, "return_yen": returns, "profit_yen": returns-100*n,
            "roi": returns/(100*n) if n else None, "hit_rate": hits/n if n else None,
            "mean_p": float(selected.p_win.mean()) if n else None,
            "gap_actual_minus_predicted": float((selected.y_win-selected.p_win).mean()) if n else None,
            "race_coverage": float(selected.race_id.nunique()/nr),
            "day_coverage": float(selected.race_date.nunique()/nd),
            "points_per_100_races": n*100/nr,
            "max_loss_streak": longest, "max_drawdown_yen": drawdown,
            "top5_removed_profit_yen": returns-float(selected.win_return_yen.nlargest(5).sum())-100*n}


def scope_result(frame, b=B, seed=SEED):
    days = sorted(frame.race_date.unique())
    rng = np.random.default_rng(seed)
    repetitions = rng.multinomial(len(days), np.full(len(days), 1/len(days)), size=b)
    policies = []
    ledgers = []
    for p_min in (.2, .3, .4):
        for ev_min in (1., 1.1, 1.2):
            selected = frame.loc[(frame.p_win >= p_min) & (frame.expected_return >= ev_min)].copy()
            selected["one"] = 1
            selected["gap"] = selected.y_win-selected.p_win
            by_day = selected.groupby("race_date")[["one", "y_win", "p_win", "gap", "win_return_yen"]].sum()
            matrix = by_day.reindex(days, fill_value=0).to_numpy(float)
            draw = repetitions @ matrix
            n, hit, _, gap, payout = draw.T
            result = {"p_min": p_min, "ev_min": ev_min, **simple_stats(selected, frame),
                      "intervals": {"roi": interval(payout, n*100),
                                    "hit_rate": interval(hit, n), "gap": interval(gap, n)}}
            roi_ci = result["intervals"]["roi"]["ci"]
            result["historical_candidate"] = bool(result["race_coverage"] >= .1
                                                    and result["n"] >= 300 and result["days"] >= 50
                                                    and result["hit_rate"] is not None
                                                    and result["hit_rate"] >= .2
                                                    and roi_ci is not None and roi_ci[0] > 1)
            policies.append(result)
            ledgers += [{"p_min": p_min, "ev_min": ev_min, "race_id": row.race_id,
                         "horse_id": row.horse_id} for row in selected.itertuples()]
    return policies, ledgers


def run_independent():
    frame = reconstruct()
    scopes = {"all": frame, "early": frame.loc[frame.race_date.lt("2025-01-01")],
              "late": frame.loc[frame.race_date.ge("2025-01-01")]}
    scopes.update({str(year): data for year, data in frame.groupby(frame.race_date.str[:4], sort=True)})
    output = {}
    all_ledgers = []
    for name, data in scopes.items():
        result, ledger = scope_result(data)
        output[name] = result
        all_ledgers += [{"scope": name, **row} for row in ledger]
    return {"status": "PASS", "rows": len(frame), "races": int(frame.race_id.nunique()),
            "b": B, "seed": SEED, "alpha": ALPHA, "new_fits": 0, "scopes": output}, pd.DataFrame(all_ledgers)


def quality(frame):
    out = {"n": len(frame), "races": int(frame.race_id.nunique()),
           "days": int(frame.race_date.nunique()), "heads": {}}
    for head in ("win", "top2", "top3", "place"):
        p = frame[f"p_{head}"].to_numpy(float)
        y = frame[f"y_{head}"].to_numpy(float)
        cut = np.clip(p, 1e-15, 1-1e-15)
        error = 0.
        counts = []
        for bin_id in range(20):
            mask = (p >= bin_id/20) & ((p < (bin_id+1)/20) if bin_id != 19 else (p <= 1))
            counts.append(int(mask.sum()))
            error += abs(float((y[mask]-p[mask]).sum()))
        out["heads"][head] = {"n": len(p), "hits": int(y.sum()), "mean_p": float(p.mean()),
                              "hit_rate": float(y.mean()),
                              "gap_actual_minus_predicted": float((y-p).mean()),
                              "brier": float(((p-y)**2).mean()),
                              "binary_logloss": float(-(y*np.log(cut)+(1-y)*np.log(1-cut)).mean()),
                              "ece_20_equal_width": error/len(p), "ece_bin_counts": counts}
    return out


def equal(actual, expected, label):
    if isinstance(expected, dict):
        assert set(expected).issubset(actual), (label, "missing keys", set(expected)-set(actual))
        for key in expected:
            equal(actual[key], expected[key], f"{label}/{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), (label, "list length")
        for i, value in enumerate(expected):
            equal(actual[i], value, f"{label}/{i}")
    elif expected is None:
        assert actual is None, (label, actual, expected)
    elif isinstance(expected, (int, bool, str)):
        assert actual == expected, (label, actual, expected)
    else:
        assert np.isclose(actual, expected, rtol=0, atol=1e-10), (label, actual, expected)


def policy_name(cell):
    return f"win_ge_{round(cell['p_min']*100):03d}__ev_ge_{round(cell['ev_min']*100):03d}"


def point_gate(cell):
    return {"roi_point_gt_one": cell["roi"] is not None and cell["roi"] > 1,
            "n_at_least_300": cell["n"] >= 300,
            "purchase_days_at_least_50": cell["days"] >= 50,
            "race_coverage_at_least_10pct": cell["race_coverage"] >= .1,
            "observed_hit_rate_at_least_20pct": cell["hit_rate"] is not None and cell["hit_rate"] >= .2}


def verify_outputs(main_out, independent, ledger):
    frame = reconstruct()
    expected_prepared = frame.copy()
    expected_prepared["closing_win_odds"] = expected_prepared.odds
    expected_prepared["ev"] = expected_prepared.expected_return
    expected_prepared["price_basis"] = "stored completed-race closing win odds proxy; not a contemporaneous executable quote"
    prepared = pd.read_parquet(main_out/"prepared.parquet")
    pd.testing.assert_frame_equal(prepared, expected_prepared[prepared.columns], check_exact=True)
    summary = json.loads((main_out/"summary.json").read_text())
    assert summary["bootstrap"]["b"] == B and summary["bootstrap"]["seed"] == SEED
    assert summary["bootstrap"]["alpha"] == ALPHA
    equal(summary["calibration"], quality(frame), "all_quality")
    masks = {"all": frame, "early_2021_2024": frame.loc[frame.race_date.lt("2025-01-01")],
             "recent_2025_2026": frame.loc[frame.race_date.ge("2025-01-01")]}
    for item in summary["period_quality"]:
        equal(item, quality(masks[item["period"]]), f"quality/{item['period']}")
    lookup = {policy_name(cell): cell for cell in independent["scopes"]["all"]}
    assert len(summary["policies"]) == 9
    for item in summary["policies"]:
        own = lookup[item["policy"]]
        expected = {k: v for k, v in own.items() if k not in {"p_min", "ev_min", "historical_candidate"}}
        equal(item, expected, f"all/{item['policy']}")
    names = {"all": "all", "early_2021_2024": "early", "recent_2025_2026": "late"}
    periods = json.loads((main_out/"periods.json").read_text())
    annual = json.loads((main_out/"annual.json").read_text())
    for item in periods+annual:
        scope = names[item["period"]] if "period" in item else str(item["year"])
        own = next(cell for cell in independent["scopes"][scope] if policy_name(cell) == item["policy"])
        expected = {k: v for k, v in own.items() if k not in {"p_min", "ev_min", "historical_candidate", "intervals"}}
        equal(item, expected, f"period/{scope}/{item['policy']}")
    main_bets = pd.read_parquet(main_out/"policy-bets.parquet")
    own_bets = ledger.loc[ledger.scope.eq("all")].copy()
    own_bets["policy"] = [f"win_ge_{round(p*100):03d}__ev_ge_{round(e*100):03d}"
                          for p, e in zip(own_bets.p_min, own_bets.ev_min, strict=True)]
    keys = ["policy", "race_id", "horse_id"]
    assert sorted(map(tuple, main_bets[keys].to_numpy())) == sorted(map(tuple, own_bets[keys].to_numpy()))
    main_values = main_bets.merge(frame[["race_id", "horse_id", "y_win", "win_return_yen", "p_win", "odds", "expected_return"]],
                                  on=["race_id", "horse_id"], validate="many_to_one")
    for a, b in (("hit", "y_win"), ("return_yen", "win_return_yen"), ("p", "p_win"),
                 ("closing_win_odds", "odds"), ("ev", "expected_return")):
        assert np.array_equal(main_values[a].to_numpy(), main_values[b].to_numpy()), (a, b)
    assert main_bets.stake_yen.eq(100).all()
    decisions = json.loads((main_out/"decision.json").read_text())
    expected_decisions = []
    for policy, own in lookup.items():
        later = next(c for c in independent["scopes"]["late"] if policy_name(c) == policy)
        a, b = point_gate(own), point_gate(later)
        ci = own["intervals"]["roi"]["ci"]
        a["multiplicity_roi_lower_gt_one"] = ci is not None and ci[0] > 1
        expected_decisions.append({"policy": policy, "all_period": a, "recent_period": b,
                                   "historical_candidate": all(a.values()) and all(b.values()),
                                   "can_adopt": False, "eligible_for_verdict": False})
    equal(decisions["cells"], expected_decisions, "decisions")
    equal(decisions["any_historical_candidate"], any(c["historical_candidate"] for c in expected_decisions), "any_candidate")
    assert summary["can_adopt"] is False and summary["eligible_for_verdict"] is False
    return {"status": "PASS", "prepared_rows": len(frame), "prepared_races": int(frame.race_id.nunique()),
            "policies": 9, "periods": len(periods), "annual": len(annual), "bet_keys": len(main_bets),
            "interval_repetitions": B, "new_fits": 0,
            "historical_candidates": sum(c["historical_candidate"] for c in expected_decisions)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "audit"])
    parser.add_argument("--primary-out", type=Path, required=True)
    parser.add_argument("--primary-protocol", type=Path, required=True)
    args = parser.parse_args()
    args.primary_out = args.primary_out.resolve()
    args.primary_protocol = args.primary_protocol.resolve()
    paths = [Path(__file__), INPUT, DATABASE, args.primary_protocol,
             ROOT/"docs/plan/highhit-price-20261107.md", ROOT/"scripts/roi_explore/highhit_price_20261107/run.py",
             ROOT/"scripts/roi_explore/highhit_20261107/metrics.py"]
    paths += [p for p in args.primary_out.iterdir() if p.is_file()]
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT/"protocol.json"
    if args.action == "freeze":
        write(protocol_path, {"inputs_and_source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))},
                              "primary_out": str(args.primary_out.relative_to(ROOT)), "b": B, "seed": SEED, "alpha": ALPHA})
        return
    protocol = json.loads(protocol_path.read_text())
    for name, expected in protocol["inputs_and_source_sha256"].items():
        assert digest(ROOT/name) == expected, ("before", name)
    independent, ledger = run_independent()
    checks = verify_outputs(args.primary_out, independent, ledger)
    write(OUT/"independent-results.json", independent)
    with (OUT/"independent-bet-keys.parquet").open("xb") as file:
        ledger.to_parquet(file, index=False)
    for name, expected in protocol["inputs_and_source_sha256"].items():
        assert digest(ROOT/name) == expected, ("after", name)
    checks.update({"protocol_sha256": digest(protocol_path), "source_sha256": digest(Path(__file__)),
                   "frozen_bindings": len(protocol["inputs_and_source_sha256"]), "pre_post_bindings_equal": True})
    write(OUT/"audit.json", checks)
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()

