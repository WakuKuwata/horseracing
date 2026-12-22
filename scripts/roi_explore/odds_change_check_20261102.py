"""One frozen, walk-forward winner-conditional payout discount; research only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "artifacts/roi_comprehensive_20261005/price_robustness/scored_pairs.parquet"
ARCHIVE = ROOT / "artifacts/roi_explore/missed_20261004/R05_settlement/archived_final_odds.csv"
TIMES = ROOT / "artifacts/roi_explore/missed_20261004/R05_settlement/affected_races.csv"
LATEST = ROOT / "artifacts/normalization-check-20261102/ledger.json"
SNAPSHOT = ROOT / "artifacts/normalization-check-20261102/snapshot.json"
PLAN = ROOT / "docs/plan/odds-change-validation-20261102.md"
FEATURES = ["log_odds", "log_minutes", "log_ev"]
CONFIG = {
    "candidate": "winner-conditional-price-discount-v1", "features": FEATURES,
    "target": "log(official_win_payout_yen / 100 / quoted_odds), winners only",
    "ridge_sum_loss_penalty": 10.0, "intercept_penalized": False,
    "feature_scaling": "past winners only; population std, zero std -> 1",
    "feature_extrapolation": "clip each log feature to past winner min/max",
    "arithmetic_mean_correction": "mean(exp(past training residual))",
    "selection": "raw_EV * min(1, predicted winner dividend ratio) > 1.2",
    "minimum_training_days": 5, "minimum_training_winners": 80,
    "walk_forward": "all training race dates strictly before evaluation race date",
    "external_fit_through": "2026-10-04", "stake_yen": 100,
    "bootstrap": {"b": 20000, "seed": 20261102, "block": "race_day",
                  "universe": "all common evaluation days, including no-bet days"},
    "historical_outcomes_previously_seen": True,
    "can_adopt": False, "eligible_for_verdict": False,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        f.write("\n")


def feature_matrix(frame):
    odds = frame.odds.to_numpy(float)
    hours = frame.hours.to_numpy(float)
    ev = frame.raw_ev.to_numpy(float)
    if not (np.isfinite(odds).all() and np.all(odds >= 1)
            and np.isfinite(hours).all() and np.all(hours > 0)
            and np.isfinite(ev).all() and np.all(ev > 0)):
        raise ValueError("Invalid quote features")
    return np.column_stack([np.log(odds), np.log1p(hours * 60), np.log(ev)])


def fit_past(frame, evaluation_day):
    if not len(frame) or not frame.race_date.lt(evaluation_day).all():
        raise ValueError("Training must be strictly before evaluation day")
    w = frame.loc[frame.payout_yen.gt(0)].copy()
    if w.race_date.nunique() < 5 or len(w) < 80:
        raise ValueError("Insufficient past winners")
    x = feature_matrix(w)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    z = np.column_stack([np.ones(len(w)), (x - mean) / scale])
    y = np.log(w.payout_yen.to_numpy(float) / 100 / w.odds.to_numpy(float))
    penalty = np.diag([0.0, 10.0, 10.0, 10.0])
    beta = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    smear = float(np.exp(y - z @ beta).mean())
    return {"mean": mean.tolist(), "scale": scale.tolist(), "lower": x.min(axis=0).tolist(),
            "upper": x.max(axis=0).tolist(), "beta": beta.tolist(), "smearing": smear,
            "training_winners": len(w), "training_days": int(w.race_date.nunique()),
            "training_last_day": str(w.race_date.max()), "evaluation_day": str(evaluation_day),
            "training_winners_raw_ev_gt_1_2": int(w.raw_ev.gt(1.2).sum())}


def predict(frame, model):
    # This function intentionally never reads outcomes, closing odds, or current-day labels.
    x = feature_matrix(frame)
    lower, upper = np.asarray(model["lower"]), np.asarray(model["upper"])
    clipped = np.clip(x, lower, upper)
    z = np.column_stack([np.ones(len(frame)),
                         (clipped - np.asarray(model["mean"])) / np.asarray(model["scale"])])
    ratio = np.exp(z @ np.asarray(model["beta"])) * model["smearing"]
    if not (np.isfinite(ratio).all() and np.all(ratio > 0)):
        raise ValueError("Invalid prediction")
    out = frame.copy()
    out["predicted_ratio"] = ratio
    out["clipped_features"] = np.any(x != clipped, axis=1)
    out["adjusted_score"] = frame.raw_ev.to_numpy(float) * np.minimum(1, ratio)
    out["raw_selected"] = out.raw_ev.gt(1.2)
    out["candidate_selected"] = out.adjusted_score.gt(1.2)
    assert not (out.candidate_selected & ~out.raw_selected).any()
    out["fit_through"] = model["training_last_day"]
    return out


def walk_forward(frame):
    predictions, fits = [], {}
    for day in sorted(frame.race_date.unique()):
        train = frame.loc[frame.race_date.lt(day)]
        w = train.loc[train.payout_yen.gt(0)]
        if w.race_date.nunique() < 5 or len(w) < 80:
            continue
        model = fit_past(train, day)
        fits[str(day)] = model
        predictions.append(predict(frame.loc[frame.race_date.eq(day)], model))
    return (pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()), fits


def history_frame():
    columns = ["race_id", "horse_id", "horse_number", "race_date", "source", "hours",
               "O_J", "EVe_J", "won", "settle_multiplier"]
    d = pd.read_parquet(HISTORY, columns=columns)
    d["race_id"], d["horse_id"] = d.race_id.astype(str), d.horse_id.astype(str)
    if d.duplicated(["race_id", "horse_id"]).any():
        raise ValueError("Duplicate historical horse")
    assert d.groupby("race_id").won.sum().eq(1).all()
    arc = pd.read_csv(ARCHIVE, dtype={"race_id": str, "horse_id": str})
    winners = d.loc[d.won].merge(arc[["race_id", "horse_id", "horse_number", "race_date",
                                    "db_won", "official_payout_yen"]],
                               on=["race_id", "horse_id"], how="left", validate="one_to_one",
                               suffixes=("", "_archive"))
    winners = winners.loc[winners.official_payout_yen.gt(0)]
    assert winners.horse_number.eq(winners.horse_number_archive).all()
    assert winners.race_date.eq(winners.race_date_archive).all()
    assert winners.db_won.eq(True).all()
    d = d.loc[d.race_id.isin(winners.race_id)].copy()
    payout_map = winners.set_index("race_id").official_payout_yen
    d["payout_yen"] = np.where(d.won, d.race_id.map(payout_map), 0).astype(int)
    np.testing.assert_allclose(d.payout_yen / 100, d.settle_multiplier, atol=1e-10, rtol=0)
    t = pd.read_csv(TIMES, dtype={"race_id": str})
    d = d.merge(t[["race_id", "post_time_jst"]], on="race_id", how="left", validate="many_to_one")
    d = d.rename(columns={"O_J": "odds", "EVe_J": "raw_ev", "post_time_jst": "post_time"})
    d = d.drop(columns=["settle_multiplier", "won"])
    assert d.race_id.nunique() == 389 and d.race_date.nunique() == 15
    return d.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)


def later_frames(out):
    d = pd.DataFrame(json.loads(LATEST.read_text()))
    latest = pd.DataFrame({"race_id": d.race_id, "horse_id": d.horse_id,
                          "horse_number": d.horse_number, "race_date": d.race_date,
                          "post_time": d.post_time, "source": "LATEST_SAVED",
                          "odds": d.odds_used, "raw_ev": d.raw_ev, "payout_yen": d.payout_yen,
                          "hours": (d.seconds_to_post + d.quote_age_seconds) / 3600,
                          "quote_age_seconds": d.quote_age_seconds})
    snapshot = json.loads(SNAPSHOT.read_text())
    pays = {(r["race_id"], r["horse_number"]): r["payout_yen"] for r in snapshot["payouts"]}
    rows = []
    for q in json.loads((out / "decision-quotes.json").read_text()):
        post, captured = pd.Timestamp(q["post_time"]), pd.Timestamp(q["captured_at"])
        predictions = {r["horse_number"]: r for r in q["pred"]}
        assert captured < post and pd.Timestamp(q["official_at"]) <= captured
        assert q["race_id"] in {rid for rid, _ in pays}
        for h in q["field"]:
            p = predictions[h["horse_number"]]
            np.testing.assert_allclose(p["ev_ens"], p["p_ens"] * h["win_odds"], atol=1e-12)
            rows.append({"race_id": q["race_id"], "horse_id": h["horse_id"],
                         "horse_number": h["horse_number"], "race_date": q["race_date"],
                         "post_time": q["post_time"], "source": "DECISION_QUOTE",
                         "hours": (post - captured).total_seconds() / 3600,
                         "odds": h["win_odds"], "raw_ev": p["ev_ens"],
                         "payout_yen": pays.get((q["race_id"], h["horse_number"]), 0)})
    return latest, pd.DataFrame(rows)


def interval(values):
    good = np.isfinite(values)
    return {"ci95": np.percentile(values[good], [2.5, 97.5]).tolist() if good.any() else None,
            "undefined_replicates": int((~good).sum())}


def summarize(frame):
    if frame.empty:
        return {"n_races": 0, "n_days": 0, "raw": None, "candidate": None}
    days = sorted(frame.race_date.unique())
    counts = np.random.default_rng(20261102).multinomial(len(days), np.full(len(days), 1 / len(days)), size=20000)
    race_counts = frame.groupby("race_date").race_id.nunique().reindex(days).to_numpy()
    out = {"n_races": int(frame.race_id.nunique()), "n_days": len(days)}
    reps, profits = {}, {}
    for arm in ["raw", "candidate"]:
        selected = frame.loc[frame[arm + "_selected"]]
        n, ret = len(selected), int(selected.payout_yen.sum())
        by_day = selected.groupby("race_date").agg(n=("race_id", "size"), pay=("payout_yen", "sum")).reindex(days, fill_value=0)
        den, num = counts @ (by_day.n.to_numpy() * 100), counts @ by_day.pay.to_numpy()
        reps[arm] = np.divide(num, den, out=np.full(20000, np.nan), where=den > 0)
        profits[arm] = (num - den) / (counts @ race_counts)
        race_profit = selected.groupby(["post_time", "race_id"]).payout_yen.agg(["sum", "size"]).sort_index()
        values = race_profit["sum"].to_numpy() - 100 * race_profit["size"].to_numpy()
        cumulative = np.r_[0, np.cumsum(values)]
        drawdown = int(np.max(np.maximum.accumulate(cumulative) - cumulative))
        out[arm] = {"n_bets": n, "n_hits": int(selected.payout_yen.gt(0).sum()),
                    "stake_yen": 100 * n, "return_yen": ret, "profit_yen": ret - 100 * n,
                    "roi": ret / (100 * n) if n else None,
                    "roi_interval": interval(reps[arm]), "max_drawdown_yen": drawdown}
    a, b = out["raw"], out["candidate"]
    out["roi_difference"] = b["roi"] - a["roi"] if a["roi"] is not None and b["roi"] is not None else None
    out["roi_difference_interval"] = interval(reps["candidate"] - reps["raw"])
    out["profit_difference_yen"] = b["profit_yen"] - a["profit_yen"]
    out["profit_difference_per_common_race_yen"] = out["profit_difference_yen"] / out["n_races"]
    out["profit_difference_per_common_race_interval"] = interval(profits["candidate"] - profits["raw"])
    removed = frame.loc[frame.raw_selected & ~frame.candidate_selected]
    out["removed"] = {"n": len(removed), "hits": int(removed.payout_yen.gt(0).sum()),
                      "saved_stake_yen": len(removed) * 100, "lost_payout_yen": int(removed.payout_yen.sum())}
    assert out["profit_difference_yen"] == out["removed"]["saved_stake_yen"] - out["removed"]["lost_payout_yen"]
    winners = frame.loc[frame.payout_yen.gt(0)]
    actual = winners.payout_yen.to_numpy(float) / 100 / winners.odds.to_numpy(float)
    pred = winners.predicted_ratio.to_numpy(float)
    out["winner_price_error"] = {
        "n": len(winners), "mae_ratio_no_change": float(np.mean(np.abs(actual - 1))) if len(winners) else None,
        "mae_ratio_candidate": float(np.mean(np.abs(actual - pred))) if len(winners) else None,
        "rmse_log_no_change": float(np.sqrt(np.mean(np.log(actual) ** 2))) if len(winners) else None,
        "rmse_log_candidate": float(np.sqrt(np.mean((np.log(actual) - np.log(pred)) ** 2))) if len(winners) else None}
    out["feature_clipped_horses"] = int(frame.clipped_features.sum())
    out["feature_clipped_raw_selected"] = int(frame.loc[frame.raw_selected, "clipped_features"].sum())
    out["by_day"] = {d: {arm: {"n_bets": int(frame.loc[frame.race_date.eq(d), arm + "_selected"].sum()),
                                       "return_yen": int(frame.loc[frame.race_date.eq(d) & frame[arm + "_selected"], "payout_yen"].sum())}
                            for arm in ["raw", "candidate"]} for d in days}
    return out


def freeze(out):
    import psycopg
    from psycopg.rows import dict_row

    out.mkdir(parents=True, exist_ok=False)
    # No outcomes are queried here; price labels come only from already-frozen historical files.
    url = os.getenv("DATABASE_URL", "postgresql://aiuma:aiuma@localhost:15432/horseracing").replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url, options="-c default_transaction_read_only=on", row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        quotes = conn.execute("SELECT q.race_id,r.race_date,q.post_time,q.captured_at,q.official_at,q.field,q.pred "
                              "FROM decision_quotes q JOIN races r USING(race_id) "
                              "WHERE r.race_date BETWEEN '2026-10-29' AND '2026-11-01' ORDER BY q.race_id").fetchall()
        conn.rollback()
    write(out / "decision-quotes.json", quotes)
    files = [Path(__file__), ROOT / "scripts/tests/test_odds_change_check_20261102.py", PLAN,
             HISTORY, ARCHIVE, TIMES, LATEST, SNAPSHOT, out / "decision-quotes.json"]
    write(out / "protocol.json", {"config": CONFIG, "inputs_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in files}})
    write(out / "protocol-sha256.json", {"sha256": sha(out / "protocol.json")})
    print("Protocol and inputs frozen; no candidate outcomes scored")


def run(out):
    assert sha(out / "protocol.json") == json.loads((out / "protocol-sha256.json").read_text())["sha256"]
    protocol = json.loads((out / "protocol.json").read_text())
    assert protocol["config"] == CONFIG
    for path, expected in protocol["inputs_and_source_sha256"].items():
        assert sha(ROOT / path) == expected, path
    history = history_frame()
    wf, fits = walk_forward(history)
    model = fit_past(history, "2026-10-05")
    latest, quotes = later_frames(out)
    assert latest.race_date.gt(model["training_last_day"]).all()
    assert quotes.race_date.gt(model["training_last_day"]).all()
    latest, quotes = predict(latest, model), predict(quotes, model)
    cohorts = {"walk_forward": wf, "later_saved": latest, "near_post": quotes,
               "walk_forward_CHAOS": wf.loc[wf.source.eq("CHAOS")],
               "walk_forward_STORED_PRE": wf.loc[wf.source.eq("STORED_PRE")],
               "later_saved_fresh30": latest.loc[latest.quote_age_seconds.le(1800)]}
    report = {"config": CONFIG, "history": {"n_races": int(history.race_id.nunique()),
              "n_horses": len(history), "n_days": int(history.race_date.nunique())},
              "cohorts": {k: summarize(v) for k, v in cohorts.items()}}
    for name, frame in [("history", history), ("walk-forward", wf), ("later-saved", latest), ("near-post", quotes)]:
        with (out / (name + ".csv")).open("x") as handle:
            frame.to_csv(handle, index=False)
    write(out / "models.json", {"walk_forward": fits, "later_period": model})
    write(out / "report.json", report)
    write(out / "output-sha256.json", {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != "output-sha256.json"})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    (freeze if args.action == "freeze" else run)(args.out)
