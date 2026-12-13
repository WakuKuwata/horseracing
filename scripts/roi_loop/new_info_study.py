"""新しい情報を確定市場に足して測る(2026-12-11・探索・記述のみ)。

  training/.venv/bin/python scripts/roi_loop/new_info_study.py
    → docs/roi-loop-20261211/new-info-study.json

確定市場をオフセット(init_score)にした LightGBM で「市場への補正」を学習し、V のレース内対数損失を F0(市場だけの再校正)と比べる。
- 単勝: 条件付きロジット(レース内 softmax)を自前の目的関数で学習。オフセット = log q(確定単勝の逆数を正規化)。
- 複勝: 二値(3 着以内)。オフセット = 確定単勝からの Harville 3 着以内確率の logit。F0 に複勝下限(正規化)を入れる。
情報の組: F0 市場だけ / F1 +KYI 前日指数 / F2 +当日馬体重・増減 / F3 +SED 過去走評価値(197 S・lag 7)/ F4 +血統(197 B・lag 7)
/ F5 F1〜F4 全部 / F6 +TYB 直前情報(パドック・気配・馬体・印・2023 年〜だけなので期間を分ける)。
学習 2010-01-01〜2022-11-08、早期停止 2022-11-09〜2023-11-08(どちらも D)、評価 V(2023-11-09〜2026-11-08・既読)。
TYB の組は 学習 2023-01-01〜2024-06-30 / 早期停止 〜2024-10-31 / 評価 2024-11-01〜2026-11-08(V の一部を学習に使う=探索)。
区間は開催日の復元抽出 95%(レース単位の差を開催日で束ねる)。
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scrape" / "src"))
import core as C  # noqa: E402

OUT = C.ROOT / "docs" / "roi-loop-20261211" / "new-info-study.json"
FEAT = C.ROOT / "artifacts/jrdb-loop-probe197/features"
TYB_CACHE = C.PANEL / "tyb_marks.parquet"
TRAIN_END, VALID_END = pd.Timestamp("2022-11-08"), C.D_END
TYB_SPLIT = (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-06-30"), pd.Timestamp("2024-10-31"))
PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=1, num_threads=6, deterministic=True)
BOOT = 2000


def read_tyb_marks() -> pd.DataFrame:
    """TYB の直前情報(位置 89 馬体重・92 増減・95 オッズ印・96 パドック印・97 総合印・98 馬体コード・99 気配コード)。"""
    if TYB_CACHE.exists():
        return pd.read_parquet(TYB_CACHE)
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key
    from scripts.jrdb_loop_probe197 import common as J

    rows = []
    for directory in sorted((J.RAW / "TYB").iterdir()):
        try:
            day = dt.datetime.strptime(directory.name, "%Y%m%d").date()
        except ValueError:
            continue
        files = sorted((f for f in directory.glob("TYB*.txt") if "_t" not in f.name), key=lambda f: f.stat().st_mtime)
        if not files:
            continue
        recs, rejected, _ = split_records(files[-1].read_bytes(), 126)
        J.require(not rejected, f"TYB_FRAMING_REJECTED:{files[-1].name}")
        for _l, _r, d in recs:
            rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
            if rid is None:
                continue
            rows.append((rid, int(J.number(d, 9, 2)), J.number(d, 89, 3), J.number(d, 92, 3), J.number(d, 95, 1),
                         J.number(d, 96, 1), J.number(d, 97, 1), J.number(d, 98, 1), J.number(d, 99, 1)))
    t = pd.DataFrame(rows, columns=["race_id", "horse_number", "tyb_weight", "tyb_weight_diff", "tyb_odds_mark",
                                    "tyb_paddock_mark", "tyb_sogo_mark", "tyb_batai", "tyb_kehai"])
    J.require(not t.duplicated(["race_id", "horse_number"]).any(), "TYB_KEYS_AMBIGUOUS")
    t.to_parquet(TYB_CACHE, index=False)
    return t


def load() -> tuple[pd.DataFrame, dict]:
    h, _ex, _races = C.load_panel(timed=True)
    h = h[(h.race_date <= C.V_END) & (h.race_date >= C.D_START)]
    h = h[h.odds > 0]
    n_all = h.groupby("race_id").horse_id.transform("size")
    wins = (h.win_payout > 0).groupby(h.race_id).transform("sum")
    h = h[(wins >= 1) & (n_all >= 5)].copy()
    s = pd.read_parquet(FEAT / "S.parquet")
    b = pd.read_parquet(FEAT / "B.parquet")
    h = h.merge(s, on=["race_id", "horse_id"], how="left").merge(b, on=["race_id", "horse_id"], how="left")
    bh = pd.read_parquet(C.PANEL / "bias_horse.parquet", columns=["race_id", "horse_id", "w3_final"])
    h = h.merge(bh, on=["race_id", "horse_id"], how="left")
    tyb = read_tyb_marks()
    h["horse_number"] = h.horse_number.astype(int)
    h = h.merge(tyb, on=["race_id", "horse_number"], how="left")
    h = h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    inv = 1 / h.odds
    h["q"] = inv / inv.groupby(h.race_id).transform("sum")
    h["log_q"] = np.log(h.q)
    h["q_rank"] = h.groupby("race_id").q.rank(ascending=False, method="first")
    h["field_n"] = h.groupby("race_id").horse_id.transform("size")
    h["q_rel_max"] = h.q / h.groupby("race_id").q.transform("max")
    h["y_win"] = (h.win_payout > 0) / (h.win_payout > 0).groupby(h.race_id).transform("sum")
    pinv = 1 / h.place_final_low
    h["pm"] = 3 * pinv / pinv.groupby(h.race_id).transform("sum")
    h["log_pm"] = np.log(h.pm.clip(1e-4, 0.999))
    for c in ("venue_code", "track_type", "going", "race_class", "sex"):
        if c in h and not pd.api.types.is_numeric_dtype(h[c]):
            h[c] = h[c].astype("category").cat.codes
    groups = {
        "F0": ["log_q", "q_rank", "field_n", "q_rel_max", "distance", "track_type"],
        "F1": [c for c in h.columns if c.startswith("k_") and c not in ("k_kijun_odds", "k_kijun_popularity", "k_kijun_place_odds")
               and pd.api.types.is_numeric_dtype(h[c])],
        "F1b": ["k_kijun_odds", "k_kijun_popularity", "k_kijun_place_odds"],
        "F2": ["weight", "weight_diff", "age", "sex"],
        "F3": [c for c in s.columns if c.startswith("jrdb197_s_")],
        "F4": [c for c in b.columns if c.startswith("jrdb197_b_")],
        "F6": ["tyb_weight_diff", "tyb_odds_mark", "tyb_paddock_mark", "tyb_sogo_mark", "tyb_batai", "tyb_kehai"],
    }
    return h, groups


def race_bounds(rid: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.r_[True, rid[1:] != rid[:-1]])


def softmax_by_race(score: np.ndarray, starts: np.ndarray) -> np.ndarray:
    mx = np.maximum.reduceat(score, starts)
    idx = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(score)]))
    e = np.exp(score - mx[idx])
    return e / np.add.reduceat(e, starts)[idx]


def make_clogit(starts, y):
    def fobj(preds, data):
        p = softmax_by_race(preds, starts)
        return p - y, np.maximum(p * (1 - p), 1e-6)
    return fobj


def race_loss_win(score, starts, y):
    p = softmax_by_race(score, starts)
    return -np.add.reduceat(y * np.log(np.clip(p, 1e-12, None)), starts)


def race_loss_place(prob, starts, y):
    pr = np.clip(prob, 1e-9, 1 - 1e-9)
    return -np.add.reduceat(y * np.log(pr) + (1 - y) * np.log(1 - pr), starts) / np.diff(np.r_[starts, len(prob)])


def fit_win(h, feats, tr, va):
    sub = {k: h[m].reset_index(drop=True) for k, m in (("tr", tr), ("va", va))}
    st = {k: race_bounds(v.race_id.to_numpy()) for k, v in sub.items()}
    dtr = lgb.Dataset(sub["tr"][feats], label=sub["tr"].y_win, init_score=sub["tr"].log_q, free_raw_data=False)
    dva = lgb.Dataset(sub["va"][feats], label=sub["va"].y_win, init_score=sub["va"].log_q, reference=dtr)

    def feval(preds, data):
        return "race_nll", float(race_loss_win(preds, st["va"], sub["va"].y_win.to_numpy()).mean()), False

    params = dict(PARAMS, objective=make_clogit(st["tr"], sub["tr"].y_win.to_numpy()))
    bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], feval=feval,
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    return bst


def fit_place(h, feats, tr, va):
    off = np.log(h.w3_final.clip(1e-4, 0.9999) / (1 - h.w3_final.clip(1e-4, 0.9999)))
    y = (h.place_payout > 0).astype(float)
    dtr = lgb.Dataset(h.loc[tr, feats], label=y[tr], init_score=off[tr], free_raw_data=False)
    dva = lgb.Dataset(h.loc[va, feats], label=y[va], init_score=off[va], reference=dtr)
    params = dict(PARAMS, objective="binary", metric="binary_logloss")
    return lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def boot(diff_race, days):
    t = pd.DataFrame({"d": diff_race, "n": 1}).groupby(days).sum().to_numpy()
    w = np.random.default_rng(11).multinomial(len(t), np.full(len(t), 1 / len(t)), BOOT)
    s, c = (w @ t).T
    lo, hi = np.quantile(s / c, [0.025, 0.975])
    return float(diff_race.mean()), float(lo), float(hi)


def run(h, groups, sets, tr, va, ev, kind, label):
    out = {}
    e = h[ev].reset_index(drop=True)
    st = race_bounds(e.race_id.to_numpy())
    days = e.race_date.to_numpy()[st]
    years = e.race_date.dt.year.to_numpy()[st]
    losses = {}
    if kind == "win":
        losses["market"] = race_loss_win(e.log_q.to_numpy(), st, e.y_win.to_numpy())
    else:
        y = (e.place_payout > 0).to_numpy(float)
        losses["market"] = race_loss_place(e.w3_final.to_numpy(), st, y)
    for name, parts in sets.items():
        feats = [c for p in parts for c in groups[p]]
        if kind == "win":
            bst = fit_win(h, feats, tr, va)
            sc = e.log_q.to_numpy() + bst.predict(e[feats], raw_score=True, num_iteration=bst.best_iteration)
            losses[name] = race_loss_win(sc, st, e.y_win.to_numpy())
        else:
            bst = fit_place(h, feats, tr, va)
            off = np.log(e.w3_final.clip(1e-4, 0.9999) / (1 - e.w3_final.clip(1e-4, 0.9999))).to_numpy()
            z = off + bst.predict(e[feats], raw_score=True, num_iteration=bst.best_iteration)
            losses[name] = race_loss_place(1 / (1 + np.exp(-z)), st, (e.place_payout > 0).to_numpy(float))
        imp = pd.Series(bst.feature_importance("gain"), index=feats).sort_values(ascending=False)
        out[name] = {"rounds": int(bst.best_iteration), "loss": float(losses[name].mean()),
                     "top_gain": {k: round(float(v), 1) for k, v in imp.head(8).items()}}
        print(f"[{label}] {name} rounds={bst.best_iteration} loss={losses[name].mean():.5f}", flush=True)
    base = "F0" if "F0" in losses else None
    for name in losses:
        if name in ("market",):
            continue
        ref = "market" if name == base else base
        m, lo, hi = boot(losses[name] - losses[ref], days)
        by_year = pd.Series(losses[name] - losses[ref]).groupby(years).mean()
        out[name].update({"vs": ref, "diff_per_race": m, "lo": lo, "hi": hi,
                          "by_year": {str(k): round(float(v), 5) for k, v in by_year.items()}})
        print(f"[{label}] {name} − {ref}: {m:+.5f} [{lo:+.5f},{hi:+.5f}] 年別 {out[name]['by_year']}", flush=True)
    out["_races"] = int(len(st))
    out["_market_loss"] = float(losses["market"].mean())
    return out


def main() -> None:
    h, groups = load()
    d = h.race_date
    tr = (d <= TRAIN_END).to_numpy()
    va = ((d > TRAIN_END) & (d <= VALID_END)).to_numpy()
    ev = ((d >= C.V_START) & (d <= C.V_END)).to_numpy()
    report = {"groups": groups}
    sets = {"F0": ["F0"], "F1": ["F0", "F1"], "F1b": ["F0", "F1b"], "F2": ["F0", "F2"], "F3": ["F0", "F3"],
            "F4": ["F0", "F4"], "F5": ["F0", "F1", "F1b", "F2", "F3", "F4"]}
    report["win"] = run(h, groups, sets, tr, va, ev, "win", "単勝")
    hp = h[h.w3_final.notna() & h.pm.notna()].reset_index(drop=True)
    groups_p = dict(groups, F0=groups["F0"] + ["log_pm"])
    dp = hp.race_date
    report["place"] = run(hp, groups_p, {"F0": ["F0"], "F5": ["F0", "F1", "F1b", "F2", "F3", "F4"]},
                          (dp <= TRAIN_END).to_numpy(), ((dp > TRAIN_END) & (dp <= VALID_END)).to_numpy(),
                          ((dp >= C.V_START) & (dp <= C.V_END)).to_numpy(), "place", "複勝")
    # TYB 直前情報(2023〜・期間を分ける)
    ht = h[h.race_date >= TYB_SPLIT[0]].reset_index(drop=True)
    has = ht.groupby("race_id").tyb_paddock_mark.transform(lambda s: s.notna().mean())
    report["tyb_coverage"] = float(ht.tyb_paddock_mark.notna().mean())
    ht = ht[has >= 0.5].reset_index(drop=True)
    dt_ = ht.race_date
    report["win_tyb"] = run(ht, groups, {"F0": ["F0"], "F6": ["F0", "F6"], "F5": ["F0", "F1", "F1b", "F2", "F3", "F4"],
                                         "F5+F6": ["F0", "F1", "F1b", "F2", "F3", "F4", "F6"]},
                            (dt_ <= TYB_SPLIT[1]).to_numpy(), ((dt_ > TYB_SPLIT[1]) & (dt_ <= TYB_SPLIT[2])).to_numpy(),
                            ((dt_ > TYB_SPLIT[2]) & (dt_ <= C.V_END)).to_numpy(), "win", "単勝・直前情報")
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
