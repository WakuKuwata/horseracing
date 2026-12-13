"""確定市場を物差しにした単勝の検証(2026-12-11・探索・記述のみ。購入の採点は round_06 で台帳へ)。

  training/.venv/bin/python scripts/roi_loop/final_market_study.py   # → docs/roi-loop-20261211/final-market-study.json

資料 docs/research/win-market-odds-20261211.md の第 6 節を、次の順で測る:
  0. 監査   直前オッズ(TYB)の取得時刻・全頭そろうレース率・年/場/レース番号別の欠け
  1. 物差し  モデル(前日モデル p_pre・v5)を、確定市場と 17 分前市場に足したときの対数損失差(係数は D・開催日区間)
  2. 過大評価 モデル勝率帯 × 市場/モデル比の帯(境界は D で固定)の予測・市場・実勝率。全頭と現行候補(p_pre で模す)
  3. 予想確定オッズ(final_forecast.py の出力があれば) 勝ち馬の確定オッズの予想誤差と、期待値帯ごとの実回収率
D = 2023-01-01〜2023-11-08(直前オッズが 2023 年からのため)、V = 2023-11-09〜2026-11-08(既読・探索)。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

D_START = pd.Timestamp("2023-01-01")
OUT = C.ROOT / "docs" / "roi-loop-20261211" / "final-market-study.json"
BOOT = 4000


class Races:
    """勝ち馬 1 頭・全頭の価格がそろうレースの行列表現(レース内正規化・softmax 用)。"""

    def __init__(self, h: pd.DataFrame):
        h = h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
        self.h = h
        self.y = (h.win_payout > 0).to_numpy()
        self.start = np.flatnonzero(~h.race_id.duplicated().to_numpy())
        self.race = np.repeat(np.arange(len(self.start)), np.diff(np.r_[self.start, len(h)]))
        dates = h.race_date.to_numpy()[self.start]
        self.dev = dates <= np.datetime64(C.D_END)
        self.days = dates

    def norm(self, v):
        return v / np.add.reduceat(v, self.start)[self.race]

    def loss(self, prob):
        return -np.log(prob[self.y])

    def fit(self, feats):
        """レース内 softmax(Σ w·log 特徴)の係数を D の勝ち馬対数損失で決める。"""
        F = np.column_stack(feats)
        dev_rows = self.dev[self.race]

        def prob(w):
            z = F @ w
            return self.norm(np.exp(z - np.maximum.reduceat(z, self.start)[self.race]))

        def obj(w):
            v = prob(w)
            return self.loss(v)[self.dev].mean(), (v - self.y)[dev_rows] @ F[dev_rows] / self.dev.sum()

        r = minimize(obj, np.ones(F.shape[1]) / F.shape[1], jac=True, method="BFGS", tol=1e-9)
        return r.x, prob(r.x)

    def apply(self, feats, w):
        """係数 w の softmax(Σ w·log 特徴)をレース内で正規化。"""
        z = np.column_stack(feats) @ np.asarray(w)
        return self.norm(np.exp(z - np.maximum.reduceat(z, self.start)[self.race]))

    def boot_diff(self, a, b, mask=None):
        """V の (a − b) の対数損失差。開催日を復元抽出した 95% 区間。"""
        m = ~self.dev if mask is None else (~self.dev & mask)
        d = (self.loss(a) - self.loss(b))[m]
        t = pd.DataFrame({"d": d, "n": 1}).groupby(self.days[m]).sum().to_numpy()
        w = np.random.default_rng(11).multinomial(len(t), np.full(len(t), 1 / len(t)), BOOT)
        s, c = (w @ t).T
        lo, hi = np.quantile(s / c, [0.025, 0.975])
        return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "races": int(m.sum())}


def audit(h0: pd.DataFrame, elig: set) -> dict:
    r = h0.groupby("race_id").agg(date=("race_date", "first"), venue=("venue_code", "first"), no=("race_number", "first"),
                                  lead=("x_tyb_min", "first"), all_tyb=("odds_tyb", lambda s: bool((s > 0).all())),
                                  any_tyb=("odds_tyb", lambda s: bool((s > 0).any())))
    r = r[r.date >= D_START]
    r["ok"] = r.index.isin(elig)
    r["year"] = r.date.dt.year
    lead = r.lead.dropna()
    return {
        "races": int(len(r)),
        "any_tyb": float(r.any_tyb.mean()),
        "all_runners_tyb": float(r.all_tyb.mean()),
        "lead_3_30": float(r.lead.between(*C.TYB_LEAD).mean()),
        "eligible_all_timings": float(r.ok.mean()),
        "lead_minutes_quantiles": {str(k): float(v) for k, v in lead.quantile([0, .01, .1, .5, .9, .99, 1]).items()},
        "eligible_by_year": {str(k): round(float(v), 4) for k, v in r.groupby("year").ok.mean().items()},
        "eligible_by_venue_min": float(r.groupby("venue").ok.mean().min()),
        "eligible_by_race_number": {str(k): round(float(v), 4) for k, v in r.groupby("no").ok.mean().items()},
        "lost_reasons": {
            "no_tyb_file_or_race": int((~r.any_tyb).sum()),
            "some_runner_missing": int((r.any_tyb & ~r.all_tyb).sum()),
            "lead_outside_3_30": int((r.all_tyb & ~r.lead.between(*C.TYB_LEAD)).sum()),
            "other_timing_missing": int((r.all_tyb & r.lead.between(*C.TYB_LEAD) & ~r.ok).sum()),
        },
    }


def yardstick(R: Races) -> dict:
    h = R.h
    q = {t: R.norm(1 / h[TC].to_numpy()) for t, TC in [("prev", "k_kijun_odds"), ("t10", "odds_t10"), ("tyb", "odds_tyb"),
                                                         ("final", "odds")]}
    models = {"p_pre": R.norm(h.p_pre.to_numpy()), "v5_tyb": R.norm(h.p_v5_tyb.to_numpy()),
              "v5_final": R.norm(h.p_v5_ens15.to_numpy())}
    out = {"market_alone": {}, "add_to_market": {}, "years": {}}
    adj = {}
    for t, v in q.items():
        w, adj[t] = R.fit([np.log(v)])
        out["market_alone"][t] = {"loss_V": float(R.loss(adj[t])[~R.dev].mean()), "exponent": float(w[0])}
    for a, b in [("prev", "t10"), ("t10", "tyb"), ("tyb", "final")]:
        out["market_alone"][f"{a}->{b}"] = R.boot_diff(adj[b], adj[a])
    for base in ("tyb", "final"):
        for name in ("p_pre", "v5_tyb") if base == "tyb" else ("p_pre", "v5_tyb", "v5_final"):
            w, both = R.fit([np.log(q[base]), np.log(models[name])])
            res = R.boot_diff(both, adj[base])
            res["exponents"] = [float(x) for x in w]
            out["add_to_market"][f"{name}+{base}"] = res
            if name == "p_pre":
                yrs = pd.DatetimeIndex(R.days).year.to_numpy()
                out["years"][f"{name}+{base}"] = {
                    str(y): R.boot_diff(both, adj[base], mask=(yrs == y)) for y in sorted(set(yrs[~R.dev]))}
    w, both = R.fit([np.log(q["tyb"]), np.log(models["p_pre"])])
    return out, {"q": q, "adj": adj, "comb_tyb": both, "comb_w": [float(x) for x in w]}


def overestimation(R: Races, parts: dict) -> dict:
    h = R.h
    p = R.norm(h.p_pre.to_numpy())
    q = parts["q"]["tyb"]
    ratio = np.log(q / p)
    dev_rows = R.dev[R.race]
    p_edges = np.r_[0, np.quantile(p[dev_rows], [.5, .7, .8, .9, .95]), 1]
    r_edges = np.r_[-np.inf, np.quantile(ratio[dev_rows], [.1, .3, .7, .9]), np.inf]
    g = h.groupby("race_id", sort=False)
    prank = g.p_pre.rank(method="min", ascending=False).to_numpy()
    orank = g.odds_tyb.rank(method="min").to_numpy()
    cand = (p * h.odds_tyb.to_numpy() > 1.2) & (prank <= 3) & (orank - prank >= 3)
    t = pd.DataFrame({"pb": np.digitize(p, p_edges[1:-1]), "rb": np.digitize(ratio, r_edges[1:-1]), "p": p, "q": q,
                      "qf": parts["q"]["final"], "y": R.y, "cand": cand, "V": ~dev_rows})
    v = t[t.V]

    def table(df):
        g2 = df.groupby(["pb", "rb"]).agg(n=("y", "size"), model=("p", "sum"), market_tyb=("q", "sum"),
                                          market_final=("qf", "sum"), actual=("y", "sum"))
        return [{"p_band": int(a), "ratio_band": int(b), **{k: float(x) for k, x in row.items()}} for (a, b), row in g2.iterrows()]

    cv = v[v.cand]
    return {
        "p_edges": [float(x) for x in p_edges], "ratio_edges": [float(x) for x in r_edges],
        "all": table(v), "candidates": table(cv),
        "candidates_total": {"n": int(len(cv)), "model": float(cv.p.sum()), "market_tyb": float(cv.q.sum()),
                             "market_final": float(cv.qf.sum()), "actual": int(cv.y.sum())},
    }


def forecast_section(R: Races, parts: dict) -> dict | None:
    h = R.h
    if "fo_tyb" not in h:  # final_forecast.py をまだ回していない
        return None
    V = ~R.dev[R.race] & np.isfinite(h.fo_tyb.to_numpy())
    y = R.y
    o_t, o_f = h.odds_tyb.to_numpy(), h.odds.to_numpy()
    pred = h.fo_tyb.to_numpy()
    pay = h.win_payout.fillna(0).to_numpy() / 100
    lr_true, lr_pred = np.log(o_f / o_t), np.log(h.fo_all_tyb.to_numpy() / o_t)
    winners = V & y
    res = {
        "drift_r2_all_V": float(1 - np.var(lr_true[V] - lr_pred[V]) / np.var(lr_true[V])),
        "winner_bias_log": {"naive_tyb": float(np.mean(np.log(o_t[winners] / o_f[winners]))),
                            "all_horse_model": float(np.mean(np.log(h.fo_all_tyb.to_numpy()[winners] / o_f[winners]))),
                            "winner_corrected": float(np.mean(np.log(pred[winners] / o_f[winners])))},
        "winner_rmse_log": {"naive_tyb": float(np.sqrt(np.mean(np.log(o_t[winners] / o_f[winners]) ** 2))),
                            "winner_corrected": float(np.sqrt(np.mean(np.log(pred[winners] / o_f[winners]) ** 2)))},
    }
    p = h.p_comb_tyb.to_numpy()
    bands = []
    for name, ev in (("naive", p * o_t), ("forecast", p * pred)):
        edges = [0, .7, .8, .9, 1.0, 1.1, 1.2, 99]
        b = np.digitize(ev, edges[1:-1])
        for i in range(len(edges) - 1):
            m = V & (b == i)
            if m.sum() == 0:
                continue
            bands.append({"ev": name, "lo": edges[i], "hi": edges[i + 1], "n": int(m.sum()), "hits": int(y[m].sum()),
                          "predicted": float(ev[m].mean()), "roi": float(pay[m].mean())})
    res["ev_bands_V"] = bands
    return res


def main() -> None:
    h0, _, _ = C.load_panel(timed=True)
    elig = C.eligible_races(h0, ["prev", "t10", "tyb", "final"])
    report = {"audit": audit(h0, elig)}
    h = h0[h0.race_id.isin(elig) & (h0.race_date >= D_START) & (h0.race_date <= C.V_END)]
    h = h[h.p_pre.notna() & h.p_v5_tyb.notna() & h.p_v5_ens15.notna()]
    wins = (h.win_payout > 0).groupby(h.race_id).sum()
    h = h[h.race_id.isin(wins[wins == 1].index)]  # 同着・不成立を除く(対数損失の定義のため)
    R = Races(h)
    report["sample"] = {"races_D": int(R.dev.sum()), "races_V": int((~R.dev).sum()), "runners": int(len(R.h))}
    report["yardstick"], parts = yardstick(R)
    report["comb_tyb_exponents"] = parts["comb_w"]
    report["overestimation"] = overestimation(R, parts)
    report["forecast"] = forecast_section(R, parts)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps({k: report[k] for k in ("sample", "comb_tyb_exponents")}, ensure_ascii=False))
    print(json.dumps(report["audit"], ensure_ascii=False)[:1500])
    print(json.dumps(report["yardstick"]["market_alone"], ensure_ascii=False))
    print(json.dumps(report["yardstick"]["add_to_market"], ensure_ascii=False))
    print(json.dumps(report["yardstick"]["years"], ensure_ascii=False))
    print(json.dumps(report["overestimation"]["candidates_total"], ensure_ascii=False))
    if report["forecast"]:
        print(json.dumps(report["forecast"], ensure_ascii=False))


if __name__ == "__main__":
    main()
