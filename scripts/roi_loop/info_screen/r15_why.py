"""第 15 回の後の点検(2010〜2018 年だけ・記述だけ・判定には使わない)。なぜ当たりやすさの改善が回収率に出ないか。

  live/.venv/bin/python scripts/roi_loop/info_screen/r15_why.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import r15 as X

R, KEYS, WK = X.R, X.KEYS, X.WK


def main() -> None:
    h = R.panel(2018)
    f15, _ = X.with_text(2018)
    f = R.both_f(2018).rename(columns={"f_old": "f13", "f_new": "f14"}).merge(f15[[*KEYS, "f_new"]].rename(columns={"f_new": "f15"}), on=KEYS)
    u = R.W.universe(h, "tyb")
    u = u[u.year.isin(list(X.DEV)) & (u.lead <= 30)].merge(h[[*WK, "horse_id", "race_date", "started", "res_win", "fin_win"]].drop(columns="race_date"), on=WK).merge(f, on=KEYS)
    u = u.sort_values(WK).reset_index(drop=True)
    q = np.log(u.qw)
    u["f0"] = 0.0
    names = {"f0": "市場だけ", "f13": "今の本番の補正", "f14": "+流れ", "f15": "+流れ+文章"}
    for c in names:
        u["ev_" + c] = R.r6._softmax((q + u[c]).to_numpy(), u.race_id) * u.Ow
    s = u[u.started.astype(bool) & u.fin_win.gt(0)].reset_index(drop=True)
    full = s.groupby("race_id").race_id.transform("size")
    s = s[full >= 5].reset_index(drop=True)
    inv = 1 / s.fin_win
    lq = np.log(inv / inv.groupby(s.race_id).transform("sum"))
    # 一番当たる形(確定の市場+流れ+文章)の確率で見た、確定オッズでの期待回収率。結果の運を除いた見積もり
    s["best"] = R.r6._softmax((lq + s.f15).to_numpy(), s.race_id) * s.fin_win
    s["pay"] = s.res_win / 100
    rep = {"rows": len(s)}
    n0 = int((s.ev_f13 >= 1).sum())
    for c, label in names.items():
        if c == "f0":
            continue
        for kind, x in (("期待値1.00以上", s[s["ev_" + c] >= 1]), ("今と同じ点数", s.nlargest(n0, "ev_" + c))):
            rep[f"{label}|{kind}"] = {"bets": len(x), "actual": round(float(x.pay.mean()), 4), "by_best_prob": round(float(x.best.mean()), 4),
                                      "said": round(float(x["ev_" + c].mean()), 4), "odds_final_over_decision": round(float((x.fin_win / x.Ow).mean()), 4)}
    a, b = s.ev_f15 >= 1, s.ev_f14 >= 1
    for label, m in (("文章で新しく買う", a & ~b), ("文章で買わなくなる", b & ~a), ("両方買う", a & b)):
        x = s[m]
        rep[label] = {"bets": len(x), "actual": round(float(x.pay.mean()), 4), "by_best_prob": round(float(x.best.mean()), 4),
                      "ev_before": round(float(x.ev_f14.mean()), 4), "ev_after": round(float(x.ev_f15.mean()), 4)}
    # 回収率の差のぶれ: 点数を同じにした 2 つの買い方の差の標準誤差(開催日ごとの復元抽出)
    p, w = s.nlargest(n0, "ev_f15").index, s.nlargest(n0, "ev_f14").index
    day = s.race_date.dt.normalize()
    g = pd.DataFrame({"n": s.pay.where(s.index.isin(p), 0).groupby(day).sum(), "o": s.pay.where(s.index.isin(w), 0).groupby(day).sum()}).to_numpy()
    m = np.random.default_rng(1).multinomial(len(g), np.full(len(g), 1 / len(g)), 4000) @ (g[:, 0] - g[:, 1]) / n0
    rep["same_count_diff_se"] = round(float(m.std()), 4)
    # 情報の大きさと回収率: 補正を 0 から段階的に足したとき
    for k in (0.25, 0.5, 0.75, 1.0):
        ev = R.r6._softmax((q + k * u.f15).to_numpy(), u.race_id) * u.Ow
        x = s.assign(e=ev.reindex(u.index).set_axis(pd.MultiIndex.from_frame(u[WK])).reindex(pd.MultiIndex.from_frame(s[WK])).to_numpy()).nlargest(n0, "e")
        rep[f"補正の {k:g} 倍・同じ点数"] = {"actual": round(float(x.pay.mean()), 4), "by_best_prob": round(float(x.best.mean()), 4)}
    (R.DOC / "r15-why.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    for k, v in rep.items():
        print(k, v)


main()
