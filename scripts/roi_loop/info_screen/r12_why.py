"""第 12 回の開発で、当たりやすくなったのに回収率が下がった理由(説明用・2012 年後半〜2018 年だけ・判定は変えない)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r12_why.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r12 as R

Q, KEYS, WK = R.Q, R.KEYS, R.WK
h, u = R.with_arms(R.rows(2018)[0]), R.decision_rows(2018)
u = u[u.half.between(R.EVAL_FROM, R.EVAL_TO)].reset_index(drop=True)
panel = Q.full_panel()
panel = panel[panel.year <= 2018]
u = u.merge(h[KEYS + ["s", "log_q", "odds", "y_win"]], on=KEYS, how="left", validate="one_to_one")
u = u[u[["s", "log_q"]].notna().all(axis=1).groupby(u.race_id).transform("all")].reset_index(drop=True)
th = R.walk(h, "s", sorted(u.half.unique()))
u["now"], u["new"] = u.log_qt + u.f, 0.0
u["now_fin"], u["new_fin"] = u.log_q + u.f, 0.0
for t, c in th.items():
    m = u.half == t
    u.loc[m, "new"] = u.loc[m, ["log_qt", "f", "s"]].to_numpy(float) @ c["arm"]
    u.loc[m, "new_fin"] = u.loc[m, ["log_q", "f", "s"]].to_numpy(float) @ c["arm"]
s = Q.W.settle(panel, u[WK].assign(kind="win", stake=100.0))
assert s[WK].equals(u[WK])
u["cost"], u["paid"], u["day"] = s.cost, s.paid, s.race_date.dt.normalize()
for k, o in (("now", "Ow"), ("new", "Ow"), ("now_fin", "odds"), ("new_fin", "odds")):
    u["p_" + k] = Q.r6._softmax(u[k].to_numpy(), u.race_id)
    u["ev_" + k] = u["p_" + k] * u[o]


def cell(b):
    g = b.groupby("day")[["cost", "paid"]].sum().to_numpy(float)
    roi, lb = Q.D.lower(g[:, 0], g[:, 1])
    ev = b.ev_new if b.ev_new.mean() > b.ev_now.mean() else b.ev_now
    return {"bets": len(b), "roi": round(roi, 4), "lower95": round(lb, 4), "expected": round(float(ev.mean()), 3), "wins": int(b.y_win.gt(0).sum()),
            "odds_final_over_decision_all": round(float(np.exp(np.log(b.odds / b.Ow).mean())), 4), "odds_median": float(b.Ow.median())}


a, b = u.ev_now >= 1, u.ev_new >= 1
rep = {"races": int(u.race_id.nunique()), "now": cell(u[a]), "new": cell(u[b]), "both": cell(u[a & b]), "added": cell(u[~a & b]), "dropped": cell(u[a & ~b]),
       "same_count_top_ev_new": cell(u.nlargest(int(a.sum()), "ev_new")),
       "if_decided_at_final_odds": {"now": cell(u[u.ev_now_fin >= 1]), "new": cell(u[u.ev_new_fin >= 1])}}
# 一致した馬(both)は、今の期待値の高い順に同じ点数だけ買うのと比べてどうか(結果を見た後に足した確認)
top = pd.Series(False, index=u.index)
top[u.nlargest(int((a & b).sum()), "ev_now").index] = True
both = a & b
yr = lambda m: {int(k): round(float(x.paid.sum() / x.cost.sum()), 3) for k, x in u[m].groupby("year")}
rep["agreement_vs_same_count"] = {"top_ev_now": cell(u[top]), "both_by_year": yr(both), "top_by_year": yr(top), "now_by_year": yr(a)}
days, idx = np.unique(u.day, return_inverse=True)
acc = {k: np.stack([np.bincount(idx, w * m, len(days)) for w in (u.cost, u.paid)], 1) for k, m in (("both", both), ("top", top), ("now", a))}
w = np.random.default_rng(R.SEED).multinomial(len(days), np.full(len(days), 1 / len(days)), 4000)
roi = {k: (w @ v[:, 1]) / (w @ v[:, 0]) for k, v in acc.items()}
rep["agreement_vs_same_count"]["both_minus_top_ci95"] = [round(float(v), 4) for v in np.quantile(roi["both"] - roi["top"], [0.025, 0.975])]
rep["agreement_vs_same_count"]["both_minus_now_ci95"] = [round(float(v), 4) for v in np.quantile(roi["both"] - roi["now"], [0.025, 0.975])]
g = pd.qcut(u.s - u.log_qt, 5, labels=False)
rep["by_gap_quintile(安定予測 − 判断時の市場)"] = {int(k): {"odds_final_over_decision": round(float(np.exp(np.log(x.odds / x.Ow).mean())), 4),
                                               "roi": round(float(x.paid.sum() / x.cost.sum()), 4)} for k, x in u.groupby(g)}
(R.DOC / "r12-why.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
print(json.dumps(rep, ensure_ascii=False, indent=1))
