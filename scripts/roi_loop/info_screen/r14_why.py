"""第 14 回の開発・採点の後の点検(記述だけ・判定には使わない)。回収率は精算の関数を使わず、払戻の列から直接数える。

  training/.venv/bin/python scripts/roi_loop/info_screen/r14_why.py dev | score
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import r14 as R

W, B, WK = R.W, R.B, R.WK


def main(part: str) -> None:
    last, years, src, name = {"dev": (2018, R.DEV, "r14-dev", "r14-why"), "score": (2026, R.SCORE, "r14", "r14-why-score")}[part]
    h, f = R.panel(last), R.both_f(last)
    u = W.universe(h, "tyb")
    u = u[u.year.isin(list(years)) & (u.lead <= 30)].merge(h[[*WK, "horse_id", "started", "res_win", "fin_win"]], on=WK).merge(f, on=R.KEYS)
    u = u.sort_values(WK).reset_index(drop=True)
    for k in ("old", "new"):
        u[k] = B.r6._softmax((np.log(u.qw) + u[f"f_{k}"]).to_numpy(), u.race_id) * u.Ow
    s = u[u.started.astype(bool)].reset_index(drop=True)  # 取消は返還なので数えない
    s["pay"] = s.res_win / 100

    def line(x: pd.DataFrame, ev: str = "new") -> dict:
        return {"bets": len(x), "roi": round(float(x.pay.mean()), 4), "without_top10": round(float(x.pay.drop(x.pay.nlargest(10).index).sum() / len(x)), 4),
                "expected": round(float(x[ev].mean()), 4), "final_over_decision_odds": round(float((x.fin_win / x.Ow).median()), 4)}

    new, old = s.new >= 1, s.old >= 1
    n = int(old.sum())
    rep = {"new": line(s[new]), "old": line(s[old], "old"), "new_top_same_count_as_old": line(s.nlargest(n, "new")),
           "both": line(s[new & old]), "added": line(s[new & ~old]), "dropped": line(s[old & ~new], "old"),
           "by_odds": {str(k): {"new": line(g[g.new >= 1]), "old": line(g[g.old >= 1], "old")} for k, g in s.groupby(pd.cut(s.Ow, [0, 5, 10, 20, 50, 9999]), observed=True)}}
    a = json.loads((R.DOC / f"{src}.json").read_text())["accuracy_final"]["by_year"]
    if part == "dev":
        rep["accuracy_mean_2010_2012"], rep["accuracy_mean_2013_2018"] = (round(float(np.mean([v for k, v in a.items() if (int(k) <= 2012) == e])), 5) for e in (True, False))
    d = R.rows(h, f, "fin_win")
    for k, m in (("history", True), ("no_history", False)):  # 過去走のある馬が勝ったか
        x = pd.read_parquet(R.srb.OUT / "features.parquet", columns=[*R.KEYS, "r_prev_gap4"])
        w = d[d.y > 0].merge(x, on=R.KEYS)
        ids = w[w.r_prev_gap4.notna() == m].race_id.unique()
        dif = R.nll(d, "f_new", years) - R.nll(d, "f_old", years)
        rep[f"accuracy_winner_with_{k}"] = {"races": int(dif.index.isin(ids).sum()), "diff": round(float(dif[dif.index.isin(ids)].mean()), 5)}
    (R.DOC / f"{name}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    for k, v in rep.items():
        print(k, v)


main(sys.argv[1])
