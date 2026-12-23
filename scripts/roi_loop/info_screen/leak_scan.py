"""列に、レースの後に付けられた値が混ざっていないかの検査(第 18 回で厩舎ランクの 2007〜10 年に見つかったため作成)。

  training/.venv/bin/python scripts/roi_loop/info_screen/leak_scan.py

列ごと・年ごとに、値の区切りごとの「1 着の数 − 確定オッズの見込み」が、運だけのときより大きいかをカイ二乗で見る。
市場に対して 1 列だけで大きな情報があり、ある年を境に消える列は、後から付けた値を疑う。2018 年までだけを読む。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cond as C
import r18

LINE = 1e-6


def main() -> None:
    m, _, feats = r18.tables(C.A + C.B)
    h = pd.read_parquet(C.TABLE, columns=[*C.KEYS, "race_date", "odds", "finish_order", "entry_status", "track_code"])
    h = h[(h.entry_status == "started") & h.track_code.isin([1, 2]) & h.race_date.dt.year.between(2003, 2018)]
    q = 1 / h.odds
    q = q / q.groupby(h.race_id).transform("sum")
    d = h[C.KEYS].assign(y=h.race_date.dt.year, r=h.finish_order.eq(1) - q, s=q * (1 - q)).merge(m[[*C.KEYS, *feats]], on=C.KEYS, validate="one_to_one")
    rows = []
    for c in feats:
        v = pd.to_numeric(d[c], errors="coerce").astype(float)
        b = v if v.nunique() <= 20 else pd.qcut(v, 12, duplicates="drop", labels=False)
        g = d[["y", "r", "s"]].assign(b=b.fillna(-1)).groupby(["y", "b"])[["r", "s"]].sum()
        g = g[g.s > 5]
        z = (g.r**2 / g.s).groupby("y").agg(["sum", "size"])
        rows += [{"col": c, "year": int(y), "ratio": k["sum"] / k["size"], "p": chi2.sf(k["sum"], k["size"])} for y, k in z.iterrows()]
    t = pd.DataFrame(rows)
    print("列", len(feats), "検査した組", len(t), "線", LINE)
    bad = t[t.p < LINE]
    print("線を超えた組:", "なし" if bad.empty else "\n" + bad.round(2).to_string(index=False))
    print("厩舎ランクを除いた上位:\n" + t[t.col != "a_stable_rank"].nsmallest(12, "p").to_string(index=False))


if __name__ == "__main__":
    main()
