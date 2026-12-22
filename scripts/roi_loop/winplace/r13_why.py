"""第 13 回の採点の後の点検(記述だけ・判定には使わない)。別の計算での再集計と、期待と実際のずれ。

  training/.venv/bin/python scripts/roi_loop/winplace/r13_why.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r13 as R

K = R.KEYS


def part(base: pd.DataFrame, ab: list[pd.DataFrame], years: range, panel: pd.DataFrame) -> pd.DataFrame:
    o = R.frame(base, np.mean([a.B_le_place for a in ab], axis=0), years)
    p = panel[K + ["started", "res_place", "fin_place", "hjc_place_n"]]
    o = o.merge(p, on=K, validate="one_to_one")  # settle を使わず、払戻の列から直接数える
    return o[o.started.astype(bool) & (o.hjc_place_n > 0)]


def line(b: pd.DataFrame, ev: str) -> dict:
    return {"bets": len(b), "roi": round(float(b.res_place.sum() / 100 / len(b)), 4), "expected": round(float(b[ev].mean()), 4),
            "final_over_decision_odds_median": round(float((b.fin_place / b.Op).median()), 4)}


def main() -> None:
    pn = R.full_panel()
    d0 = pd.read_parquet(R.BASE / "dev/base_tyb.parquet")
    d0 = d0[d0.year >= 2010].reset_index(drop=True)
    a0 = [pd.read_parquet(R.BASE / f"dev/ab_tyb_{s}.parquet") for s in R.D.SEEDS]
    d1 = pd.read_parquet(R.OUT / "base_tyb.parquet")
    d1 = d1[d1.year >= 2019].reset_index(drop=True)
    a1 = [pd.concat([pd.read_parquet(R.OUT / f"b_{s}_{y}.parquet") for y in R.SCORE], ignore_index=True) for s in R.D.SEEDS]
    rep = {}
    for name, o in (("2010-2018", part(d0, a0, R.DEV, pn)), ("2019-2026", part(d1, a1, R.SCORE, pn))):
        rep[name] = {"new_100": line(o[o.ev_new >= 1], "ev_new"), "screen_120": line(o[o.ev_now >= 1.2], "ev_now"), "all_horses": line(o, "ev_new"),
                     "new_100_by_odds": {str(k): line(g, "ev_new") for k, g in o[o.ev_new >= 1].groupby(pd.cut(o.Op, [0, 3, 5, 10, 20, 9999]), observed=True)},
                     "new_bands": {str(k): line(g, "ev_new") for k, g in o.groupby(pd.cut(o.ev_new, [0, .7, .8, .9, 1, 1.1, 1.2, 9]), observed=True)}}
    (R.DOC / "r13-why.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
    for k, v in rep.items():
        for a, b in v.items():
            print(k, a, *(b.items() if a.startswith(("new_b", "new_100_")) else [b]), sep="\n  " if a.startswith(("new_b", "new_100_")) else " ")


main()
