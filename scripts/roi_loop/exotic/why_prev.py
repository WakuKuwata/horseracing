"""前日の馬単の割安はどこで消えるか(docs/roi-loop-20261211/exotic-why-prev-plan-20261219.md)。2010〜2014 年だけを出す。

  training/.venv/bin/python scripts/roi_loop/exotic/why_prev.py   # → docs/roi-loop-20261211/exotic-why-prev.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402

OUT = D.DOC / "exotic-why-prev.json"
YEARS = range(2010, 2015)  # 2015〜2018 は確かめる用に取っておく
PLAN = {"thr": 1.25, "cap": 100.0, "per_race": 3, "stake": "target100000"}
TYB_PLAN = {"thr": 1.1, "cap": None, "per_race": 10, "stake": "target100000"}  # 12-19 の時点ごとの判定の 30 分前の最終案
K = ["race_id", "combo"]


def load(tp: str) -> pd.DataFrame:
    t = pd.read_parquet(D.OUT / f"combos_{tp}_exacta.parquet")
    return t[t.year <= 2014].reset_index(drop=True)


def chosen(t: pd.DataFrame, plan: dict) -> pd.DataFrame:
    x, _ = D.recalibrate(t, years=YEARS)
    m = t.year.isin(list(YEARS)).to_numpy()
    t, x = t[m].reset_index(drop=True), x[m]
    s = D.bets(t, x, plan, *D.ranking(t, x))
    return t.assign(x=x, stake=s)


def final_price() -> pd.DataFrame:
    """確定の単勝オッズから Harville で作った馬単の推定の値段(買った組の分だけ)。"""
    h = pd.read_parquet(D.ROOT / "artifacts/roi_loop/winplace/panel.parquet",
                        columns=["race_id", "horse_number", "year", "fin_win"])
    h = h[h.year.isin(list(YEARS)) & h.fin_win.gt(0)]
    h["q"] = (1 / h.fin_win) / (1 / h.fin_win).groupby(h.race_id).transform("sum")
    return h.set_index(["race_id", "horse_number"]).q


def roi(g: pd.DataFrame) -> dict:
    v = g[~g.refund]
    c, p = v.stake.sum(), (v.stake * v.yen / 100).sum()
    return {"bets": int(len(v)), "hits": int(v.hit.sum()), "roi": float(p / c) if c else None}


def by_bins(b: pd.DataFrame, col: str, q: int = 5) -> dict:
    out = {}
    have = b[b[col].notna()]
    if len(have):
        cut = pd.qcut(have[col], q, duplicates="drop")
        for k, g in have.groupby(cut, observed=True):
            out[f"{k.left:.3f}〜{k.right:.3f}"] = roi(g)
    out["欠け"] = roi(b[b[col].isna()])
    return out


def main() -> None:
    prev = chosen(load("prev"), PLAN)
    b = prev[prev.stake > 0].copy()
    for tp in ("t10", "tyb"):
        t = load(tp)
        if tp == "tyb":
            ct = chosen(t, TYB_PLAN)
            b = b.merge(ct[[*K, "x", "stake"]].rename(columns={"x": "x_tyb", "stake": "stake_tyb"}), on=K, how="left")
        t = t[t.year.isin(list(YEARS))]
        b = b.merge(t[[*K, "price"]].rename(columns={"price": f"price_{tp}"}), on=K, how="left")
        b[f"r_{tp}"] = b[f"price_{tp}"] / b.price
    q = final_price()
    a = b.combo.str.slice(0, 2).astype(int)
    c = b.combo.str.slice(3, 5).astype(int)
    qi = q.reindex(list(zip(b.race_id, a, strict=True))).to_numpy()
    qj = q.reindex(list(zip(b.race_id, c, strict=True))).to_numpy()
    b["price_final"] = 0.75 / (qi * qj / (1 - qi))
    b["r_final"] = b.price_final / b.price
    v = b[~b.refund]
    hit = v[v.hit]
    out = {
        "years": [YEARS.start, YEARS.stop - 1],
        "all": roi(b),
        "by_year": {int(y): roi(g) for y, g in b.groupby("year")},
        "price_ratio_median": {k: float(v[f"r_{k}"].median()) for k in ("t10", "tyb", "final")},
        "price_ratio_share_below_1": {k: float((v[f"r_{k}"] < 1).mean()) for k in ("t10", "tyb", "final")},
        "by_r_tyb": by_bins(b, "r_tyb"),
        "by_r_t10": by_bins(b, "r_t10"),
        "by_r_final": by_bins(b, "r_final"),
        "by_x_tyb": by_bins(b, "x_tyb"),
        "actual_over_estimate_on_hits_median": {
            "prev": float((hit.yen / 100 / hit.price).median()),
            "tyb": float((hit.yen / 100 / hit.price_tyb).median()),
            "final": float((hit.yen / 100 / hit.price_final).median()),
        },
        "overlap_with_tyb_plan": {"share_of_prev_bets_also_bought_at_tyb": float((v.stake_tyb > 0).mean()),
                                  "also_bought": roi(b[b.stake_tyb > 0]), "not_bought_at_tyb": roi(b[~(b.stake_tyb > 0)])},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
