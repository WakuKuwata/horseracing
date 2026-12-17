"""place-timed-dev-v1: 前日・10 時の複勝の参考の買いの開発(docs/roi-loop-20261211/place-timed-dev-prereg.json)。

  training/.venv/bin/python scripts/roi_loop/winplace/place_timed.py t10 extra|base|leak|fit SEED   # 10 時の A・B(改訂 1 回目の作り)
  training/.venv/bin/python scripts/roi_loop/winplace/place_timed.py judge                          # 60 案の入れ子の選択・1 案の固定・進む条件

前日の A・B は dev_r1 の既存の予測をそのまま使う。2019 年以降の行は dev.panel が読み込む時点で捨てる。
dev.py・dev_r1.py は書き換えず、置き場所と時点だけを差し替えて使う。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dev as D  # noqa: E402
import dev_r1 as R1  # noqa: E402

DOC = D.DOC / "place-timed-dev-results.json"
OUT = D.OUT / "place_timed"
TPS = ("prev", "t10")
MODELS, THR, CAP, UNIT = ("A", "B"), (0.90, 0.95, 1.00, 1.05, 1.10), (None, 5, 3), ("top1", "all")
CANDS = [(m, t, c, u) for m in MODELS for t in THR for c in CAP for u in UNIT]
LINE, MIN_N, MIN_HITS, NEAR = 0.90, 300, 30, 0.95
ALPHA = 0.05 / 72
YEARS_FUTURE = 7.85  # 2019-01-01〜2026-11-08
RECENT = (2016, 2017, 2018)


def place(tp: str) -> Path:
    return D.OUT / ("dev_r1" if tp == "prev" else f"dev_r1_{tp}")


def setup(tp: str) -> None:
    """dev_r1 を時点 tp・置き場所 place(tp) に向ける(学習の設定は dev_r1.configure のまま)。"""
    R1.TP, R1.OUT1 = tp, place(tp)
    R1.configure()


# ---------- 選び方と判定(純粋な関数) ----------
def lower(cost: np.ndarray, paid: np.ndarray, z: float = 1.6448536269514722) -> tuple[float, float, float]:
    """開催日でまとめた回収率・片側の下限(既定は 95%)・標準誤差。"""
    keep = cost > 0
    c, p = cost[keep], paid[keep]
    if len(c) < 2:
        return math.nan, -math.inf, math.inf
    roi = p.sum() / c.sum()
    e = p - roi * c
    se = math.sqrt(len(c) / (len(c) - 1) * (e ** 2).sum()) / c.sum()
    return float(roi), float(roi - z * se), float(se)


def select(books: list[dict], sel: np.ndarray, z: float | None = None) -> int | None:
    """登録した選び方: 下限 ≥ 0.90・300 点・的中 30 の中で、レース数が最大の 95% 以上 → 的中率 → 下限 → 番号。
    下限の z は追補 1 で採点の同時の臨界値 Φ⁻¹(1 − α/2) にそろえた(既定)。"""
    z = INNER_Z if z is None else z
    rows = []
    for i, t in enumerate(books):
        n, hits = t["n"][sel].sum(), t["hits"][sel].sum()
        if n < MIN_N or hits < MIN_HITS:
            continue
        _, lb, _ = lower(t["cost"][sel], t["paid"][sel], z)
        if lb < LINE:
            continue
        rows.append((i, t["races"][sel].sum(), hits / n, lb))
    if not rows:
        return None
    mx = max(r[1] for r in rows)
    near = sorted((r for r in rows if r[1] >= NEAR * mx), key=lambda r: (-r[2], -r[3], r[0]))
    return near[0][0]


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def phi_inv(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if phi(mid) < p else (lo, mid)
    return (lo + hi) / 2


def power(roi: float, se_dev: float, n_dev: float, n_future: float, points: int = 2) -> float:
    """採点(2019〜26)で同時下限が 0.90 以上になる見込み。標準誤差は点数の比で縮める。"""
    se = se_dev * math.sqrt(n_dev / n_future)
    crit = phi_inv(1 - ALPHA / points)
    return phi((roi - LINE) / se - crit)


def gate(nest: dict, by_year: dict[int, float | None], top10_zero: float, pw: float) -> dict:
    """進む条件。買わなかった年は 0.90 未満と数える。"""
    good = sum(v is not None and v >= LINE for v in by_year.values())
    c = {"1_lower": nest["lower"] >= LINE, "2_years": good >= 5, "3_top10_zero": top10_zero >= LINE, "4_power": pw >= 0.50}
    return c | {"pass": all(c.values()), "years_at_or_above": good}


INNER_Z = phi_inv(1 - ALPHA / 2)  # 追補 1: 選ぶ線を採点の同時の臨界値にそろえる


# ---------- 実データ ----------
def books_for(tp: str):
    D.DEV = place(tp)
    o = D.oos(tp)
    b = D.Book(o)
    op = o.Op.to_numpy()
    hundred = np.full(len(o), 100.0)
    masks = [D.pick((o[f"{m}_place"] * o.Op).to_numpy(), op, b.rid, t, c, u) for m, t, c, u in CANDS]
    return o, b, masks, [b.tickets({"place": m}, {"place": hundred}) for m in masks]


def stats(t: dict, b, sel: np.ndarray) -> dict:
    roi, lb, se = lower(t["cost"][sel], t["paid"][sel])
    tk = t["tickets"][np.isin(t["tickets"].day, np.flatnonzero(sel))].paid.to_numpy()
    cost = t["cost"][sel].sum()
    by = {}
    for y in np.unique(b.day_year[sel]):
        s = sel & (b.day_year == y)
        by[int(y)] = None if t["cost"][s].sum() == 0 else float(t["paid"][s].sum() / t["cost"][s].sum())
    return {"roi": roi, "lower": lb, "se": se, "tickets": float(t["n"][sel].sum()), "hits": float(t["hits"][sel].sum()),
            "races": float(t["races"][sel].sum()), "race_share": float(t["races"][sel].sum() / b.eligible[sel].sum()),
            "hit_rate": float(t["hits"][sel].sum() / max(t["n"][sel].sum(), 1)),
            "top10_zero": float((t["paid"][sel].sum() - np.sort(tk)[::-1][:10].sum()) / cost) if cost else math.nan,
            "refund_share": float(t["refund"][sel].sum() / max(cost + t["refund"][sel].sum(), 1)), "by_year": by}


def judge_tp(tp: str) -> dict:
    o, b, masks, books = books_for(tp)
    panel = D.panel()
    chosen, parts, plans = {}, [], []
    for y in range(D.OUTER_FROM, D.LAST + 1):
        i = select(books, b.day_year < y)
        chosen[y] = None if i is None else list(CANDS[i])
        if i is not None:
            parts.append((books[i], b.day_year == y))
            plans.append((y, {"place": masks[i] & (o.year == y).to_numpy()}))
    outer, every = b.day_year >= D.OUTER_FROM, np.ones(len(b.days), bool)
    nest = D._sum(parts, b)
    if plans:
        R1.check_settlement(o, b, panel, plans, nest)
    ns = stats(nest, b, outer) if parts else None
    i = select(books, every)
    fixed = None
    if i is not None:
        R1.check_settlement(o, b, panel, [(y, {"place": masks[i] & (o.year == y).to_numpy()}) for y in range(D.DEV_FROM, D.LAST + 1)], books[i])
        fs = stats(books[i], b, every)
        per_year = {y: books[i]["n"][b.day_year == y].sum() for y in RECENT}
        n_future = float(np.mean(list(per_year.values()))) * YEARS_FUTURE
        roi_true = min(ns["roi"], fs["roi"]) if ns else fs["roi"]
        fixed = {"candidate": list(CANDS[i]), **fs, "n_future": n_future, "roi_assumed": roi_true,
                 "power_two_points": power(roi_true, fs["se"], fs["tickets"], n_future, 2),
                 "power_one_point": power(roi_true, fs["se"], fs["tickets"], n_future, 1)}
    by_outer = {y: (ns["by_year"].get(y) if ns else None) for y in range(D.OUTER_FROM, D.LAST + 1)}
    g = gate(ns, by_outer, ns["top10_zero"], fixed["power_two_points"]) if ns and fixed else {"pass": False, "why": "NO_POLICY"}
    tab = pd.DataFrame([{"model": m, "thr": t, "cap": c, "unit": u, **{k: v for k, v in stats(bk, b, every).items() if k != "by_year"}}
                        for (m, t, c, u), bk in zip(CANDS, books)])
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / f"policies_{tp}.csv", index=False)
    return {"chosen": chosen, "nested_2013_2018": ns, "fixed_2010_2018": fixed, "gate": g,
            "eligible_all_years": int(sum(lower(bk["cost"], bk["paid"], INNER_Z)[1] >= LINE and bk["n"].sum() >= MIN_N for bk in books)),
            "settlement": "identical by day and ticket (frames.settle)"}


def judge() -> None:
    sha = lambda n: __import__("hashlib").sha256((D.DOC / n).read_bytes()).hexdigest()  # noqa: E731
    rep = {"name": "place-timed-dev-v1", "prereg_sha256": sha("place-timed-dev-prereg.json"),
           "addendum_1_sha256": sha("place-timed-dev-addendum-1.json"), "alpha": ALPHA, "inner_z": INNER_Z}
    for tp in TPS:
        rep[tp] = judge_tp(tp)
        print(tp, json.dumps(rep[tp]["gate"]), json.dumps(rep[tp]["fixed_2010_2018"] and {k: rep[tp]["fixed_2010_2018"][k] for k in ("candidate", "roi", "lower", "race_share", "hit_rate", "power_two_points")}), flush=True)
    DOC.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "judge":
        judge()
    else:
        setup(a[0])
        {"extra": R1.extra, "base": R1.base, "leak": R1.leak, "fit": lambda: R1.fit(int(a[2]))}[a[1]]()
