"""第 25 回の点検用: 材料の列を減らしたネット(race_net と同じ形・同じ学び方)と、入力の列の混入の検査。2018 年までだけを読む。

  live/.venv/bin/python scripts/roi_loop/info_screen/r25_net.py scan            # 列ごと・年ごとに、確定の市場に対して情報が強すぎないか
  live/.venv/bin/python scripts/roi_loop/info_screen/r25_net.py fit NAME YEAR SEED
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2])]
from scripts.stable_base2007 import race_net as N

OUT = N.ROOT / "artifacts/roi_loop/info_screen/r25/net"
COLUMNS = json.loads((N.HOME / "material.json").read_text())["columns"]
CYB = [c for c in COLUMNS if c.startswith(("cyb_", "workout_"))]
LESS = {"no_cyb": CYB, "same": []}  # 名前: 抜く列(same は元の点数と同じになることの確認)


def fit(name: str, year: int, seed: int) -> None:
    path, began = OUT / name / f"{year}-{seed}.parquet", time.monotonic()
    if path.exists() or year > 2018:
        raise SystemExit("NOT_NEEDED")
    q, past = N.fold(year)
    a, n = {p: np.load(N.HOME / f"{p}.npy", mmap_mode="r")[: len(q)] for p in N.PARTS}, int(past.sum())
    keep = [i for i, c in enumerate(COLUMNS) if c not in LESS[name]]
    raw = np.asarray(a["x"])[:, keep]
    first, size = N.races(q.race_id.to_numpy(str))
    x = N.read(raw, np.asarray(a["c"]), first, N.knots(raw[:n]))
    rank, old = q.finish_order.fillna(0).to_numpy(int), first < n
    net = N.learned(x[:n], a["r"], a["t"], rank, first[old], size[old], seed)
    late = slice(n, len(q))
    score = net.score(x[late], a["r"][late], a["t"][late], first[~old] - n, size[~old])
    path.parent.mkdir(parents=True, exist_ok=True)
    q.loc[~past, N.KEY].assign(score=score).to_parquet(path, index=False)
    print(name, year, seed, len(keep), round(time.monotonic() - began), flush=True)


def scan() -> None:
    import r14 as R
    from scipy.stats import chi2
    q = pd.read_parquet(N.HOME / "rows.parquet", columns=["race_date", *N.KEY])
    on = (q.race_date < "2019-01-01").to_numpy()
    x = np.load(N.HOME / "x.npy", mmap_mode="r")[: int(on.sum())]
    q = q[on].reset_index().rename(columns={"index": "row"})
    h = R.panel(2018)
    h = h[h.started.astype(bool) & ~h.jump & h.fin_win.gt(0)]
    inv = 1 / h.fin_win
    p = inv / inv.groupby(h.race_id).transform("sum")
    d = h[N.KEY].astype(str).assign(y=h.year, r=(h.res_win > 0) - p, s=p * (1 - p)).merge(q, on=N.KEY, validate="one_to_one")
    rows = []
    for j, c in enumerate(COLUMNS):
        v = pd.Series(np.asarray(x[:, j])[d.row])
        b = (v if v.nunique() <= 20 else pd.qcut(v, 12, duplicates="drop", labels=False)).fillna(-1)
        g = d[["y", "r", "s"]].assign(b=b).groupby(["y", "b"])[["r", "s"]].sum()
        g = g[g.s > 5]
        z = (g.r**2 / g.s).groupby("y").agg(["sum", "size"])
        rows += [{"col": c, "year": int(y), "ratio": k["sum"] / k["size"], "p": chi2.sf(k["sum"], k["size"])} for y, k in z.iterrows()]
    t = pd.DataFrame(rows)
    w = t.pivot(index="col", columns="year", values="ratio").round(1)
    bad = t[t.p < 1e-6].groupby("col").size()
    print("線 1e-6 を超えた列(年の数):", bad.to_dict())
    print(w.loc[w.max(axis=1).nlargest(22).index].to_string())


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    scan() if c == "scan" else fit(a[0], int(a[1]), int(a[2]))
