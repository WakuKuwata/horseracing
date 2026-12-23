"""第 18 回: 第 16 回のまとめ(141 列)に、今回の出走条件(A)と市場の見込みとの差の実績(B)を足して物差しで比べる(2026-12-23)。

  training/.venv/bin/python scripts/roi_loop/info_screen/r18.py same SEED YEAR        # 列を足さずに作り直し、第 16 回の値とビット一致するか
  training/.venv/bin/python scripts/roi_loop/info_screen/r18.py fit ARM [SEED …]      # cond | rec | both。2003〜2018 年を毎年学び直す
  live/.venv/bin/python scripts/roi_loop/info_screen/r18.py simulate WORLD N0 N1       # 正解のわかる模擬(結果は使わない)
  live/.venv/bin/python scripts/roi_loop/info_screen/r18.py dev                        # 2010〜2018 年の判定(1 回だけ)

決まりは docs/roi-loop-20261211/r18-prereg.json と r18-addendum-1.json。学び方は第 16 回と同じで、足す列だけが違う。2019 年以降は読まない。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cond
import r17

Y, R, KEYS = r17.Y, r17.R, r17.KEYS
OUT = cond.OUT
r17.OUT = OUT
LEAK = {"a_stable_rank"}  # 厩舎ランクは 2007〜10 年に後から付けた値が入っている(追記 1)。全年で使わない
COND = [c for c in cond.A if c not in LEAK]
ADD = {"cond": COND, "rec": cond.B, "both": COND + cond.B}
NAMES = {"cond": "今回の出走条件", "rec": "市場の見込みとの差の実績", "both": "両方"}
r17.NAMES = NAMES
ARMS = tuple(ADD)


def tables(new: list[str]):
    h, e, feats = r17.tables()
    x = pd.read_parquet(OUT / "features.parquet", columns=[*KEYS, *new])
    n = len(h)
    if new:
        if x[KEYS].duplicated().any():
            raise SystemExit("KEYS")
        h, e = (t.merge(x, on=KEYS, how="left", validate="one_to_one") for t in (h, e))
    if len(h) != n:
        raise SystemExit("ROWS_DIFFER")
    return h, e, feats + new


def fit(arm: str, seeds: list[int], years=None) -> None:
    o = OUT / arm
    o.mkdir(parents=True, exist_ok=True)
    h, e, feats = tables(ADD[arm])
    for seed in seeds:
        for y in years or r17.YEARS:
            f = o / f"f_{seed}_{y}.parquet"
            if f.exists():
                continue
            x, n = r17.one(h, e, feats, "now", seed, y, None)
            x.to_parquet(f, index=False)
            print(json.dumps({"arm": arm, "seed": seed, "year": y, "trees": n, "cols": len(feats)}), flush=True)


def same(seed: int, y: int) -> None:
    h, e, feats = tables([])
    x, n = r17.one(h, e, feats, "now", seed, y, None)
    z = x.merge(pd.read_parquet(r17.r16.OUT / f"f_{seed}_{y}.parquet"), on=KEYS)
    print({"trees": n, "rows": len(x), "matched": len(z), "max_diff": float((z.f_x - z.f_y).abs().max())})


def dev() -> None:
    target = R.once("r18-dev.json")
    rep, y, full = r17.judge(ARMS, ARMS, 2.394)  # 3 つ同時に見るので 98.3% の幅
    ok = rep["pass"]
    singles = [a for a in ok if a != "both"]
    best = max(singles, key=lambda a: rep["arms"][a]["yard"]) if singles else None
    if "both" in ok and (best is None or y.value(*full, "both", best)["diff"] > 0):
        rep["choose"] = "both"
    else:
        rep["choose"] = best
    if "both" in ok and best:
        rep["both_vs_best_single"] = {"single": best, **y.value(*full, "both", best)}
    p, yr = full[0], y.year[y.dev]
    rep["by_year"] = {int(k): {c: [round(float((p * y.odds)[y.pick[c] & (yr == k)].mean()), 4), round(float(y.pay[y.pick[c] & (yr == k)].mean()), 4)] for c in ("tree", *ARMS)} for k in Y.DEV}
    R.dump(target, rep)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "same":
        same(int(a[1]), int(a[2]))
    elif a[0] == "fit":
        fit(a[1], [int(s) for s in a[2:]] or list(Y.SEEDS))
    elif a[0] == "simulate":
        ready = r17.load(ARMS)
        Y.OUT, Y.load = OUT, lambda: ready
        Y.simulate(a[1], int(a[2]), int(a[3]))
    elif a[0] == "dev":
        dev()
