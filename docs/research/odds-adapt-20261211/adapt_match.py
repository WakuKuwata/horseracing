"""Describe actual outcomes within D rank and pre-race market support strata."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import OUT, check, save
from adapt_score import periods


def estimate(x, high, y):
    # Compare only strata with observations on both sides, using overlap weights.
    groups = pd.factorize(list_as_index(x))[0]
    days = pd.factorize(x.race_date)[0]
    a = np.zeros((days.max() + 1, groups.max() + 1, 2, 2))
    index = (days, groups, high.loc[x.index].astype(int).to_numpy())
    np.add.at(a[:, :, :, 0], index, 1)
    np.add.at(a[:, :, :, 1], index, y.loc[x.index].to_numpy(float))

    def compute(t):
        n = t[:, :, :, 0]
        total = n.sum(axis=2)
        denom = np.maximum(total, 1)
        weight = (n[:, :, 0] * n[:, :, 1] / denom).sum(axis=1)
        wins = (t[:, :, :, 1] * n[:, :, ::-1] / denom[:, :, None]).sum(axis=1)
        return wins / weight[:, None]

    t = a.sum(axis=0, keepdims=True)
    low, upper = compute(t)[0]
    usable = t[0, :, :, 0].min(axis=1) > 0
    counts = t[0, usable, :, 0].sum(axis=0)
    rng = np.random.default_rng(1211)
    choices = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=3000)
    draws = compute((choices @ a.reshape(len(a), -1)).reshape(-1, *a.shape[1:]))
    lo, hi = np.quantile(draws[:, 1] - draws[:, 0], [0.025, 0.975])
    return dict(
        n=len(x),
        high_n=int(counts[1]),
        other_n=int(counts[0]),
        high=upper,
        other=low,
        diff=upper - low,
        lo=lo,
        hi=hi,
    )


def list_as_index(x):
    bands = np.searchsorted([0.025, 0.04, 0.06, 0.09, 0.13], x.market, side="right")
    return pd.MultiIndex.from_arrays([x.d_rank, bands])


def main():
    check(OUT / "export.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    x = x[x.target & x.source.eq("JRDB")]
    rows = []
    floor = x.r_adj_floor.le(3)
    for k, flag, y in [
        ("duel_keep", x.pressure, x.duel_keep),
        ("duel_win", x.pressure, x.duel_win),
        ("back_top", x.chase, x.back_top),
        ("back_win", x.chase, x.back_win),
        ("fast", floor, x.win.where(x.tempo.eq(0))),
        ("level", floor, x.win.where(x.tempo.eq(1))),
        ("slow", floor, x.win.where(x.tempo.eq(2))),
        ("floor", floor, x.win),
        ("two", x.two, x.win),
    ]:
        for per, g in periods(x[y.notna()]):
            rows.append(dict(metric=k, period=per, **estimate(g, flag, y)))
    path = OUT / "matched.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    save("match", [Path(__file__), OUT / "export.json", path])


if __name__ == "__main__":
    main()
