"""Measure joint feasibility, plus exploratory checks for non-displaced favorites."""

from pathlib import Path

import numpy as np
import pandas as pd
from racesim_fit import OUT, SEED, check, store
from racesim_run import N, slots
from racesim_score import load, periods, stats


def main():
    check(OUT / "review.json")
    z, m = load()
    rows = []
    for rid, b in z[z.strict].groupby("race_id"):
        n = len(b)
        start, width, bins, _ = slots(n)
        rng = np.random.default_rng(SEED + int(rid))
        p = b[["want" + str(i) for i in range(5)]].to_numpy()
        u = rng.random((N, n))
        bids = np.zeros((N, n), np.int8)
        for c in p.cumsum(1).T[:-1]:
            bids += u >= c
        score = start[bids] + width[bids] * rng.random((N, n))
        rank = score.argsort(1).argsort(1)
        role = bins[rank]
        same = role == bids
        assert np.allclose((rank < 3).mean(0), b.front)
        excess = np.maximum((bids <= 1).sum(1) - 3, 0)
        f = b.fav.to_numpy().argmax()
        d = b.dtop.to_numpy().argmax()
        duo = (bids[:, f] <= 1) & (bids[:, d] <= 1)
        take = rank < 3
        out = dict(
            race_id=rid,
            source=b.source.iloc[0],
            year=b.year.iloc[0],
            n=n,
            all_same=same.all(1).mean(),
            same=same.mean(),
            front_feasible=(excess == 0).mean(),
            excess=excess.mean(),
            want=(bids <= 1).sum(1).mean(),
            both_want=duo.sum(),
            both_in=(duo & take[:, f] & take[:, d]).sum(),
            fav_only=(duo & take[:, f] & ~take[:, d]).sum(),
            d_only=(duo & take[:, d] & ~take[:, f]).sum(),
            neither=(duo & ~take[:, f] & ~take[:, d]).sum(),
        )
        for i in range(5):
            out["bids" + str(i)] = (bids == i).sum()
            out["kept" + str(i)] = ((bids == i) & same).sum()
        rows.append(out)
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "capacity.csv", index=False)
    print(
        a.groupby("source")[
            ["all_same", "same", "front_feasible", "excess", "want"]
        ].mean()
    )
    checks = []
    for src, g in z[z.strict].groupby("source"):
        r = g[g.fav & g.recent_pos.le(0.4)]
        for per, v in periods(r):
            for k, b in dict(
                safe=v[v.loss.lt(0.30)],
                risk=v[v.loss.ge(0.30)],
                quiet=v[v.crowded.lt(0.4)],
                crowd=v[v.crowded.ge(0.4)],
            ).items():
                if len(b):
                    checks.append(
                        dict(
                            source=src,
                            period=per,
                            rule=k,
                            **stats(b, per in ["all", "early", "later"]),
                        )
                    )
    pd.DataFrame(checks).to_csv(OUT / "favorite_extra.csv", index=False)
    store(
        "capacity",
        [
            Path(__file__),
            OUT / "capacity.csv",
            OUT / "favorite_extra.csv",
            OUT / "review.json",
        ],
    )


if __name__ == "__main__":
    main()
