"""Settle frozen candidates and verify old tickets at the exact quote."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from one_history import KEY, OLD, OUT, check, s, save
from one_select import grid
from rider_score import summary


def stats(g, interval=False):
    if not len(g):
        return dict(n=0, hits=0, net=0)
    return dict(
        **summary(g, interval),
        zero3=(g.paid.sum() - g.paid.nlargest(3).sum()) / len(g),
        horses=g.horse_id.nunique(),
        quote=g.quote.mean(),
        price=g.consensus_ev.mean(),
        mkt=g.market.mean(),
        prob=g.d_p.mean(),
        base=g.base.mean(),
        full=g.full.mean(),
        top3=g.placed.sum(),
        odds=g.low.mean(),
        final=g.final.mean(),
    )


def main():
    check(OUT / "selection.json")
    check(OLD / "result.json")
    z = pd.read_parquet(OUT / "decision.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert flags.equals(pd.DataFrame(dict(grid(z))))
    fact = pd.read_parquet(OLD / "settled.parquet")
    y = fact[
        KEY
        + "decision low d_p d_rank win placed paid refund fav dtop quote final early final_corner tempo duelled late_start".split()
    ]
    x = z.merge(y, on=KEY + ["decision", "low", "d_p", "d_rank"], validate="1:1")
    assert x[KEY].equals(z[KEY]) and x.groupby("race_id").win.sum().eq(1).all()
    a = pd.read_parquet(OLD / "flags.parquet", columns=["r67.pressure.mid"])
    prev = fact[fact.original | a.iloc[:, 0]]
    for src, name, n, hits, pay in [
        ("JRDB", "1072", 1072, 236, 144340),
        ("JRA", "official", 38, 7, 5480),
    ]:
        g = prev[prev.source.eq(src)].set_index("race_id")
        t = pd.read_csv(OLD / (name + "-ja.csv"), dtype={"レースID": str, "馬ID": str})
        t = t[t.旧案購入馬 | t.先行争い案].set_index("レースID").loc[g.index]

        def secs(v):
            hr, mi, sec = v.split(":")
            return 3600 * int(hr) + 60 * int(mi) + float(sec)

        assert (len(g), g.win.sum(), g.paid.sum()) == (n, hits, pay)
        assert np.allclose(
            g.decision * 60, t.判断時刻JST.map(secs), rtol=0, atol=0.00001
        )
        for l, r in [
            (g.race_date, t.日付),
            (g.low, t.時点単勝),
            (g.horse_id, t.馬ID),
            (g.paid, t.払戻円),
        ]:
            assert np.array_equal(l, r)
    assert x.skip.equals(x.race_id.isin(prev.race_id))
    b = x[x.focus & x.source.eq("JRDB")]
    assert (len(b), b.win.sum(), b.paid.sum()) == (104, 12, 20920)
    selection = s.eh.read(OUT / "selection.json")["choices"]
    chosen = [k for v in selection.values() for k in v]
    rows = []
    for k, m in flags.items():
        for source in ["JRDB", "JRA"]:
            v = x[m & x.source.eq(source)]
            for per, g in periods(v):
                if source == "JRA" and per != "all":
                    continue
                rows.append(
                    dict(
                        rule=k,
                        period=per,
                        source=source,
                        passed=k in chosen,
                        **stats(g, k in chosen),
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "grid.csv", index=False)
    print(
        d[d.passed & d.source.eq("JRDB")]
        .pivot(index="rule", columns="period", values=["n", "hits", "roi"])
        .round(2)
        .to_string()
    )
    x.to_parquet(OUT / "settled.parquet", index=False)
    save(
        "result",
        [
            Path(__file__),
            OUT / "selection.json",
            OLD / "result.json",
            OUT / "settled.parquet",
            OUT / "grid.csv",
        ],
    )


if __name__ == "__main__":
    main()
