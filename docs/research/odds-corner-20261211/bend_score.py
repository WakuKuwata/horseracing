"""After selection: locked settlement and accuracy of each stage."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from bend_raw import KEY, OUT, PREV, check, s, save
from bend_select import exclusions, grid
from one_history import OLD
from rider_score import ci, summary


def load():
    check(OUT / "selection.json")
    check(OLD / "result.json")
    z = pd.read_parquet(OUT / "decision.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert flags.equals(pd.DataFrame(dict(grid(z))))
    x = exclusions()
    y = pd.read_parquet(
        OLD / "settled.parquet",
        columns=KEY
        + "source decision low d_rank d_p win paid placed quote final refund dtop fav".split(),
    )
    orig = x[x.old1465].merge(
        y, on=KEY + "source decision low d_rank d_p".split(), validate="1:1"
    )
    for src, n, hits, pay in [("JRDB", 1465, 292, 195110), ("JRA", 49, 8, 6590)]:
        u = orig[orig.source.eq(src)].set_index("race_id")

        def ledger(folder, k):
            return pd.read_csv(
                folder / (k + "-ja.csv"), dtype={"レースID": str, "馬ID": str}
            )

        if src == "JRDB":
            t = ledger(PREV, "1465")
        else:
            a, b = ledger(OLD, "official"), ledger(PREV, "official")
            t = pd.concat(
                [a[a.旧案購入馬 | a.先行争い案], b[b.拡張併用]], ignore_index=True
            )
        assert (len(u), u.win.sum(), u.paid.sum()) == (n, hits, pay) and len(t) == n
        t = t.set_index("レースID").loc[u.index]
        for col, ja in [
            ("horse_id", "馬ID"),
            ("race_date", "日付"),
            ("low", "時点単勝"),
            ("paid", "払戻円"),
        ]:
            assert np.array_equal(u[col], t[ja])

        def secs(t):
            h, m, v = t.split(":")
            return int(h) * 3600 + int(m) * 60 + float(v)

        assert np.allclose(
            u.decision * 60, t.判断時刻JST.map(secs), rtol=0, atol=0.00001
        )
    fact = pd.read_parquet(
        OUT / "panel.parquet",
        columns=KEY
        + s.eh.read(OUT / "panel.json")["labels"]
        + ["s1", "s2", "s3", "s4", "pattern", "name"],
        filters=[("evaluate", "=", True)],
    )
    v = z.merge(
        y, on=KEY + "source decision low d_rank d_p".split(), validate="1:1"
    ).merge(fact, on=KEY, validate="1:1")
    assert (
        v[KEY].equals(z[KEY])
        and v.skip.equals(v.race_id.isin(orig.race_id))
        and v.groupby("race_id").win.sum().eq(1).all()
    )
    assert v[v.reach.eq(1)].convert.eq(v.loc[v.reach.eq(1), "win"]).all()
    print(
        v[v.target]
        .groupby("source")
        .agg(
            {
                "race_id": "nunique",
                "win": "sum",
                "reach": ["count", "sum"],
                "convert": "sum",
            }
        )
    )
    return v, flags, orig


def rates(v):
    return dict(
        reached=int(v.reach.sum()),
        observed=v.reach.count(),
        converted=int(v.convert.sum()),
        actual_reach=v.reach.mean(),
        actual_convert=v.convert.mean(),
        actual_back=v.behind.mean(),
        forecast_reach=v.p_reach.mean(),
        forecast_convert=v.loc[v.reach.eq(1), "p_convert"].mean(),
        forecast_joint=v.p_joint.mean(),
        d=v.d_p.mean(),
        market=v.market.mean(),
        total=v.p_total.mean(),
        top3=v.placed.sum(),
        quote=v.quote.mean(),
        odds=v.low.mean(),
    )


def stats(v, interval=True):
    if not len(v):
        return dict(n=0, hits=0, net=0)
    assert v.race_id.is_unique
    return dict(
        **summary(v, interval),
        **rates(v),
        zero3=(v.paid.sum() - v.paid.nlargest(3).sum()) / len(v),
    )


def accuracy(x):
    rows = []
    for src in ["JRDB", "JRA"]:
        for scope, flag in dict(
            all=~x.skip,
            target=x.target,
            experienced=x.target & x.reach_n.gt(0),
            four=x.target & x.pattern.eq(1111),
            r45=x.target & x.d_rank.le(5),
            r67=x.target & x.d_rank.ge(6),
        ).items():
            for per, v in periods(x[flag & x.source.eq(src)]):
                if not len(v) or (scope != "target" and per != "all"):
                    continue
                for key in [
                    "fast",
                    "start",
                    "middle",
                    "sweep",
                    "three",
                    "hold",
                    "jump",
                    "reach",
                    "convert",
                    "behind",
                    "joint",
                    "total",
                    "chain",
                    "vsD",
                    "vsMarket",
                ]:
                    y = {
                        "chain": "reach",
                        "total": "win",
                        "vsD": "win",
                        "vsMarket": "win",
                    }.get(key, key)
                    b = v[v[y].notna()]
                    if not len(b):
                        continue
                    p = b[
                        {"vsD": "p_total", "vsMarket": "p_total"}.get(key, "p_" + key)
                    ]
                    base = {"chain": "p_reach", "vsD": "d_p", "vsMarket": "market"}.get(
                        key, "base_" + key
                    )
                    truth = b[y].astype(float)
                    loss = (truth - p) ** 2
                    if base in b:
                        ref = (truth - b[base]) ** 2
                        lo, hi = ci(b, ref - loss)
                        comp = dict(
                            base=ref.mean(), gain=(ref - loss).mean(), lo=lo, hi=hi
                        )
                    else:
                        comp = {}
                    rows.append(
                        dict(
                            source=src,
                            scope=scope,
                            period=per,
                            metric=key,
                            n=len(b),
                            actual=truth.mean(),
                            forecast=p.mean(),
                            brier=loss.mean(),
                            **comp,
                        )
                    )
    return pd.DataFrame(rows)


def main():
    x, r, orig = load()
    d = pd.read_csv(OUT / "development.csv")
    passed = d[d.passed].rule.tolist()
    rows = []
    for k, m in r.items():
        for src in ["JRDB", "JRA"]:
            for per, v in periods(x[m & x.source.eq(src)]):
                if src == "JRA" and per != "all":
                    continue
                rows.append(
                    dict(
                        source=src,
                        period=per,
                        rule=k,
                        passed=k in passed,
                        **stats(v, k in passed),
                    )
                )
    g = pd.DataFrame(rows)
    print(
        g[g.passed][["rule", "source", "period", "n", "hits", "roi", "net", "zero"]]
        .round(2)
        .to_string(index=False)
    )
    g.to_csv(OUT / "grid.csv", index=False)
    accuracy(x).to_csv(OUT / "accuracy.csv", index=False)
    x.to_parquet(OUT / "settled.parquet", index=False)
    orig.to_parquet(OUT / "old.parquet", index=False)
    save(
        "result",
        [
            Path(__file__),
            OUT / "selection.json",
            OLD / "result.json",
            OUT / "grid.csv",
            OUT / "settled.parquet",
            OUT / "old.parquet",
            OUT / "accuracy.csv",
        ],
    )


if __name__ == "__main__":
    main()
