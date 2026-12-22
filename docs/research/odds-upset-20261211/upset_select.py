"""Define the hypothesis family before reading returns for 2024 onward."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_raw import KEY, check
from upset_fit import OUT, SW, save


def decision():
    check(OUT / "fit.json")
    x = pd.read_parquet(SW / "decision.parquet")
    f = pd.read_parquet(SW / "flags.parquet")

    def race(mask):
        return x.race_id.isin(x.loc[mask, "race_id"])

    x["listed"] = ~(
        x.excluded | race(f[["anypace.low", "anypace.market", "exact.D"]].any(axis=1))
    )
    x["fresh"] = ~(x.excluded | race(f.any(axis=1)))
    assert x[x.fresh].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 1158,
        "JRA": 36,
    }
    assert x[x.listed].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 1239,
        "JRA": 38,
    }
    x["market_rest"] = (
        x.market.where(x.d_rank.gt(3), 0).groupby(x.race_id).transform("sum")
    )
    x["agree3"] = (
        (x.d_rank.le(3) & x.market_rank.le(3)).groupby(x.race_id).transform("sum")
    )
    x["first_same"] = (
        (x.d_rank.eq(1) & x.market_rank.eq(1)).groupby(x.race_id).transform("max")
    )
    x["market_share"] = x.market / x.market_rest
    z = x.merge(
        pd.read_parquet(OUT / "pred.parquet"),
        on=KEY + ["d_rank", "d_p"],
        validate="1:1",
    )
    assert (
        len(z) == len(x) - 4030 * 3
        and z.groupby("race_id").decision.nunique().eq(1).all()
    )
    z["combo"] = np.sqrt(z.joint * z.market)
    z["ev"] = z.joint * z.low
    z["gain"] = z.share - z.rest
    z["change"] = z.upset - z.base
    z["fav5"] = z.market_rank.le(5)
    z["mid"] = z.d_rank.between(4, 7)
    z["top_cond"] = (
        z.groupby("race_id").share.rank(method="first", ascending=False).eq(1)
    )
    z["best_market"] = (
        z.groupby("race_id").market.rank(method="first", ascending=False).eq(1)
    )
    return z


def grid(z):
    band = z.mid & z.fresh
    common = z.fav5
    gates = dict(
        all=band,
        miss35=z.upset.ge(0.35),
        miss40=z.upset.ge(0.4),
        boost=z.change.gt(0),
        surprise=z.change.ge(0.015),
        both=z.upset.ge(0.35) & z.change.gt(0),
        disagree=z.upset.ge(0.30) & z.agree3.lt(3),
        debut=z.class_name.eq("新馬"),
        maiden=z.class_name.eq("未勝利"),
        upper=z.class_name.isin(["1勝", "2勝", "3勝", "オープン"]),
    )
    types = dict(
        cond=(band, "share"),
        popular=(common, "combo"),
        agree=(common & z.top_cond & z.best_market, "share"),
        stable=(common & z.rank_max.le(5), "combo"),
        gain=(common & z.gain.gt(0), "share"),
        strong=(common & z.share.ge(0.25), "combo"),
        price=(common & z.ev.ge(0.8), "share"),
        value=(z.ev.ge(1) & z.market_rank.le(7), "share"),
        rise=(z.gain.ge(0.01) & z.market_rank.le(7), "gain"),
        secondary=(z.d_rank.ge(5) & z.market_rank.le(5), "combo"),
    )
    for name, (valid, col) in types.items():
        choice = pick(z, band & valid, col)
        for key, on in gates.items():
            yield key + "." + name, choice & on


def main():
    z = decision()
    flags = pd.DataFrame(dict(grid(z)))
    assert (
        flags.shape == (47510, 100) and flags.groupby(z.race_id).sum().max().max() <= 1
    )
    assert not flags.loc[~z.fresh | ~z.mid].any().any()
    z.to_parquet(OUT / "decision.parquet", index=False)
    flags.to_parquet(OUT / "flags.parquet", index=False)
    early = z[z.source.eq("JRDB") & z.year.lt(2024)]
    labels = pd.read_parquet(
        SW / "settled.parquet",
        columns=KEY + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    a = (
        early.assign(ix=early.index)
        .merge(labels, on=KEY, validate="1:1")
        .set_index("ix")
    )
    assert len(a) == len(early)
    records = []
    seen = set()
    for k, f in flags.items():
        t = a[f.loc[a.index]]
        net = t.paid - 100
        ids = tuple(t.index)
        records.append(
            dict(
                rule=k,
                duplicate=ids in seen,
                n=len(t),
                hits=t.win.sum(),
                roi=t.paid.mean(),
                net=net.sum(),
                stress=net.sum() - t.paid.max(),
                first=net[t.year.lt(2023)].sum(),
                second=net[t.year.eq(2023)].sum(),
            )
        )
        seen.add(ids)
    d = pd.DataFrame(records)
    d["pass_early"] = (
        ~d.duplicate
        & d.n.ge(40)
        & d.hits.ge(5)
        & d.stress.gt(0)
        & d["first"].gt(0)
        & d.second.gt(0)
    )
    d.to_csv(OUT / "development.csv", index=False)
    picks = (
        d[d.pass_early]
        .sort_values(["stress", "n", "rule"], ascending=[False, False, True])
        .rule.tolist()
    )
    print(
        "selected",
        picks,
        "primary miss35.popular",
        d[d.rule.eq("miss35.popular")].to_string(index=False),
    )
    save(
        "selection",
        [
            Path(__file__),
            OUT / "fit.json",
            OUT / "decision.parquet",
            OUT / "flags.parquet",
            OUT / "development.csv",
        ],
        primary="miss35.popular",
        picks=picks,
    )


if __name__ == "__main__":
    main()
