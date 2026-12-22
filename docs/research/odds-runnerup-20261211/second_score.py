"""Settle after freezing the new flags and verify the original tickets."""

from pathlib import Path

import numpy as np
import pandas as pd
from crowd_results import closing, periods
from rider_score import ci, summary
from second_select import KEY, OLD, OUT, PREV, check, library, s, save


def settle():
    check(OUT / "selection.json")
    z = pd.read_parquet(OUT / "features.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert flags.equals(pd.DataFrame(dict(library(z[z.d2].reset_index(drop=True)))))
    y = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY
        + [
            "paid",
            "win",
            "refund",
            "early",
            "final_corner",
            "placed",
            "fade",
            "fight",
            "gap",
        ],
    )
    x = z.merge(y, on=KEY, validate="1:1")
    assert x[KEY].equals(z[KEY]) and x.groupby("race_id").win.sum().eq(1).all()
    p = closing(set(x.race_date))
    x = x.merge(p, on=KEY, how="left", validate="1:1")
    assert x[KEY].equals(z[KEY]) and np.allclose(
        x.loc[x.win, "final"] * 100, x.loc[x.win, "paid"]
    )
    x["qfinal"] = (1 / x.final) / (1 / x.final).groupby(x.race_id).transform("sum")
    x.loc[x.final.isna().groupby(x.race_id).transform("any"), "qfinal"] = np.nan
    x["quote"] = 100 * (x.win * x.low + x.refund)
    x["front_real"] = x.early.le(3).astype(float).where(x.early.notna())
    x["held_real"] = x.early.gt(3).astype(float).where(x.early.notna())
    x["finish_front"] = x.final_corner.le(3).astype(float).where(x.final_corner.notna())
    for tag, mask in dict(one=x.dtop, market1=x.fav).items():
        a = x[mask].set_index("race_id")
        for k in "win paid early final_corner fade placed final qfinal".split():
            x[tag + "_" + k] = x.race_id.map(a[k])
    for k, mask in [
        ("121", x.focus),
        ("174", x.group174),
        ("653", x.old & ~x.group174),
    ]:
        a = pd.read_csv(OLD / (k + "-ja.csv"), dtype={"レースID": str, "馬ID": str})
        if k == "121":
            a = a[a.D順位.eq(2)]
        if k == "653":
            a = a[a.旧案購入済]
        v = x[mask & x.source.eq("JRDB")]
        u = a.set_index("レースID").loc[v.race_id]
        assert len(a) == len(v) and (u.馬ID.to_numpy() == v.horse_id).all()
        assert np.allclose(u.判断単勝, v.low) and np.array_equal(u.払戻円, v.paid)
        assert np.allclose(
            pd.to_timedelta(u.判断時刻JST).dt.total_seconds(),
            v.decision * 60,
            rtol=0,
            atol=0.00001,
        )
    for src, n, w, pay in [("JRDB", 706, 184, 96710), ("JRA", 20, 4, 1820)]:
        b = x[x.old & x.source.eq(src)]
        assert b.race_id.is_unique and (len(b), b.win.sum(), b.paid.sum()) == (
            n,
            w,
            pay,
        )
    a = x[x.d2].reset_index(drop=True)
    assert not flags[a.excluded].any().any()
    return x, a, flags


def stats(v, interval=False):
    a = summary(v, interval)
    if not len(v):
        return a
    assert v.race_id.is_unique
    a.update(
        quote=v.quote.mean(),
        price=v.low.mean(),
        close=v.final.mean(),
        down=v.final.lt(v.low).sum(),
        mkt=v.market.mean(),
        finalShare=v.qfinal.mean(),
        forecast=v.d_p.mean(),
        avg8=v["mean"].mean(),
        top3=v.placed.sum(),
        conversion=v.win.sum() / max(1, v.placed.sum()),
        ev8=v.value8.mean(),
        new=v.deb.sum(),
        worst=(v.paid - 100).groupby(v.race_date).sum().min(),
    )
    for k in ["one", "market1"]:
        delta = v.paid - v[k + "_paid"]
        lo, hi = ci(v, delta) if interval else (None, None)
        a.update(
            {
                k + "_hits": v[k + "_win"].sum(),
                k + "_roi": v[k + "_paid"].mean(),
                k + "_delta": delta.mean(),
                k + "_lo": lo,
                k + "_hi": hi,
            }
        )
    return a


def main():
    x, a, r = settle()
    x.to_parquet(OUT / "settled.parquet", index=False)
    t = s.eh.read(OUT / "selection.json")
    keys = [t["primary"]] + sum(t["choices"].values(), [])
    rows = []
    for name, m in r.items():
        for src in ["JRDB", "JRA"]:
            for per, g in periods(a[m & a.source.eq(src)]):
                if src == "JRA" and per != "all":
                    continue
                rows.append(
                    dict(source=src, period=per, rule=name, **stats(g, name in keys))
                )
    grid = pd.DataFrame(rows)
    dev = pd.read_csv(OUT / "development.csv")
    checkcols = ["n", "hits", "net"]
    assert (
        grid.query("source=='JRDB' and period=='early'")
        .set_index("rule")[checkcols]
        .eq(dev.set_index("rule")[checkcols])
        .all()
        .all()
    )
    print(
        grid[
            grid.rule.isin(
                keys + ["different.any.all", "agree.any.all", "favorite.any.all"]
            )
        ][["rule", "source", "period", "n", "hits", "roi", "net", "zero", "lo", "hi"]]
        .round(2)
        .to_string(index=False)
    )
    grid.to_csv(OUT / "grid.csv", index=False)
    save(
        "settlement",
        [
            Path(__file__),
            OUT / "selection.json",
            PREV / "replay.parquet",
            OUT / "grid.csv",
            OUT / "settled.parquet",
        ],
    )


if __name__ == "__main__":
    main()
