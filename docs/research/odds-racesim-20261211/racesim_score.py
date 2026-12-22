"""Settlement after freezing. Outcomes for role diagnostics alone use tied rank credits."""

from pathlib import Path

import numpy as np
import pandas as pd
import racesim_fit as fit
from racesim_fit import KEY, OUT, PREV, check, store
from racesim_rules import fixed, grid, panel


def load():
    check(OUT / "selection.json")
    z = panel()
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert flags[KEY].equals(z[KEY])
    labels = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY
        + ["paid", "win", "refund", "role", "early", "gap", "fight", "fade"],
    )
    r = fit.panel()
    actual = ["actual" + str(k) for k in range(5)]
    labels = labels.merge(
        r.loc[r.evaluate, KEY + ["complete", "midrank", "early_known"] + actual],
        on=KEY,
        validate="1:1",
    )
    z = z.merge(labels, on=KEY, validate="1:1")
    assert z[KEY].equals(flags[KEY]) and z.groupby("race_id").win.sum().eq(1).all()
    z["actualfront"] = z.actual0 + z.actual1
    z["actualduel"] = (z.gap.le(0.2) & z.fight.eq(1)).astype(float).where(z.gap.notna())
    z["actualburn"] = z.actualduel * z.fade
    z["actualdrop"] = (
        (
            z.recent_pos.le(0.4)
            & z.early.gt(3)
            & ((z.early - 1) / (z.field_size - 1) - z.recent_pos >= 0.18)
        )
        .astype(float)
        .where(z.early.notna() & z.recent_pos.notna())
    )
    z["event"] = np.maximum(z.actualdrop, z.actualburn) * (1 - z.win.astype(int))
    for k in ["fav", "dtop"]:
        g = z[z[k]].set_index("race_id")
        for name in [
            "actualdrop",
            "actualburn",
            "event",
            "actualfront",
            "actualduel",
            "win",
            "fade",
            "paid",
        ]:
            z[k + "_" + name] = z.race_id.map(g[name])
    return z, flags.drop(columns=KEY)


def periods(x):
    yield "all", x
    yield "early", x[x.year.le(2023)]
    yield "later", x[x.year.ge(2024)]
    for k, u in x.groupby("year"):
        yield str(k), u


def ci(g, v):
    d = v.groupby(g.race_date).agg(["size", "sum"])
    n = len(d)
    if n < 6:
        return None, None
    rng = np.random.default_rng(1211)
    res = []
    for _ in range(10):
        i = rng.integers(0, n, size=(1000, n))
        res.append(d["sum"].to_numpy()[i].sum(1) / d["size"].to_numpy()[i].sum(1))
    return np.quantile(np.concatenate(res), [0.025, 0.975])


def stats(g, interval=False):
    if not len(g):
        return dict(n=0, hits=0, net=0)
    d = (g.paid - 100).groupby(g.race_date).sum()
    lo, hi = ci(g, g.paid) if interval else (None, None)
    n = len(g)
    ev = g.fav_event.eq(1)
    return dict(
        n=n,
        hits=int(g.win.sum()),
        roi=g.paid.mean(),
        hit=g.win.mean(),
        net=int(d.sum()),
        zero=(g.paid.sum() - g.paid.max()) / n,
        zero2=(g.paid.sum() - g.paid.nlargest(2).sum()) / n,
        days=len(d),
        red=int((d < 0).sum()),
        without_best=int(d.sum() - d.max()),
        lo=lo,
        hi=hi,
        events=int(ev.sum()),
        event_hits=int((ev & g.win).sum()),
        unknown=int(g.fav_event.isna().sum()),
        d_top=int(g.dtop.sum()),
        d_mid=int(g.d_rank.between(4, 7).sum()),
        refunds=int(g.refund.sum()),
        quote=(g.low * g.win * 100 + 100 * g.refund).mean(),
    )


def main():
    z, flags = load()
    files = []

    def write(k, rows):
        p = OUT / (k + ".csv")
        pd.DataFrame(rows).to_csv(p, index=False)
        files.append(p)

    ledgers = {}
    pairs = []
    scores = []
    daily = []
    for k, m in flags.items():
        if "_ref_" in k:
            continue
        a = z[m]
        ledgers[k] = a
        for src in ["JRDB", "JRA"]:
            b = a[a.source.eq(src)]
            for per, y in periods(b):
                if not len(y) and per != "all":
                    continue
                scores.append(
                    dict(
                        source=src,
                        period=per,
                        rule=k,
                        **stats(y, per in ["all", "later", "early"]),
                    )
                )
            for day, g in b.groupby("race_date"):
                daily.append(
                    dict(
                        source=src,
                        rule=k,
                        day=day,
                        n=len(g),
                        hits=int(g.win.sum()),
                        net=int(g.paid.sum() - 100 * len(g)),
                    )
                )
            if not len(b):
                continue
            for tag in ["market", "D", "sim", "free", "mix", "second", "peer", "gate"]:
                ref = k + "_ref_" + tag
                if ref not in flags:
                    continue
                c = z[flags[ref] & z.source.eq(src)].set_index("race_id")
                for per, u in periods(b):
                    if per not in ["all", "early", "later"] or not len(u):
                        continue
                    if not u.race_id.isin(c.index).all():
                        continue
                    v = c.loc[u.race_id]
                    assert np.array_equal(v.decision, u.decision)
                    diff = u.paid - v.paid.to_numpy()
                    lo, hi = (
                        ci(u, diff)
                        if k in ["primary", "selected", "original", "confirm"]
                        else (None, None)
                    )
                    pairs.append(
                        dict(
                            source=src,
                            period=per,
                            rule=k,
                            alt=tag,
                            n=len(u),
                            same=int((u.horse_id == v.horse_id.to_numpy()).sum()),
                            roi=u.paid.mean(),
                            ref=v.paid.mean(),
                            delta=diff.mean(),
                            hits=int(v.win.sum()),
                            lo=lo,
                            hi=hi,
                        )
                    )
    write("scores", scores)
    write("matched", pairs)
    write("days", daily)
    write(
        "picks",
        pd.concat(
            [
                a.assign(rule=k)
                for k, a in ledgers.items()
                if "_ref_" not in k
                and k not in ["all_sim", "all_D", "all_market", "all_free", "all_mix"]
            ]
        )[
            KEY
            + "rule source low decision d_p d_ev d_rank market_rank sim change transfer fav_loss win paid".split()
        ],
    )
    trials = []
    for k, ix in grid(z):
        a = z.loc[ix]
        for src, g in a.groupby("source"):
            for per, b in periods(g):
                if per not in ["all", "early", "later"] or not len(b):
                    continue
                trials.append(dict(source=src, period=per, rule=k, **stats(b)))
    write("grid", trials)
    for k, i in fixed(z).items():
        assert set(i) == set(z.index[flags[k]])
    df = pd.DataFrame(scores)
    print(
        df.query("source=='JRDB' and period=='all'")[
            ["rule", "n", "hits", "roi", "net", "zero", "events", "event_hits"]
        ]
        .round(2)
        .to_string(index=False)
    )
    store("score", [Path(__file__), OUT / "selection.json", *files])


if __name__ == "__main__":
    main()
