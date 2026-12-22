"""Post-screen sensitivity, overlap, implementation counterfactuals and inference."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from adapt_select import pick
from one_analysis import masks
from one_history import OLD, OUT, check, save
from one_score import stats
from rider_score import ci


def combine(x, m, first):
    ab = first | m["B"]
    return ab | (m["C"] & ~x.race_id.isin(x.loc[ab, "race_id"]))


def selections(x):
    m, h = masks(x, pd.read_parquet(OUT / "flags.parquet"))
    m["wide"] = m["price0.7_1"]
    m["new70"] = m["wide"] & ~m["A"]
    m["union"] = combine(x, m, m["wide"])
    m["ABCplus"] = m["union"] & ~x.race_id.isin(x.loc[m["ABC"], "race_id"])
    m["diff70"] = m["ABC"] & ~m["union"]
    m["remaining"] = m["union"] & ~m["wide"]
    valid = ~x.skip & x.history_ok & x.d_rank.between(4, 5)
    price = x.consensus_ev.between(0.7, 1, inclusive="left")
    m["wide_omit"] = pick(x, valid, "mix") & price
    for tag, score in [
        ("basic_mix", "basic_mix"),
        ("stress", "stress"),
        ("d_p", "d_p"),
        ("market", "market"),
        ("full", "full"),
    ]:
        t = {k: m[k + "_" + tag] for k in ["A", "B", "C"]}
        t["wide"] = (
            pick(
                x.assign(basic_mix=np.cbrt(x.base * x.stress * x.d_p)),
                valid & x.pressure,
                score,
            )
            & price
        )
        m["wide_" + tag] = t["wide"]
        for key, k in [("ABC", "A"), ("union", "wide")]:
            m[key + "_" + tag] = combine(x, t, t[k])
    return m, h


def adjusted(x, flags):
    # Multiplier bootstrap of the largest centered one-sided studentized gain across 25 tests.
    d = pd.read_csv(OUT / "development.csv")
    tests = d.loc[d.passed, "rule"].tolist()
    g = x[x.source.eq("JRDB") & ~x.skip & x.year.ge(2024)]
    b = flags.loc[g.index, tests].astype(float)
    net = b.mul(g.paid - 100, axis=0).groupby(g.race_date).sum()
    points = b.groupby(g.race_date).sum()
    rate = net.sum() / points.sum()
    diff = net - points * rate
    denom = (diff**2).sum() ** 0.5
    obs = net.sum() / denom
    rng = np.random.default_rng(1405)
    reps = rng.standard_normal((10000, len(net))) @ (diff / denom).to_numpy()
    return pd.DataFrame(
        dict(
            rule=tests,
            net=net.sum().values,
            z=obs.values,
            p=(reps >= obs.to_numpy()).mean(axis=0),
            p_max=(reps.max(axis=1)[:, None] >= obs.to_numpy()).mean(axis=0),
        )
    )


def main():
    check(OUT / "analysis.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    m, _ = selections(x)
    prev = pd.read_parquet(OLD / "settled.parquet")
    prev = prev[
        prev.original
        | pd.read_parquet(OLD / "flags.parquet", columns=["r67.pressure.mid"]).iloc[
            :, 0
        ]
    ]
    rows = []
    comparison = []
    controls = []
    history = []
    dates = []
    for src in ["JRDB", "JRA"]:
        orig = prev[prev.source.eq(src)]
        sub = x.source.eq(src)
        for k in [
            "wide",
            "union",
            "new70",
            "ABCplus",
            "remaining",
            "wide_omit",
            "ABC",
            "A",
            "B",
            "C",
            "diff70",
        ]:
            v = x[m[k] & sub]
            if not len(v):
                continue
            assert v.race_id.is_unique and not v.race_id.isin(orig.race_id).any()
            for day, g in v.groupby("race_date"):
                dates.append(
                    dict(
                        rule=k,
                        source=src,
                        day=day,
                        n=len(g),
                        hits=g.win.sum(),
                        net=g.paid.sum() - 100 * len(g),
                    )
                )
            for per, g in periods(v, True):
                if len(g):
                    rows.append(dict(rule=k, source=src, period=per, **stats(g, True)))
            if k not in ["wide", "union", "ABC"]:
                continue
            for per, g in periods(pd.concat([orig, v])):
                if len(g):
                    rows.append(
                        dict(
                            rule=k + "Old",
                            source=src,
                            period=per,
                            **(stats(g, True) | dict(base=np.nan, full=np.nan)),
                        )
                    )
            for per, g in periods(x[sub & ~x.skip]):
                if not len(g):
                    continue
                race = g.drop_duplicates("race_id")

                def money(mark):
                    gt = g[mark.loc[g.index]]
                    return race.race_id.map(gt.set_index("race_id").paid - 100).fillna(
                        0
                    )

                z = g[m[k].loc[g.index]]
                if not len(z):
                    continue
                for ref in ["basic_mix", "stress", "d_p", "market", "full"]:
                    t = m[k + "_" + ref]
                    a = g[t.loc[g.index]]
                    delta = money(m[k]) - money(t)
                    lo, hi = ci(race, delta)
                    comparison.append(
                        dict(
                            rule=k,
                            source=src,
                            period=per,
                            alternative=ref,
                            n=len(a),
                            hits=a.win.sum(),
                            roi=a.paid.mean(),
                            net=(a.paid - 100).sum(),
                            same=(m[k] & t).loc[g.index].sum(),
                            gain=delta.sum(),
                            per_race=delta.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
                field = g[g.race_id.isin(z.race_id)]
                for ref in ["d_p", "market", "stress", "sim", "full", "base", "mix"]:
                    a = (
                        field[pick(field, field.d_rank.between(4, 5), ref)]
                        .set_index("race_id")
                        .loc[z.race_id]
                    )
                    assert np.array_equal(a.decision, z.decision)
                    diff = z.paid - a.paid.to_numpy()
                    lo, hi = ci(z, diff)
                    controls.append(
                        dict(
                            rule=k,
                            source=src,
                            period=per,
                            ref=ref,
                            n=len(z),
                            same=(a.horse_id.to_numpy() == z.horse_id).sum(),
                            roi=a.paid.mean(),
                            gain=diff.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
        for k, b in dict(
            old104=x.focus,
            other67=~x.skip & x.d_rank.between(6, 7),
            other45=~x.skip & x.d_rank.between(4, 5),
            ABC=m["ABC"],
            wide=m["wide"],
            union=m["union"],
        ).items():
            for per, g in periods(x[b & sub]):
                for name, flag in dict(
                    all=g.d_rank.gt(0),
                    confirmed=g.verified,
                    other=~g.verified,
                    lift=g.delta.gt(0),
                    down=g.delta.le(0),
                    both=g.verified & g.delta.gt(0),
                    late=g.attempt.gt(3) & g.broke,
                    wide_win=g.win_margin.ge(0.3) & g.broke,
                    solid=g.solid,
                    weak=g.relief,
                    bad=g.l_hard.eq(1),
                    credit=g.l_credit.eq(1),
                    turf=g.track_code.eq(1),
                    dirt=g.track_code.eq(2),
                    short=g.distance.le(1400),
                    long=g.distance.gt(1400),
                    behind=g.late_start.eq(1),
                    actualfront=g.early.le(3),
                    top4=g.d_rank.eq(4),
                    top5=g.d_rank.eq(5),
                    first=g.index.isin(
                        g.sort_values(["race_date", "race_id"])
                        .drop_duplicates("horse_id")
                        .index
                    ),
                ).items():
                    v = g[flag]
                    if len(v):
                        history.append(
                            dict(
                                rule=k,
                                source=src,
                                period=per,
                                segment=name,
                                n=len(v),
                                hits=v.win.sum(),
                                top3=v.placed.sum(),
                                net=(v.paid - 100).sum(),
                                rate=v.win.mean(),
                                roi=v.paid.mean(),
                                quote=v.quote.mean(),
                                d=v.d_p.mean(),
                                market=v.market.mean(),
                                full=v.full.mean(),
                                odds=v.low.mean(),
                                price=v.consensus_ev.mean(),
                            )
                        )
    files = []
    for k, rows in dict(
        sensitivity=rows,
        alternatives=comparison,
        reference=controls,
        transfer=history,
        days=dates,
        multiple=adjusted(x, flags),
    ).items():
        dest = OUT / (k + ".csv")
        pd.DataFrame(rows).to_csv(dest, index=False)
        files.append(dest)
    save("audit", [Path(__file__), OUT / "analysis.json", *files])


if __name__ == "__main__":
    main()
