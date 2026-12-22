"""Stage diagnostics, conditional calibration, matched reference decisions."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from adapt_select import pick
from bend_raw import OUT, check, save
from bend_score import stats
from rider_score import ci, summary

rules = dict(
    A="r67.reach.higher",
    B="r67.move.dirt",
    C="r67.sprint.higher",
    D="r67.proven.long",
    E="r45.closing.value",
    F="r67.proven.moderate",
)


def masks(x):
    r = pd.read_parquet(OUT / "flags.parquet")
    m = {k: r[name] for k, name in rules.items()}
    valid = x.target & x.reach_n.gt(0) & x.d_rank.ge(6)
    high = x.class_name.isin(["2勝", "3勝", "オープン"])
    dirt = x.track_code.eq(2)
    a = valid & x.r_reach.le(3)
    b = valid & x.r_joint.le(5) & x.promo
    c = valid & x.r_joint.le(5) & x.r_fast.le(5)
    assert (pick(x, a, "p_joint") & high).equals(m["A"])
    assert (pick(x, b, "p_joint") & dirt).equals(m["B"])
    assert (pick(x, c, "p_joint") & high).equals(m["C"])
    ids = lambda v: x.race_id.isin(x.loc[v, "race_id"])
    m["AB"] = m["A"] | (m["B"] & ~ids(m["A"]))
    m["ABC"] = m["AB"] | (m["C"] & ~ids(m["AB"]))
    m["ABCD"] = m["ABC"] | (m["D"] & ~ids(m["ABC"]))
    m["B_only"] = m["B"] & ~ids(m["A"])
    m["C_only"] = m["C"] & ~ids(m["AB"])
    m["D_only"] = m["D"] & ~ids(m["ABC"])
    m["overlap"] = m["A"] & ids(m["B"])
    m["overlap_same"] = m["A"] & m["B"]
    m["all67"] = pick(x, valid, "p_joint")
    m["all47"] = pick(x, x.target & x.reach_n.gt(0), "p_joint")
    m["all45"] = pick(x, x.target & x.reach_n.gt(0) & x.d_rank.le(5), "p_joint")
    m["A_no_rank"] = m["all67"] & high
    m["B_no_move"] = pick(x, valid & x.r_joint.le(5), "p_joint") & dirt
    m["B_no_rank"] = pick(x, valid & x.promo, "p_joint") & dirt
    m["B_middle"] = (
        pick(x, valid & x.r_joint.le(5) & x.r_middle.le(5), "p_joint") & dirt
    )
    m["B_bend"] = pick(x, valid & x.r_joint.le(5) & x.r_sweep.le(5), "p_joint") & dirt
    for j in [2, 4, 5]:
        m["A" + str(j)] = pick(x, valid & x.r_reach.le(j), "p_joint") & high
    for j in [4, 6]:
        m["B" + str(j)] = (
            pick(
                x,
                valid & x.r_joint.le(j) & (x.r_middle.le(j) | x.r_sweep.le(j)),
                "p_joint",
            )
            & dirt
        )

    def rank(k):
        return x[k].groupby(x.race_id).rank(ascending=False, method="min")

    m["A_base"] = pick(x, valid & rank("base_reach").le(3), "base_joint") & high
    m["B_base"] = (
        pick(
            x,
            valid
            & rank("base_joint").le(5)
            & (rank("base_middle").le(5) | rank("base_sweep").le(5)),
            "base_joint",
        )
        & dirt
    )
    m["A_reach"] = pick(x, a, "p_reach") & high
    m["A_win"] = pick(x, a, "p_convert") & high
    m["A_total"] = pick(x, a, "p_total") & high
    for key in ["A", "B", "C", "AB", "ABC"]:
        m[key + "_first"] = pd.Series(
            x.index.isin(
                x[m[key]]
                .sort_values(["race_date", "race_id"])
                .drop_duplicates(["source", "horse_id"])
                .index
            ),
            index=x.index,
        )
    return m


def features(v):
    a = v.s3.le(3)
    b = v.s4.le(3)
    return dict(
        all=v.win.notna(),
        known=v.reach_n.gt(0),
        none=v.reach_n.eq(0),
        speed=v.fast.eq(1),
        slow=v.fast.eq(0),
        early=v.start.eq(1),
        late=v.start.eq(0),
        advanced=v.middle.eq(1),
        no_mid=v.middle.eq(0),
        swept=v.sweep.eq(1),
        no_sweep=v.sweep.eq(0),
        at3=a,
        at4=b,
        back=v.s4.gt(3),
        retained=a & b,
        lost=a & v.s4.gt(3),
        joined=v.s3.gt(3) & b,
        missed=v.s3.gt(3) & v.s4.gt(3),
        full=v.pattern.eq(1111),
        few=v.pattern.eq(111),
        two=v.pattern.eq(11),
        maiden=v.class_name.eq("未勝利"),
        one=v.class_name.eq("1勝"),
        class2=v.class_name.eq("2勝"),
        class3=v.class_name.eq("3勝"),
        open=v.class_name.eq("オープン"),
        turf=v.track_code.eq(1),
        dirt=v.track_code.eq(2),
        long=v.distance.gt(1400),
        short=v.distance.le(1400),
        r4=v.d_rank.eq(4),
        r5=v.d_rank.eq(5),
        r6=v.d_rank.eq(6),
        r7=v.d_rank.eq(7),
        hi_reach=v.r_reach.le(3),
        low_reach=v.r_reach.gt(3),
        hi_conv=v.r_convert.le(3),
        low_conv=v.r_convert.gt(3),
        hi_mid=v.r_middle.le(5),
        hi_bend=v.r_sweep.le(5),
        hist_win=v.convert_hits.gt(0),
        hist_reach=v.reach_hits.gt(0),
        never=v.reach_hits.eq(0),
        good=v.r_joint.le(5),
        bad=v.r_joint.gt(5),
        dual=v.balanced,
        above=v.consensus_ev.ge(1),
        below=v.consensus_ev.lt(1),
        both=v.p_reach.ge(0.3) & v.p_convert.ge(0.15),
        position=v.p_reach.ge(0.3) & v.p_convert.lt(0.15),
        finish=v.p_reach.lt(0.3) & v.p_convert.ge(0.15),
        neither=v.p_reach.lt(0.3) & v.p_convert.lt(0.15),
    )


def diag(v):
    return dict(
        n=len(v),
        hits=int(v.win.sum()),
        roi=v.paid.mean(),
        net=(v.paid - 100).sum(),
        rate=v.win.mean(),
        obs=v.reach.count(),
        reached=v.reach.sum(),
        converted=v.convert.sum(),
        p=v.p_reach.mean(),
        actual=v.reach.mean(),
        estimated_win=v.loc[v.reach.eq(1), "p_convert"].mean(),
        won=v.convert.mean(),
        joint=v.p_joint.mean(),
        actual_joint=v.joint.mean(),
        d=v.d_p.mean(),
        market=v.market.mean(),
        total=v.p_total.mean(),
        price=v.consensus_ev.mean(),
        swept=v.sweep.sum(),
        advanced=v.middle.sum(),
        quote=v.quote.mean(),
        avg_odds=v.low.mean(),
    )


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    old = pd.read_parquet(OUT / "old.parquet")
    m = masks(x)
    scores = []
    controls = []
    daily = []
    profile = []
    bins = []
    pairs = []
    for src in ["JRDB", "JRA"]:
        ok = x.source.eq(src)
        orig = old[old.source.eq(src)]
        for k, mark in m.items():
            v = x[ok & mark]
            assert v.race_id.is_unique and not v.skip.any()
            if not len(v):
                continue
            for per, g in periods(v, k in [*rules, "AB", "ABC", "ABCD"]):
                if len(g):
                    scores.append(dict(source=src, rule=k, period=per, **stats(g)))
            if k not in [*rules, "AB", "ABC", "ABCD"]:
                continue
            for day, g in v.groupby("race_date"):
                daily.append(
                    dict(
                        source=src,
                        rule=k,
                        day=day,
                        n=len(g),
                        hits=g.win.sum(),
                        net=(g.paid - 100).sum(),
                    )
                )
            for per, g in periods(pd.concat([orig, v])):
                if len(g):
                    assert g.race_id.is_unique
                    scores.append(
                        dict(source=src, rule=k + "old", period=per, **summary(g, True))
                    )
            for per, g in periods(v):
                if not len(g):
                    continue
                f = x[x.race_id.isin(g.race_id)]
                rank = f.d_rank.between(4, 5) if k == "E" else f.d_rank.between(6, 7)
                for col in [
                    "d_p",
                    "market",
                    "p_reach",
                    "p_convert",
                    "p_total",
                    "base_joint",
                    "p_joint",
                    "sim",
                ]:
                    ref = f[pick(f, rank, col)].set_index("race_id").loc[g.race_id]
                    assert np.array_equal(ref.decision, g.decision)
                    diff = g.paid - ref.paid.to_numpy()
                    lo, hi = ci(g, diff)
                    controls.append(
                        dict(
                            source=src,
                            rule=k,
                            period=per,
                            ref=col,
                            n=len(g),
                            same=(ref.horse_id.to_numpy() == g.horse_id).sum(),
                            hits=ref.win.sum(),
                            roi=ref.paid.mean(),
                            gain=diff.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
        for k in ["A", "B"]:
            for per, g in periods(x[ok & ~x.skip]):
                if not len(g):
                    continue
                race = g.drop_duplicates("race_id")

                def net(mark):
                    b = g[mark.loc[g.index]]
                    return race.race_id.map(b.set_index("race_id").paid - 100).fillna(0)

                delta = net(m[k]) - net(m[k + "_base"])
                lo, hi = ci(race, delta)
                pairs.append(
                    dict(
                        rule=k,
                        source=src,
                        period=per,
                        n=len(race),
                        diff=delta.sum(),
                        per_race=delta.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
        for k, mark in dict(
            target=x.target,
            old104=x.group104,
            old393=x.add393,
            **{key: m[key] for key in ["A", "B", "C", "AB", "ABC"]},
        ).items():
            for per, v in periods(x[ok & mark]):
                if not len(v):
                    continue
                for tag, flag in features(v).items():
                    g = v[flag]
                    if len(g):
                        profile.append(
                            dict(source=src, rule=k, period=per, segment=tag, **diag(g))
                        )
                if k != "target":
                    continue
                for label, cuts in dict(
                    fast=[0.1, 0.2, 0.3],
                    start=[0.15, 0.3, 0.45],
                    reach=[0.15, 0.3, 0.45, 0.6],
                    convert=[0.1, 0.15, 0.2, 0.25],
                    middle=[0.15, 0.25, 0.35],
                    sweep=[0.1, 0.15, 0.2],
                    joint=[0.02, 0.04, 0.06, 0.08],
                    jump=[0.03, 0.06, 0.1],
                    hold=[0.85, 0.9, 0.95],
                ).items():
                    g = v[v[label].notna()]
                    p = g["p_" + label]
                    for bucket, t in g.groupby(
                        pd.cut(p, [0, *cuts, 1], right=False), observed=True
                    ):
                        bins.append(
                            dict(
                                source=src,
                                period=per,
                                label=label,
                                bin=str(bucket),
                                n=len(t),
                                hits=t[label].sum(),
                                p=t["p_" + label].mean(),
                                actual=t[label].mean(),
                                wins=t.win.sum(),
                                rate=t.win.mean(),
                                roi=t.paid.mean(),
                            )
                        )
    files = []
    for k, rows in dict(
        scores=scores,
        controls=controls,
        daily=daily,
        profile=profile,
        bins=bins,
        pairs=pairs,
    ).items():
        dest = OUT / (k + ".csv")
        pd.DataFrame(rows).to_csv(dest, index=False)
        files.append(dest)
    save("analysis", [Path(__file__), OUT / "result.json", *files])


if __name__ == "__main__":
    main()
