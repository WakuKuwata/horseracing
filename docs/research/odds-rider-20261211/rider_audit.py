"""Condition stability, negative controls and reproducibility of the batched choices."""

from pathlib import Path

import pandas as pd
from rider_inputs import KEY, OUT, PREV, check, save
from rider_score import ci, load, periods, summary


def main():
    check(OUT / "analysis.json")
    z, m = load()
    pair = z.fav | z.dtop
    old = z.old389.groupby(z.race_id).transform("any")
    old310 = z.old310.groupby(z.race_id).transform("any")
    assert (~old310 | old).all()
    assert z.loc[m.old389, "race_id"].is_unique
    assert z.loc[m.incrementextra389, "race_id"].is_unique
    assert not (m.incrementextra389 & old).any()
    assert (m.old389 | m.incrementextra389).equals(m.incrementextend389)
    assert (m.old310 | m.incrementextra310).equals(m.incrementextend310)
    for src, g in z.groupby("source"):
        assert (g[g.fav].low.to_numpy() > 0).all()
    rows = []
    tests = {}

    def high(v):
        return pair & v.where(pair).groupby(z.race_id).rank(
            method="first", ascending=False
        ).eq(1)

    for arm in ["full", "base", "odds"]:
        p = z["prob_" + arm]
        total = z[arm + "_D"] + z[arm + "_M"]
        gap = abs(z[arm + "_D"] - z[arm + "_M"])
        h = high(p * z.low)
        for threshold in [0.04, 0.06, 0.08]:
            for label, filter_ in dict(
                positive=z.push.ge(0),
                negative=z.push.lt(0),
                all=pair,
                established=z.push.ge(0) & z.rider_n.ge(100),
                plus=z.push.ge(0.01),
                start=z.start_idx.notna() & z.push.ge(0),
            ).items():
                b = (
                    h
                    & ~old
                    & total.ge(0.35)
                    & gap.ge(threshold)
                    & (p * z.low).ge(0.8)
                    & filter_
                )
                tests[f"{arm}_{threshold}_{label}"] = b
    assert tests["full_0.06_positive"].equals(m.incrementextra389)
    # For the direct decision, use the higher win probability before any exclusion.
    assert (
        z.chosen
        & z.confidence.ge(0.35)
        & z.margin.ge(0.06)
        & z.cold_full.le(0.30)
        & ~z.trap
    ).equals(m.direct)
    tests.update(
        D_preferred=z.chosen & z.dtop,
        M_preferred=z.chosen & z.fav,
        D_primary=m.direct & z.dtop,
        M_primary=m.direct & z.fav,
        skip=~m.direct.groupby(z.race_id).transform("any") & z.chosen,
        D_flip=m.incrementextra389 & z.dtop & ~z.chosen,
        D_same=m.incrementextra389 & z.dtop & z.chosen,
        M_same=m.incrementextra389 & z.fav & z.chosen,
        market_change=z.fav & z.changed.eq(1),
        market_down=z.fav & z.push_diff.le(-0.03),
        market_up=z.fav & z.early_change.ge(0.03),
        market_safe=z.fav & z.trap,
    )
    testcols = z[KEY].copy()
    for name, mask in tests.items():
        assert z.loc[mask, "race_id"].is_unique
        testcols[name] = mask
        for src, g in z[mask].groupby("source"):
            for per, u in periods(g):
                if not len(u) or per not in ["all", "early", "later"]:
                    continue
                cp = z[z.race_id.isin(u.race_id) & pair]
                d = cp[cp.dtop].set_index("race_id").loc[u.race_id]
                b = cp[cp.fav].set_index("race_id").loc[u.race_id]
                rows.append(
                    dict(
                        rule=name,
                        source=src,
                        period=per,
                        D_hits=int(d.win.sum()),
                        M_hits=int(b.win.sum()),
                        D_roi=d.paid.mean(),
                        M_roi=b.paid.mean(),
                        **summary(u, per == "all"),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sensitivity.csv", index=False)
    print(
        df.query(
            "source=='JRDB' and period=='all' and (rule.str.startswith('full_0.06') or rule.str.contains('primary'))"
        )[["rule", "n", "hits", "roi", "net", "D_hits", "M_hits"]]
    )
    oldflags = z[m.old310].set_index("race_id")
    allold = z[m.old389].set_index("race_id").loc[oldflags.index]
    assert (oldflags.decision == allold.decision).all()
    # The delayed historical jockey is a separate measurement, never a race-day input.
    h = pd.read_parquet(OUT / "history.parquet", columns=KEY + ["actual_rider"])
    b = (
        z[pair]
        .merge(
            pd.read_parquet(PREV / "panel.parquet", columns=KEY + ["known", "recent"]),
            on=KEY,
            validate="1:1",
        )
        .merge(h, on=KEY, how="left", validate="1:1")
    )
    assert (b.known.isna() | b.known.le(b.day)).all()
    b["actual_change"] = b.actual_rider.ne(b.rider) & b.actual_rider.notna()
    b["exact"] = (b.day - pd.to_timedelta(b.previous_days_ago, unit="D")).eq(b.recent)
    b["fallback"] = ~b.exact & b.changed.notna()
    b["other_prev"] = b.prev_id.ne(b.refprev) & b.refprev.notna() & b.prev_id.notna()
    b["other_switch"] = b.other_prev & b.changed.ne(b.refprev.ne(b.rider).astype(float))
    b["blank"] = b.start_idx.isna()
    print(
        b.groupby("source")[
            [
                "actual_change",
                "exact",
                "fallback",
                "other_prev",
                "other_switch",
                "blank",
            ]
        ].sum()
    )
    # Compare the whole decision set and abstention on the same unit of observation.
    contrasts = []
    for src, x in z.groupby("source"):
        for per, u in periods(x):
            if not len(u) or per not in ["all", "early", "later"]:
                continue
            q = u[u.fav].set_index("race_id")
            for name, r1, r2 in [
                ("always", "always", "M"),
                ("main", "main", "main_base"),
                ("direct", "direct", "old389"),
                ("extend", "incrementextend389", "old389"),
                ("extend310", "incrementextend310", "old310"),
            ]:

                def ret(k):
                    return (
                        u[m.loc[u.index, k]].set_index("race_id").paid - 100
                    ).reindex(q.index, fill_value=0)

                diff = ret(r1) - ret(r2)
                lo, hi = ci(q, diff)
                contrasts.append(
                    dict(
                        source=src,
                        period=per,
                        rule=name,
                        base=r2,
                        n=len(q),
                        delta=diff.sum(),
                        mean=diff.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(contrasts).to_csv(OUT / "impact.csv", index=False)
    save(
        "audit",
        [
            Path(__file__),
            OUT / "analysis.json",
            OUT / "sensitivity.csv",
            OUT / "impact.csv",
        ],
    )


if __name__ == "__main__":
    main()
