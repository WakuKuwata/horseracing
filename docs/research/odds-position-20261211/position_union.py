"""Post-hoc union with explicit priority, all-starter market controls and tail stress."""

from pathlib import Path

import numpy as np
import pandas as pd
from position_panel import OUT, check, write
from position_score import periods, score, weights
from position_select import pick


def main():
    check(OUT / "verified.json")
    t = pd.read_parquet(OUT / "replay.parquet")
    a = pd.read_csv(OUT / "tickets-ja.csv", dtype={"レースID": str, "馬ID": str})
    a["優先案"] = np.select(
        [a["探索72"], a["探索108"], a["探索42"]], [1, 2, 3], default=4
    )
    a = a[a["優先案"] < 4].sort_values("優先案").drop_duplicates("レースID")
    a = a.sort_values(["開催日", "レースID"])
    q = t.merge(
        a[["レースID", "馬ID", "優先案"]],
        left_on=["race_id", "horse_id"],
        right_on=["レースID", "馬ID"],
        how="left",
        validate="1:1",
    )
    assert q["優先案"].count() == len(a) == 152
    assert q.loc[q["優先案"].notna(), "new"].all()
    rows = []
    for src, b in q[q.unused & q.race_id.isin(a["レースID"])].groupby("source"):
        for per, u in periods(b):
            for mode in [2, 3]:
                z = u[u["優先案"].le(mode)].set_index("race_id").sort_index()
                if z.empty:
                    continue
                m = u.race_id.isin(z.index)
                days = sorted(t.loc[t.new & t.source.eq(src), "race_date"].unique())
                days = [d for d in days if d[:4] in set(u.race_date.str[:4])]
                w = weights(days)
                for name, g in {
                    "plan": z,
                    "market": u.loc[pick(u, m, "market")]
                    .set_index("race_id")
                    .sort_index(),
                    "D": u.loc[pick(u, m, "d_p")].set_index("race_id").sort_index(),
                }.items():
                    assert z.index.equals(g.index) and (z.decision == g.decision).all()
                    d = (
                        (z.paid - g.paid)
                        .groupby(z.race_date)
                        .agg(["sum", "size"])
                        .reindex(days, fill_value=0)
                    )
                    lo, hi = None, None
                    if w is not None:
                        sizes = w @ d["size"].values
                        mask = sizes > 0
                        lo, hi = np.quantile(
                            (w[mask] @ d["sum"].values) / sizes[mask], [0.025, 0.975]
                        )
                    rows.append(
                        dict(
                            source=src,
                            period=per,
                            rule=str(mode) + name,
                            **score(g, days, w),
                            zero2=(g.paid.sum() - g.paid.nlargest(2).sum()) / len(g),
                            same=(z.horse_id == g.horse_id).sum(),
                            delta=(z.paid - g.paid).mean(),
                            diff_lo=lo,
                            diff_hi=hi,
                        )
                    )
    v = pd.DataFrame(rows)
    a.to_csv(OUT / "union-ja.csv", index=False, encoding="utf-8-sig")
    v.to_csv(OUT / "combination.csv", index=False)
    print(
        v[
            (v.source == "JRDB")
            & (v.period.isin(["all", "later", "early"]) | v.rule.eq("3plan"))
        ][
            "period rule n hits roi net zero zero2 days red lo hi same delta diff_lo diff_hi".split()
        ]
        .round(2)
        .to_string(index=False)
    )
    write(
        "combined.json",
        [
            Path(__file__),
            OUT / "verified.json",
            OUT / "union-ja.csv",
            OUT / "combination.csv",
        ],
    )


if __name__ == "__main__":
    main()
