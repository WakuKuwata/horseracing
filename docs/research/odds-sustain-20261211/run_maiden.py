"""Descriptive decomposition of the matched control, not an additional holdout."""

from pathlib import Path

import pandas as pd
from adapt_score import periods
from home_raw import check
from rider_score import ci, summary
from run_panel import OUT, PREV, save


def main():
    check(OUT / "switch.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    old = pd.read_parquet(OUT / "old.parquet")
    rows = []
    paths = []
    for src in ["JRDB", "JRA"]:
        tab = pd.read_csv(
            OUT / ("D-" + src + "-ja.csv"),
            dtype={"レースID": str, "馬ID": str, "元候補馬ID": str},
        )
        keep = tab[tab.クラス.eq("未勝利")]
        path = OUT / ("maiden-" + src + "-ja.csv")
        keep.to_csv(path, encoding="utf-8-sig", index=False)
        paths.append(path)
        left = x[x.source.eq(src)]

        def subset(d, k):
            ix = left.race_id.map(d.set_index("レースID")[k])
            u = left[left.horse_id.eq(ix)].sort_values("race_id")
            assert (
                u.race_id.is_unique
                and len(u) == len(d)
                and (u.focus & u.experience).all()
            )
            return u

        winner = subset(keep, "馬ID")
        ref = subset(keep, "元候補馬ID")
        combined = pd.concat([old[old.source.eq(src)], winner], ignore_index=True)
        assert combined.race_id.is_unique
        for k, t in dict(
            maiden=winner,
            original=ref,
            all_maiden=combined,
            rest=subset(tab[~tab.クラス.eq("未勝利")], "馬ID"),
        ).items():
            for per, g in periods(t, True):
                if not len(g):
                    continue
                record = dict(rule=k, source=src, period=per, **summary(g, True))
                if k != "all_maiden":
                    record.update(
                        special=g.specific.sum(),
                        back=g.behind_win.sum(),
                        quote=g.quote.mean(),
                        front=g.joint.sum(),
                        D4=g.d_rank.eq(4).sum(),
                        targetpay=g.loc[g.specific.eq(1), "paid"].sum(),
                    )
                if k == "maiden":
                    b = ref.set_index("race_id").loc[g.race_id]
                    delta = g.paid - b.paid.to_numpy()
                    lo, hi = ci(g, delta)
                    record.update(diff=delta.mean(), lower=lo, upper=hi)
                rows.append(record)
        if src == "JRDB":
            original = pd.read_csv(
                PREV / "combined-ja.csv", dtype={"レースID": str, "馬ID": str}
            )
            total = pd.concat(
                [original, keep.assign(区分="未勝利事後検証")[original.columns]],
                ignore_index=True,
            )
            assert total.レースID.is_unique and len(total) == len(combined)
            paths.append(OUT / "maiden-reference-ja.csv")
            total.sort_values(["日付", "レースID"]).to_csv(
                paths[-1], index=False, encoding="utf-8-sig"
            )
    pd.DataFrame(rows).to_csv(OUT / "maiden.csv", index=False)
    save("maiden", [Path(__file__), OUT / "switch.json", OUT / "maiden.csv", *paths])


if __name__ == "__main__":
    main()
