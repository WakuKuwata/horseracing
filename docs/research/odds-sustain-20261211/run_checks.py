"""Reconstruct the 100-race comparison using only decision rows; check unselected maidens too."""

from pathlib import Path

import pandas as pd
from adapt_score import periods
from adapt_select import pick
from home_raw import KEY, check
from rider_score import summary
from run_panel import OUT, PREV, save


def main():
    check(OUT / "maiden.json")
    z = pd.read_parquet(OUT / "decision.parquet")
    old = pd.read_csv(PREV / "combined-ja.csv", dtype={"レースID": str})
    assert not z.loc[z.focus, "race_id"].isin(old.レースID).any()
    valid = z.focus & z.experience & z.class_name.eq("未勝利")
    top = pick(z, valid, "d_p")

    def selected(j):
        mask = valid & z.rr_pick.le(j) & z.p_cleared.lt(0.15) & z.ahead.gt(0)
        flag = pick(z, mask, "p_run_pick") & z.consensus_ev.ge(1)
        return z.race_id.isin(z.race_id[flag])

    chosen = selected(5)
    rules = {"rank" + str(j): top & selected(j) for j in [3, 4, 5, 6, 7]}
    rules.update(allD=top, outside=top & ~chosen)
    for field in [
        "market",
        "p_late_combined",
        "p_run_pick",
        "p_run_sustained",
        "p_run_burst",
    ]:
        rules[field] = chosen & pick(z, valid, field)
    x = pd.read_parquet(OUT / "settled.parquet")
    assert x[KEY].equals(z[KEY])
    daily = []
    for src in ["JRDB", "JRA"]:
        v = x[rules["rank5"] & x.source.eq(src)].set_index("race_id")
        y = pd.read_csv(
            OUT / ("maiden-" + src + "-ja.csv"), dtype={"レースID": str, "馬ID": str}
        ).set_index("レースID")
        assert (
            len(v) == len(y)
            and y.index.is_unique
            and (v.horse_id == y.loc[v.index, "馬ID"]).all()
        )
        assert (v.paid == y.loc[v.index, "払戻円"]).all()
        for dt, u in v.groupby("race_date"):
            daily.append(dict(source=src, date=dt, **summary(u)))
    pd.DataFrame(daily).to_csv(OUT / "maiden-days.csv", index=False)
    rows = []
    for k, m in rules.items():
        for src in ["JRDB", "JRA"]:
            for per, a in periods(x[m & x.source.eq(src)]):
                if len(a):
                    rows.append(
                        dict(
                            source=src,
                            rule=k,
                            period=per,
                            special=a.specific.sum(),
                            **summary(a, True),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "checks.csv", index=False)
    save(
        "checks",
        [
            Path(__file__),
            OUT / "maiden.json",
            OUT / "checks.csv",
            OUT / "maiden-days.csv",
        ],
    )


if __name__ == "__main__":
    main()
