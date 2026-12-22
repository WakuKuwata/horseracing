"""Audited examples. Only pre47 and pre45 led the development ranking."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from home_raw import check, s
from run_panel import OUT, save

MAIN = "pre47"


def masks(x):
    r = pd.read_parquet(OUT / "flags.parquet")
    m = {
        k: r[name]
        for k, name in dict(
            pre47="r47.rival.value",
            pre45="r45.cover.good",
            rare="r67.move.value",
            broad="r47.hold.value",
            class1="r67.top.one",
            speed="r47.quick.any",
            power="r47.stay.any",
            all47="r47.best.any",
        ).items()
    }
    m["extra"] = pd.read_parquet(
        OUT / "position.parquet", columns=["r67.fast.one"]
    ).iloc[:, 0]
    assert s.eh.read(OUT / "selection.json")["picks"]["r47"][0] == "r47.rival.value"
    valid = x.focus & x.experience
    assert m["extra"].equals(
        pick(
            x,
            valid
            & x.d_rank.ge(6)
            & x.ahead.gt(0)
            & x.pos_fastest.gt(1)
            & x.r_reach.between(4, 9)
            & x.rr_burst.le(5),
            "p_run_pick",
        )
        & x.class_name.eq("1勝")
    )
    for j in [3, 4, 5, 6, 7]:
        for name, mask in dict(
            pre=valid & x.rr_pick.le(j) & x.ahead.gt(0) & x.p_cleared.lt(0.15),
            rare=valid & x.d_rank.ge(6) & x.rr_pick.le(j) & x.rr_sustained.le(j),
        ).items():
            m[f"test_{name}{j}"] = pick(x, mask, "p_run_pick") & x.consensus_ev.ge(1)
    assert m["test_pre5"].equals(m["pre47"]) and m["test_rare5"].equals(m["rare"])
    return m


def main():
    check(OUT / "position.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    big = x[x.focus & x.source.eq("JRDB") & x.experience & x.specific.eq(1)].nlargest(
        2, "paid"
    )
    result = []
    for f in ["grid", "position"]:
        r = pd.read_parquet(
            OUT / ("flags.parquet" if f == "grid" else "position.parquet")
        )
        g = pd.read_csv(OUT / (f + ".csv")).query("source=='JRDB'")
        t = g[g.period.eq("all")].set_index("rule")
        t["early"] = g[g.period.eq("early")].set_index("rule").roi
        t["later"] = g[g.period.eq("later")].set_index("rule").roi
        t["without_two"] = t.roi - r.loc[big.index].T.dot(big.paid) / t.n
        t["phase"] = f
        result.append(t.reset_index())
    pd.concat(result, ignore_index=True).to_csv(OUT / "stress.csv", index=False)
    save("stress", [Path(__file__), OUT / "position.json", OUT / "stress.csv"])


if __name__ == "__main__":
    main()
