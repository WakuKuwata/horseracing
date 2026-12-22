"""Exploratory second pass, after viewing the first grid. No holdout claims."""

from pathlib import Path

import pandas as pd
from adapt_score import periods
from adapt_select import pick
from home_raw import KEY, check
from run_panel import OUT, save
from run_score import stats


def candidates(x):
    quicker = x.rr_burst.le(5)
    strong = x.rr_sustained.le(5)
    center = x.r_reach.between(4, 9)
    close = x.r_reach.le(9) & x.weight_near.ge(0.5)
    for band, rank in dict(r47=x.focus, r45=x.d_rank.le(5), r67=x.d_rank.ge(6)).items():
        ok = x.focus & x.experience & rank & x.ahead.gt(0) & x.pos_fastest.gt(1)
        for name, f in dict(
            middle=center,
            near=close,
            pace=center & strong,
            fast=center & quicker,
            wide=close & strong,
            range=x.r_reach.le(9) & x.rr_second_wave.le(5),
            proven=x.hist_sustained_avg.gt(0) & x.r_reach.le(9),
            quick=x.hist_burst_avg.gt(0) & x.r_reach.le(9),
            either=(strong | quicker) & x.r_reach.le(9),
            reserve=x.pos_fastest.between(2, 5) & x.r_reach.le(9),
            ready=x.rr_sustained.le(5) & x.p_cleared.lt(0.15),
            finish=x.rr_route_top.le(5) & x.r_reach.le(9),
        ).items():
            flag = pick(x, ok & f, "p_run_pick")
            for gate, other in dict(
                any=ok,
                leader=x.p_cleared.lt(0.15),
                mid=x.market_rank.between(3, 6),
                top=x.market_rank.le(5),
                value=x.consensus_ev.ge(1),
                moderate=x.consensus_ev.between(0.7, 1, inclusive="left"),
                short=x.distance.le(1400),
                long=x.distance.gt(1400),
                dirt=x.track_code.eq(2),
                turf=x.track_code.eq(1),
                maiden=x.class_name.eq("未勝利"),
                one=x.class_name.eq("1勝"),
            ).items():
                yield f"{band}.{name}.{gate}", flag & other


def main():
    check(OUT / "profile.json")
    x = pd.read_parquet(OUT / "decision.parquet")
    flags = pd.DataFrame(dict(candidates(x)))
    assert (
        not flags[~x.focus].any().any()
        and flags.groupby(x.race_id).sum().max().max() <= 1
    )
    z = pd.read_parquet(OUT / "settled.parquet")
    assert x[KEY].equals(z[KEY])
    rows = []
    for k, m in flags.items():
        for src in ["JRDB", "JRA"]:
            for per, v in periods(z[m & z.source.eq(src)]):
                if per == "all" or src == "JRDB":
                    rows.append(dict(rule=k, source=src, period=per, **stats(v)))
    pd.DataFrame(rows).to_csv(OUT / "position.csv", index=False)
    flags.to_parquet(OUT / "position.parquet", index=False)
    save(
        "position",
        [
            Path(__file__),
            OUT / "profile.json",
            OUT / "position.csv",
            OUT / "position.parquet",
        ],
    )


if __name__ == "__main__":
    main()
