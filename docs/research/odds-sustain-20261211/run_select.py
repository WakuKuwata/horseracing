"""Prior choices and new pre-race hypotheses, locked before settling 2024 onwards."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_raw import KEY, check
from late_rules import masks as previous
from run_panel import OUT, PREV, save


def features():
    x = pd.read_parquet(PREV / "decision.parquet")
    x["old205"] = previous(x)["ABC"]
    x["old2530"] = x.old2325 | x.old205
    x["blocked"] = x.race_id.isin(x.loc[x.old2530, "race_id"])
    x["focus"] = ~x.blocked & x.d_rank.between(4, 7)
    assert x[~x.blocked].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 1387,
        "JRA": 46,
    }
    assert x[x.focus].groupby("source").size().to_dict() == {"JRDB": 5542, "JRA": 184}
    keep = "hist_burst_avg hist_sustained_avg hist_good_finish_avg hist_route_top_avg hist_second_wave_avg hist_steady_avg hist_late_drive_avg hist_gap_reduction_avg hist_route_win_n hist_burst_n hist_route_top_n recent_sustained recent_burst".split()
    for data in [
        pd.read_parquet(
            OUT / "panel.parquet", columns=KEY + keep, filters=[("evaluate", "=", True)]
        ),
        pd.read_parquet(OUT / "pred.parquet"),
    ]:
        x = x.merge(data, on=KEY, validate="1:1")
    assert len(x) == 59600 and x.groupby("race_id").decision.nunique().eq(1).all()
    x["p_run_chain"] = x.p_run_route_ok * x.p_run_route_win
    x["p_run_pick"] = np.sqrt(x.p_run_specific * x.p_run_chain)
    x["p_run_combined"] = x.p_run_burst + x.p_run_sustained
    x["p_run_total"] = x.new_joint + (1 - x.p_reach) * x.p_run_passwin
    for f in "burst sustained combined second_wave route_ok route_top route_win pick behind_win".split():
        x["rr_" + f] = (
            x["p_run_" + f].groupby(x.race_id).rank(method="min", ascending=False)
        )
    # Compare with best forecast closer excluding self, using pre-race top-three probability.
    order = x.p_late_fastest.groupby(x.race_id).rank(method="first", ascending=False)
    top = x.p_reach.where(order.eq(1)).groupby(x.race_id).transform("max")
    alt = x.p_reach.where(order.eq(2)).groupby(x.race_id).transform("max")
    x["ahead"] = x.p_reach - top.where(order.ne(1), alt)
    return x


def grid(x):
    for band, rank in dict(r47=x.focus, r45=x.d_rank.le(5), r67=x.d_rank.ge(6)).items():
        pool = x.focus & x.experience & rank
        quick = x.rr_burst.le(5)
        stay = x.rr_sustained.le(5)
        wave = x.rr_second_wave.le(5)
        path = x.rr_pick.le(5)
        expected = x.p_cleared.lt(0.15)
        early = x.ahead.gt(0)
        real = x.hist_sustained_avg.gt(0)
        for k, m in dict(
            best=pool,
            quick=quick,
            stay=stay,
            top=x.rr_sustained.le(3),
            both=quick & stay,
            stable=x.rr_combined.le(5),
            path=path,
            move=stay & path,
            burst=quick & path,
            second=wave,
            ahead=early & stay,
            hold=expected & stay,
            cover=expected & early & stay,
            rival=expected & early & path,
            close=stay & x.weight_near.ge(0.5),
            press=stay & wave,
            room=wave & x.pos_fastest.gt(3),
            real=real,
            proof=real & stay,
            twice=x.hist_burst_avg.gt(0) & real,
            finish=x.hist_route_top_avg.gt(0) & stay,
            prior=x.hist_second_wave_avg.gt(0) & path,
            lasted=x.hist_steady_avg.gt(0) & expected & path,
            even=x.rr_route_top.le(5) & x.rr_behind_win.le(5),
        ).items():
            best = pick(x, pool & m, "p_run_pick")
            for gate, condition in dict(
                any=pool,
                moderate=x.consensus_ev.between(0.7, 1, inclusive="left"),
                mid=x.consensus_ev.between(1, 1.5, inclusive="left"),
                value=x.consensus_ev.ge(1),
                edge=x.p_run_total.gt(x.market),
                long=x.distance.gt(1400),
                short=x.distance.le(1400),
                turf=x.track_code.eq(1),
                dirt=x.track_code.eq(2),
                stretch=x.straight_long.eq(1),
                tight=x.straight_long.eq(0),
                hill=x.hill.eq(1),
                other=x.hill.eq(0),
                wet=x.wet.eq(1),
                good=x.wet.eq(0),
                maiden=x.class_name.eq("未勝利"),
                one=x.class_name.eq("1勝"),
                higher=x.class_name.isin(["2勝", "3勝", "オープン"]),
            ).items():
                yield f"{band}.{k}.{gate}", best & condition


def main():
    paths = [
        OUT / "fit.json",
        PREV / "selection.json",
        PREV / "export.json",
        PREV / "result.json",
    ]
    for p in paths:
        check(p)
    x = features()
    flags = pd.DataFrame(dict(grid(x)))
    assert not flags[~x.focus].any().any()
    assert flags.groupby(x.race_id).sum().max().max() <= 1
    x.to_parquet(OUT / "decision.parquet", index=False)
    flags.to_parquet(OUT / "flags.parquet", index=False)
    pre = x[x.focus & x.source.eq("JRDB") & x.year.lt(2024)]
    fact = pd.read_parquet(
        PREV / "settled.parquet",
        columns=KEY + ["win", "paid"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    a = pre.assign(ix=pre.index).merge(fact, on=KEY, validate="1:1").set_index("ix")
    assert len(a) == len(pre)
    rows = []
    seen = set()
    for k, m in flags.items():
        v = a[m.loc[a.index]]
        sig = tuple(v.index)
        net = v.paid - 100
        rows.append(
            dict(
                rule=k,
                band=k.split(".")[0],
                duplicate=sig in seen,
                n=len(v),
                hits=v.win.sum(),
                net=net.sum(),
                zero=net.sum() - v.paid.max(),
                first=net[v.year.lt(2023)].sum(),
                second=net[v.year.eq(2023)].sum(),
                roi=v.paid.mean(),
            )
        )
        seen.add(sig)
    d = pd.DataFrame(rows)
    d["passed"] = (
        ~d.duplicate
        & d.n.ge(40)
        & d.hits.ge(5)
        & d.zero.gt(0)
        & d["first"].gt(0)
        & d.second.gt(0)
    )
    picks = (
        d[d.passed]
        .sort_values(["zero", "n", "rule"], ascending=[False, False, True])
        .groupby("band")
        .rule.agg(list)
        .to_dict()
    )
    print(d.groupby("band")[["duplicate", "passed"]].sum(), picks, flush=True)
    d.to_csv(OUT / "development.csv", index=False)
    save(
        "selection",
        [
            Path(__file__),
            *paths,
            OUT / "decision.parquet",
            OUT / "flags.parquet",
            OUT / "development.csv",
        ],
        picks=picks,
    )


if __name__ == "__main__":
    main()
