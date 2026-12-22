"""Replay earlier selections, then freeze choices using development races only."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_analysis import masks as previous
from home_raw import KEY, check
from late_raw import OUT, PREV, save


def features():
    x = pd.read_parquet(PREV / "decision.parquet")
    x["old308"] = previous(x)["ABC"]
    x["old2325"] = x.old1465 | x.old552 | x.old308
    x["blocked"] = x.race_id.isin(x.loc[x.old2325, "race_id"])
    x["focus"] = ~x.blocked & x.d_rank.between(4, 7)
    assert x[~x.blocked].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 1592,
        "JRA": 48,
    }
    assert x[x.focus].groupby("source").size().to_dict() == {"JRDB": 6362, "JRA": 192}
    keep = "late_passwin_n late_fastest_avg late_back_fast_avg late_back_top_avg late_passwin_avg max_catchable max_caught_gap max_clock_top max_late_save max_back_gain late_deficit_avg late_space_avg late_weak_count late_pace_count late_mid_top_avg late_far_top_avg".split()
    for data in [
        pd.read_parquet(
            OUT / "panel.parquet", columns=KEY + keep, filters=[("evaluate", "=", True)]
        ),
        pd.read_parquet(OUT / "combined.parquet"),
    ]:
        x = x.merge(data, on=KEY, validate="1:1")
    assert len(x) == 59600 and x.groupby("race_id").decision.nunique().eq(1).all()
    assert x.groupby("race_id").p_cleared.nunique().eq(1).all()
    # Separate estimates for three conditional gap bands, normalized within horse.
    denom = sum(x["p_late_" + k + "_prob"] for k in ["near", "mid", "far"])
    mix = 0
    for k in ["near", "mid", "far"]:
        x["weight_" + k] = x["p_late_" + k + "_prob"] / denom
        mix = mix + x["weight_" + k] * x["p_late_" + k + "_win"]
    x["gap_win"] = mix
    x["p_late_bygap"] = mix * (1 - x.p_reach)
    x["p_late_byfront"] = (
        x.p_late_sweepwin * x.p_cleared + x.p_late_normalwin * (1 - x.p_cleared)
    ) * (1 - x.p_reach)
    x["p_late_prior"] = x.new_behind * (1 - x.p_reach)
    x["p_late_combined"] = np.cbrt(
        x.p_late_bygap * x.p_late_behind_win * x.p_late_byfront
    )
    x["p_late_total"] = x.new_joint + (1 - x.p_reach) * x.p_late_passwin
    for k in "combined bygap byfront prior passwin fastest back_fast behind_win near_win mid_win far_win sweepwin normalwin".split():
        x["pos_" + k] = (
            x["p_late_" + k].groupby(x.race_id).rank(ascending=False, method="min")
        )
    w = x.p_reach
    loss = w * x.p_late_fail_front
    x["rival_loss"] = (loss.groupby(x.race_id).transform("sum") - loss) / (
        w.groupby(x.race_id).transform("sum") - w
    )
    x["experience"] = x.late_passwin_n.gt(0)
    return x


def grid(x):
    for band, rank in dict(r47=x.focus, r45=x.d_rank.le(5), r67=x.d_rank.ge(6)).items():
        pool = x.focus & x.experience & rank
        quick = x.pos_fastest.le(5)
        late = x.pos_combined.le(5)
        far = x.pos_far_win.le(5)
        mid = x.pos_mid_win.le(5)
        pace = x.p_cleared.ge(0.15)
        for k, m in dict(
            best=pool,
            fast=quick,
            top=x.pos_fastest.le(3),
            end=x.pos_back_fast.le(4),
            late=late,
            both=quick & late,
            far=far & quick,
            mid=mid & quick,
            packed=x.weight_near.ge(0.5) & quick,
            wide=x.weight_far.ge(0.25) & far,
            range=mid & far & x.pos_near_win.le(5),
            chance=x.pos_sweepwin.le(4) & pace,
            fade=quick & pace,
            weak=quick & x.rival_loss.ge(0.60),
            solid=x.pos_normalwin.le(4) & ~pace,
            solo=x.pos_normalwin.le(5) & x.pos_sweepwin.le(5),
            real=x.late_back_fast_avg.gt(0) & late,
            clock=x.max_clock_top.ge(1) & quick,
            recovery=x.max_catchable.ge(2) & late,
            closing=x.max_back_gain.ge(5) & quick,
            podium=x.late_back_top_avg.gt(0) & quick,
            speed=x.late_fastest_avg.gt(0),
            gain=x.p_late_combined.gt(x.p_late_prior) & late,
            fixed=x.pos_prior.le(5) & quick,
        ).items():
            best = pick(x, pool & m, "p_late_combined")
            for gate, condition in dict(
                any=pool,
                moderate=x.consensus_ev.between(0.7, 1, inclusive="left"),
                mid=x.consensus_ev.between(1, 1.5, inclusive="left"),
                value=x.consensus_ev.ge(1),
                edge=x.p_late_total.gt(x.market),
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
        OUT / "field.json",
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
