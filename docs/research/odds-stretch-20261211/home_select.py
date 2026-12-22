"""Pre-race crossing of late ability, course, price and opponents."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from bend_analysis import masks as previous
from home_raw import BEND, KEY, OUT, check, save


def features():
    x = pd.read_parquet(BEND / "decision.parquet")
    x["old552"] = previous(x)["ABC"]
    x["blocked"] = x.race_id.isin(x.loc[x.old1465 | x.old552, "race_id"])
    x["focus"] = ~x.blocked & x.d_rank.between(4, 7)
    assert x[x.focus].groupby("source").size().to_dict() == {"JRDB": 7594, "JRA": 260}
    aux = pd.read_parquet(
        OUT / "panel.parquet",
        filters=[("evaluate", "=", True)],
        columns=KEY
        + "straight hill straight_long state wet state_src strong_rivals history_date usable_runs power_attack_avg hold_resist_avg rally_recovery_avg rally_reverse_run_n".split(),
    )
    for data in (aux, pd.read_parquet(OUT / "pred.parquet")):
        x = x.merge(data, on=KEY, validate="1:1")
    assert len(x) == 59600 and x.groupby("race_id").decision.nunique().eq(1).all()
    x["new_joint"] = x.p_reach * x.new_convert
    x["new_total"] = x.new_joint + (1 - x.p_reach) * x.new_behind
    for k in "joint total convert attack resist sustain recovery reverse_run".split():
        x["rank_" + k] = (
            x["new_" + k].groupby(x.race_id).rank(method="min", ascending=False)
        )
    danger = x.new_chaser.ge(0.25).astype(int)
    x["threats"] = danger.groupby(x.race_id).transform("sum") - danger
    x["lift"] = x.new_convert - x.p_convert
    return x


def grid(x):
    valid = x.focus & x.reach_n.gt(0)
    for band, rank in dict(r47=x.focus, r45=x.d_rank.le(5), r67=x.d_rank.ge(6)).items():
        pool = valid & rank
        conv = x.rank_convert.le(5)
        power = x.rank_attack.le(5)
        hold = x.rank_resist.le(5)
        rally = x.rank_recovery.le(5)
        duel = x.threats.ge(3)
        for label, flag in dict(
            joint=pool,
            convert=conv,
            dual=conv & x.r_reach.le(5),
            power=power,
            hold=hold,
            rally=rally,
            reverse=x.rank_reverse_run.le(5),
            both=power & hold,
            all3=power & hold & rally,
            finish=conv & power,
            defend=conv & hold,
            regain=conv & rally,
            stable=x.rank_sustain.le(5) & hold,
            clear=conv & ~duel,
            battle=hold & duel,
            lift=x.lift.gt(0) & x.rank_joint.le(5),
            past=x.power_attack_avg.gt(0) & conv,
            saved=x.hold_resist_avg.gt(0) & conv,
            recovered=x.rally_recovery_avg.gt(0) & conv,
            pressure=hold & x.strong_rivals.ge(3),
        ).items():
            best = pick(x, pool & flag, "new_joint")
            for gate, extra in dict(
                any=pool,
                moderate=x.consensus_ev.between(0.7, 1, inclusive="left"),
                mid=x.consensus_ev.between(1, 1.5, inclusive="left"),
                value=x.consensus_ev.ge(1),
                edge=x.new_total.gt(x.market),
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
                yield f"{band}.{label}.{gate}", best & extra


def main():
    paths = [
        OUT / "fit.json",
        BEND / "selection.json",
        BEND / "export.json",
        BEND / "result.json",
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
        BEND / "settled.parquet",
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
