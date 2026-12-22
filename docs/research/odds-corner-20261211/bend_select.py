"""Rebuild exclusions and decide using pre-race inputs. Select only through 2023."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from bend_raw import KEY, OUT, PREV, check, save
from one_history import OLD


def exclusions():
    z = pd.read_parquet(OLD / "decision.parquet")
    one = pd.read_parquet(PREV / "decision.parquet")
    active = ~one.skip & one.history_ok & one.d_rank.between(4, 5)
    primary = pick(one, active & one.pressure, "mix")
    backup = pick(one, active & one.relief, "mix")
    choose = primary & (
        one.track_code.eq(1) | one.consensus_ev.between(0.7, 1, inclusive="left")
    )
    extra = choose | (
        backup & one.track_code.eq(1) & ~one.race_id.isin(one.loc[choose, "race_id"])
    )
    one = one[KEY].assign(add393=extra)
    z["group104"] = pd.read_parquet(
        OLD / "flags.parquet", columns=["r67.pressure.mid"]
    ).iloc[:, 0] & z.class_name.eq("1勝")
    z["old1072"] = (
        z.original
        | pd.read_parquet(OLD / "flags.parquet", columns=["r67.pressure.mid"]).iloc[
            :, 0
        ]
    )
    z = z.merge(one, on=KEY, how="left", validate="1:1")
    z["add393"] = z.add393.eq(True)
    z["old1465"] = z.old1072 | z.add393
    z["skip"] = z.race_id.isin(z.loc[z.old1465, "race_id"])
    assert z[z.old1465].race_id.is_unique
    assert z[z.old1465].groupby("source").size().to_dict() == {"JRDB": 1465, "JRA": 49}
    assert z[~z.skip].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 2469,
        "JRA": 83,
    }
    return z


def features():
    z = exclusions()
    cols = (
        KEY
        + "source decision low market market_rank d_p d_rank mean rank_max cv class_name old1465 skip group104 add393 consensus_ev stress prior sim pressure adaptive chase".split()
    )
    x = (
        z[cols]
        .merge(pd.read_parquet(OUT / "pred.parquet"), on=KEY, validate="1:1")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert len(x) == 59600 and x.groupby("race_id").decision.nunique().eq(1).all()
    assert x[~x.skip].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 2452,
        "JRA": 83,
    }
    x["target"] = ~x.skip & x.d_rank.between(4, 7)
    assert x[x.target].groupby("source").size().to_dict() == {"JRDB": 9802, "JRA": 332}
    x["gain_reach"] = x.p_reach - x.base_reach
    x["gain_win"] = x.p_convert - x.base_convert
    x["mix"] = np.cbrt(x.d_p * x.p_joint * x.p_total)
    x["prior_mix"] = np.cbrt(x.d_p * x.base_joint * x.base_total)
    for k in "fast start middle sweep reach convert joint jump move stay total".split():
        x["r_" + k] = x["p_" + k].groupby(x.race_id).rank(method="min", ascending=False)
    x["balanced"] = x.r_reach.le(5) & x.r_convert.le(5)
    x["promo"] = x.r_middle.le(5) | x.r_sweep.le(5)
    return x


def grid(x):
    valid = x.target & x.reach_n.gt(0)
    for band, rank in dict(
        r47=x.target, r45=x.d_rank.le(5), r67=x.d_rank.ge(6)
    ).items():
        pool = valid & rank
        sets = dict(
            joint=pool,
            reach=x.r_reach.le(3),
            convert=x.r_convert.le(3),
            dual=x.balanced,
            both=x.p_reach.ge(0.35) & x.p_convert.ge(0.15),
            move=x.promo & x.r_joint.le(5),
            sprint=x.r_fast.le(5) & x.r_joint.le(5),
            early=x.r_start.le(5) & x.r_convert.le(5),
            mid=x.r_middle.le(5) & x.r_convert.le(5),
            bend=x.r_sweep.le(5) & x.r_convert.le(5),
            closing=x.r_move.le(4) & x.r_convert.le(5),
            keep=x.r_stay.le(4) & x.r_convert.le(5),
            change=x.gain_reach.gt(0) & x.gain_win.gt(0),
            pressure=x.pressure & x.r_joint.le(5),
            proof=x.reach_hits.ge(1) & x.r_joint.le(5),
            proven=x.convert_hits.ge(1) & x.r_joint.le(5),
            path=x.p_joint.gt(x.p_back) & x.p_total.gt(x.d_p),
            consistent=x.r_joint.le(3) & x.r_total.le(5),
        )
        for name, flag in sets.items():
            best = pick(x, pool & flag, "p_joint")
            for gate, extra in dict(
                any=pool,
                moderate=x.consensus_ev.between(0.7, 1, inclusive="left"),
                mid=x.consensus_ev.between(1, 1.5, inclusive="left"),
                value=x.consensus_ev.ge(1),
                edge=x.p_total.gt(x.market),
                long=x.distance.gt(1400),
                short=x.distance.le(1400),
                turf=x.track_code.eq(1),
                dirt=x.track_code.eq(2),
                four=x.layout.eq(1111),
                maiden=x.class_name.eq("未勝利"),
                one=x.class_name.eq("1勝"),
                higher=x.class_name.isin(["2勝", "3勝", "オープン"]),
            ).items():
                yield f"{band}.{name}.{gate}", best & extra


def main():
    paths = [
        OUT / "fit.json",
        OLD / "selection.json",
        PREV / "export.json",
        PREV / "selection.json",
    ]
    for p in paths:
        check(p)
    x = features()
    flags = pd.DataFrame(dict(grid(x)))
    assert not flags[~x.target].any().any()
    assert flags.groupby(x.race_id).sum().max().max() <= 1
    x.to_parquet(OUT / "decision.parquet", index=False)
    flags.to_parquet(OUT / "flags.parquet", index=False)
    pre = x[x.target & x.source.eq("JRDB") & x.year.lt(2024)]
    fact = pd.read_parquet(
        OLD / "settled.parquet",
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
