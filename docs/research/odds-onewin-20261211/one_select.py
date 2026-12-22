"""Select with archived pre-race fields and JRDB settlements through 2023 only."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_diagnose import A
from adapt_select import pick
from one_history import KEY, OLD, OUT, check, save


def assemble():
    for name in ["export", "selection", "fit"]:
        check(OLD / (name + ".json"))
    check(OUT / "fit.json")
    z = pd.read_parquet(OLD / "decision.parquet")
    a = pd.read_parquet(OLD / "flags.parquet", columns=[A])[A]
    z["old1072"] = z.original | a
    z["focus"] = a & z.class_name.eq("1勝")
    z["skip"] = z.race_id.isin(z.loc[z.old1072, "race_id"])
    assert z[z.old1072].race_id.is_unique
    assert z[z.old1072].groupby("source").size().to_dict() == {"JRDB": 1072, "JRA": 38}
    assert z[~z.skip].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 2862,
        "JRA": 94,
    }
    cols = (
        KEY
        + "source decision low market market_rank d_rank d_p mean cv rank_max consensus_ev class_name old1072 focus skip excluded stress prior sim pressure history_ok two chase adaptive r_adj_floor".split()
    )
    x = (
        z[cols]
        .merge(pd.read_parquet(OUT / "pred.parquet"), on=KEY, validate="1:1")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert len(x) == 16269 and x.class_name.eq("1勝").all()
    assert x.groupby("race_id").decision.nunique().eq(1).all()
    assert x[~x.skip].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 761,
        "JRA": 20,
    }
    x["mid"] = x.consensus_ev.between(1, 1.5, inclusive="left")
    x["weaker"] = x.ease.gt(0)
    x["solid"] = x.l_winners.ge(1) | x.win_winners.ge(1)
    x["strong"] = x.l_winners.ge(1)
    x["broke"] = x.maiden.eq(1)
    x["adv"] = x.l_hard.eq(1) | x.older_hard.eq(1)
    x["miss"] = x.l_credit.eq(1) | x.older_credit.eq(1)
    x["rise_both"] = x.delta.gt(0) & x.bonus.gt(0)
    x["relief"] = x.weaker & x.ease_mean.gt(0)
    x["ready"] = x.relative_ease.gt(0)
    x["hidden"] = x.l_finish.ge(4) & (x.l_gap.le(0.6) | x.l_beats.gt(0))
    x["mix"] = np.cbrt(x.full * x.stress * x.d_p)
    x["edge"] = x.full - x.market
    x["verified"] = x.broke & x.win_winners.ge(1)
    x["clean"] = x.l_credit.eq(0)
    return x


def grid(x):
    valid = ~x.skip & x.history_ok
    # Direct transfer and simple tests across the four rank bands.
    for k, (lo, hi) in dict(r67=(6, 7), r45=(4, 5), r13=(1, 3), r810=(8, 10)).items():
        rank = valid & x.d_rank.between(lo, hi)
        yield k + ".transfer.mid", pick(x, rank & x.pressure) & x.mid
        for name, flag in dict(
            full=rank,
            duel=x.pressure,
            maiden=x.broke,
            confirmed=x.verified,
            front=x.broke & x.win_front.eq(1),
            margin=x.broke & x.win_margin.ge(0.3),
            strong=x.strong,
            easier=x.weaker,
            relief=x.relief,
            relative=x.ready,
            adverse=x.adv,
            hidden=x.miss,
            improve=x.delta.gt(0),
            both=x.rise_both,
            market=x.edge.gt(0),
            solid=x.solid & x.delta.gt(0),
            fight=x.pressure & x.broke,
            rebound=x.adv & x.ready,
            hold=x.pressure & x.delta.gt(0),
            fresh=x.n_one.le(2) & x.broke,
            regular=x.n_one.ge(3) & x.broke,
            beaten=x.hidden,
            turn=x.weaker & x.solid,
            finish=x.convert.ge(0.32),
        ).items():
            chosen = pick(x, rank & flag, "mix")
            for gate, eligible in dict(
                any=rank,
                mid=x.mid,
                moderate=x.consensus_ev.between(0.8, 1, inclusive="left"),
                value=x.consensus_ev.ge(1),
                fair=x.full * x.low >= 1,
                long=x.distance.gt(1400),
                turf=x.track_code.eq(1),
                dirt=x.track_code.eq(2),
            ).items():
                yield f"{k}.{name}.{gate}", chosen & eligible


def main():
    x = assemble()
    flags = pd.DataFrame(dict(grid(x)))
    assert (
        not flags[x.skip].any().any()
        and flags.groupby(x.race_id).sum().max().max() <= 1
    )
    x.to_parquet(OUT / "decision.parquet", index=False)
    flags.to_parquet(OUT / "flags.parquet", index=False)
    paid = pd.read_parquet(
        OLD / "settled.parquet",
        columns=KEY + ["win", "paid"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    pre = x[x.year.lt(2024) & x.source.eq("JRDB") & ~x.skip]
    y = pre.assign(seq=pre.index).merge(paid, on=KEY, validate="1:1").set_index("seq")
    assert len(y) == len(pre)
    seen = set()
    rows = []
    for k, m in flags.items():
        b = y[m.loc[y.index]]
        sig = tuple(b.index)
        net = b.paid - 100
        rows.append(
            dict(
                rule=k,
                band=k.split(".")[0],
                duplicate=sig in seen,
                n=len(b),
                hits=int(b.win.sum()),
                roi=b.paid.mean(),
                net=net.sum(),
                first=net[b.year.lt(2023)].sum(),
                second=net[b.year.eq(2023)].sum(),
                zero=net.sum() - b.paid.max(),
            )
        )
        seen.add(sig)
    d = pd.DataFrame(rows)
    d["passed"] = (
        ~d.duplicate
        & d.n.ge(40)
        & d.hits.ge(5)
        & d["first"].gt(0)
        & d.second.gt(0)
        & d.zero.gt(0)
    )
    choices = (
        d[d.passed]
        .sort_values(["zero", "n", "rule"], ascending=[False, False, True])
        .groupby("band")
        .rule.agg(list)
        .to_dict()
    )
    print(d.groupby("band")[["duplicate", "passed"]].sum(), choices)
    d.to_csv(OUT / "development.csv", index=False)
    save(
        "selection",
        [
            Path(__file__),
            OUT / "fit.json",
            OLD / "selection.json",
            OLD / "export.json",
            OUT / "decision.parquet",
            OUT / "flags.parquet",
            OUT / "development.csv",
        ],
        choices=choices,
    )


if __name__ == "__main__":
    main()
