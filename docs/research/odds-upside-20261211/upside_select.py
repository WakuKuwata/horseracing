"""Replay old selections, define additional rules using decision-time fields only."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_raw import KEY, check
from upset_fit import SW
from upside_fit import OUT, UP, save


def build():
    check(OUT / "fit.json")
    x = pd.read_parquet(UP / "decision.parquet")
    old = pd.read_parquet(UP / "flags.parquet")
    a = pd.read_parquet(OUT / "factors.parquet")
    s = pd.read_parquet(
        SW / "decision.parquet",
        columns=KEY + ["market", "market_rank", "source", "class_name", "low"],
    )
    a = a.merge(s, on=KEY, validate="1:1")
    leaders = a[a.d_rank.le(3)].copy()
    leaders["lost"] = leaders.d_p - leaders.enhanced
    leaders["over"] = leaders.d_p - leaders.market
    leaders["risk"] = leaders.lost.ge(0.01) | leaders.market_rank.ge(5)
    leaders["soft"] = leaders.workout_rank.le(0.5) & leaders.finish.lt(55)
    leaders["weak_record"] = leaders.people.lt(0)
    g = leaders.groupby("race_id")
    sums = g[["lost", "over", "risk", "soft", "weak_record"]].sum()
    sums["top_p"] = g.d_p.sum()
    sums["top_market"] = g.market.sum()
    sums["top_gap"] = g.d_p.max() - g.d_p.min()
    sums["fav_loss"] = leaders.loc[leaders.d_rank.eq(1)].set_index("race_id").lost
    means = (
        g[
            [
                "work",
                "finish",
                "blood",
                "people",
                "trainer",
                "jockey",
                "idm",
                "idm_change",
                "work_change",
                "clock_change",
            ]
        ]
        .mean()
        .add_prefix("leader_")
    )
    adds = a[KEY + [k for k in a if k not in x]]
    z = (
        x.merge(adds, on=KEY, validate="1:1")
        .join(sums, on="race_id")
        .join(means, on="race_id")
    )
    assert z[KEY].equals(x[KEY])

    def on(f):
        return z.race_id.isin(z.loc[f, "race_id"])

    z["case47"] = old["disagree.value"] & z.d_rank.ge(6)
    z["case59"] = old["debut.price"] & z.d_rank.eq(5)
    z["prior429"] = on(old["disagree.value"] | old["debut.price"])
    z["eligible"] = z.fresh & ~z.prior429 & ~on(old["upper.agree"] | old["upper.value"])
    z["unseen"] = z.eligible & ~old.any(axis=1)
    z["exclude_primary"] = on(old["miss35.popular"])
    assert z[z.eligible].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 683,
        "JRA": 19,
    }
    assert on(old.any(axis=1)).equals(z.fresh)
    z["delta"] = z.enhanced - z.d_p
    z["edge"] = z.enhanced - z.market
    z["enh_ev"] = z.enhanced * z.low
    z["combined"] = np.sqrt(z.enhanced * z.joint)
    z["rating"] = np.sqrt(z.combined * z.market)
    z["odds_ev"] = z.combined * z.low
    z["fit_work"] = z.workout_rank.ge(0.75) | z.finish.gt(z.leader_finish)
    z["fit_blood"] = z.blood.gt(0) & z.blood.gt(z.leader_blood)
    z["fit_staff"] = z.people.gt(z.leader_people)
    z["fit_form"] = z.idm_change.gt(0) | z.clock_change.gt(0.1) | z.work_change.ge(5)
    z["votes"] = z[["fit_work", "fit_blood", "fit_staff", "fit_form"]].sum(axis=1)
    z["change_up"] = z.enhanced.gt(z.d_p)
    return z


def rules(z, strict):
    valid = z.mid & (z.unseen if strict else z.eligible)
    gates = dict(
        all=valid,
        market_gap=z.agree3.lt(3),
        risk=z.risk.ge(2),
        weak_training=z.soft.ge(1),
        weak_staff=z.weak_record.ge(1),
        downgrade=z.lost.gt(0.01),
        open=z.upset.ge(0.35),
        maiden=z.class_name.eq("未勝利"),
        debut=z.class_name.eq("新馬"),
        long=z.distance.gt(1400),
    )
    styles = dict(
        price=(z.enh_ev.ge(1), "enhanced"),
        work=(z.fit_work & z.market_rank.le(7), "combined"),
        blood=(z.fit_blood & z.odds_ev.ge(0.8), "combined"),
        staff=(z.fit_staff & z.market_rank.le(7), "enhanced"),
        rise=(z.fit_form & z.odds_ev.ge(0.8), "combined"),
        balanced=(z.votes.ge(2) & z.odds_ev.ge(0.8), "combined"),
        supported=(z.market_rank.le(5) & z.change_up, "rating"),
        second=(z.d_rank.eq(5) & z.market_rank.le(6), "enhanced"),
        outsiders=(
            z.d_rank.ge(6) & z.market_rank.le(7) & z.odds_ev.ge(0.8),
            "combined",
        ),
        recovery=(z.change_up & z.odds_ev.ge(1), "delta"),
    )
    for kind, (test, by) in styles.items():
        one = pick(z, valid & test, by)
        for k, m in gates.items():
            yield k + "." + kind, one & m


def main():
    z = build()
    z.to_parquet(OUT / "decision.parquet", index=False)
    early = z[z.year.lt(2024) & z.source.eq("JRDB")]
    labels = pd.read_parquet(
        UP / "settled.parquet",
        columns=KEY + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    t = (
        early.assign(ix=early.index)
        .merge(labels, on=KEY, validate="1:1")
        .set_index("ix")
    )
    assert len(t) == len(early)
    rows = []
    files = []
    for scope, strict in [("strict", True), ("race", False)]:
        flags = pd.DataFrame(dict(rules(z, strict)))
        assert (
            flags.shape == (len(z), 100)
            and flags.groupby(z.race_id).sum().max().max() <= 1
        )
        assert not flags.loc[~z.eligible | ~z.mid].any().any()
        files.append(OUT / (scope + ".parquet"))
        flags.to_parquet(files[-1], index=False)
        seen = set()
        for k, f in flags.items():
            u = t[f.loc[t.index]]
            ids = tuple(u.index)
            net = u.paid - 100
            rows.append(
                dict(
                    scope=scope,
                    rule=k,
                    n=len(u),
                    hits=u.win.sum(),
                    roi=u.paid.mean(),
                    net=net.sum(),
                    duplicate=ids in seen,
                    first=net[u.year.lt(2023)].sum(),
                    second=net[u.year.eq(2023)].sum(),
                    stress=net.sum() - u.paid.max(),
                )
            )
            seen.add(ids)
    v = pd.DataFrame(rows)
    v["passed"] = (
        v.n.ge(40)
        & v.hits.ge(5)
        & ~v.duplicate
        & v["first"].gt(0)
        & v.second.gt(0)
        & v.stress.gt(0)
    )
    v.to_csv(OUT / "development.csv", index=False)
    print(v[v.passed])
    print(
        z[z.unseen & z.mid]
        .groupby("source")
        .agg(n=("race_id", "size"), races=("race_id", "nunique"))
    )
    save(
        "selection",
        [
            Path(__file__),
            OUT / "fit.json",
            *files,
            OUT / "development.csv",
            OUT / "decision.parquet",
        ],
        selected=(v.scope + "." + v.rule)[v.passed].tolist(),
    )


if __name__ == "__main__":
    main()
