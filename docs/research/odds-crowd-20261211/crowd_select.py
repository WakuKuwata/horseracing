"""Freeze race-level candidates using only decision data and pre-2024 settlements."""

from pathlib import Path

import numpy as np
import pandas as pd
from rider_inputs import KEY, PREV, check, s
from rider_inputs import OUT as RIDER

OUT = RIDER.with_name("odds-crowd-20261211-v1")
STAB = RIDER.with_name("odds-stability-20261211-v1") / "horses.parquet"
ARMS = list("DEFGHAIJ")


def store(name, paths, **kw):
    s.eh.write(
        OUT / (name + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in paths})
    )


def panel():
    for k in ["trust", "selection", "export"]:
        check(RIDER / (k + ".json"))
    z = pd.read_parquet(RIDER / "trust.parquet")
    f = pd.read_parquet(RIDER / "flags.parquet")
    assert z[KEY].equals(f[KEY])
    z["old"] = f.incrementextend389
    z["focus"] = f.incrementextra389 & z.dtop & ~z.chosen
    z["old389race"] = z.race_id.isin(z[z.old389].race_id)
    z["excluded"] = z.race_id.isin(z[z.old].race_id)
    cols = [
        "decision",
        "low",
        "source",
        "d_p",
        "d_rank",
        "market",
        "rank_max",
        "cv",
        "mean",
        "top_votes",
    ] + [k + "_rank" for k in ARMS]
    v = pd.read_parquet(STAB, columns=KEY + cols)
    z = z.merge(v, on=KEY + cols[:6], how="inner", validate="1:1")
    assert len(z) == 15269 and z.groupby("race_id").decision.nunique().eq(1).all()
    assert z.groupby("race_id").old.sum().max() == 1
    assert np.allclose(
        z.market, (1 / z.low) / (1 / z.low).groupby(z.race_id).transform("sum")
    )
    z["first8"] = z[[k + "_rank" for k in ARMS]].eq(1).sum(axis=1)
    z["edge8"] = z["mean"] - z.market
    z["ev8"] = z["mean"] * z.low
    z["q2"] = z.market.where(z.market_rank.eq(2)).groupby(z.race_id).transform("max")
    z["othermax"] = z.market.where(~z.dtop & ~z.fav).groupby(z.race_id).transform("max")
    z["hhi"] = (z.market**2).groupby(z.race_id).transform("sum")
    z["meff"] = 1 / z.hhi
    z["other3"] = (
        z.market.where(z.market_rank.le(3), 0).groupby(z.race_id).transform("sum")
    )
    z["price_gap"] = z.fav_market - z.q2
    z["over"] = z.fav_market - z.full_M
    z["under"] = z.full_D - z.dtop_market
    z["excess"] = (
        z.fav_market / (z.fav_market + z.dtop_market) - z.full_M / z.confidence
    )
    z["ratio"] = z.dtop_low / z.fav_low
    z["adv"] = z.full_D * z.dtop_low / (z.full_M * z.fav_low)
    z["reverse"] = z.full_M.gt(z.full_D) & z.adv.gt(1)
    z["debut"] = z.class_name.eq("新馬")
    z["ridergap"] = z.push - z.race_id.map(z[z.fav].set_index("race_id").push)
    z["frontgap"] = z.front_full - z.race_id.map(
        z[z.fav].set_index("race_id").front_full
    )
    z["m_trouble"] = z.race_id.map(z[z.fav].set_index("race_id").trouble_full)
    assert z.q2.notna().all() and (z.loc[z.focus, "reverse"]).all()
    print(z[z.dtop].groupby(["source", "excluded", "reverse"]).size())
    return z


def rules(z):
    # Three disjoint pools, each has at most one proposed horse per race.
    d = z.dtop & ~z.excluded
    a = d & z.reverse
    b = d & ~z.reverse & z.over.gt(0) & z.adv.gt(1)
    c = (
        ~z.excluded
        & ~z.reverse
        & ~z.fav
        & z.d_rank.between(2, 5)
        & z.over.gt(0)
        & z.adv.le(1)
        & z.edge8.gt(0)
    )
    c = c & z.edge8.where(c).groupby(z.race_id).rank(
        ascending=False, method="first"
    ).eq(1)
    gates = dict(
        all=z.low.gt(0),
        over=z.over.gt(0),
        over2=z.over.ge(0.02),
        share30=z.fav_market.ge(0.3),
        gap10=z.price_gap.ge(0.10),
        pair5=z.excess.ge(0.05),
        two=z.confidence.ge(0.4),
        big=z.ratio.ge(1.7),
        open=z.othermax.lt(0.15),
        third=z.othermax.ge(0.15),
        favRisk=z.m_trouble.ge(0.15),
        duel=z.fav_duel.ge(0.30),
        short=z.distance.le(1400),
        long=z.distance.gt(1400),
        turf=z.track_code.eq(1),
        dirt=z.track_code.eq(2),
        debut=z.debut,
        raced=~z.debut,
    )
    horse = dict(
        any=z.low.gt(0),
        rank2=z.market_rank.eq(2),
        rank3=z.market_rank.ge(3),
        stable=z.top_votes.eq(8),
        strong=z.first8.ge(6),
        value=z.ev8.ge(1.20),
        mid=z.ev8.between(1, 1.5, inclusive="left"),
        shortprice=z.low.le(5),
        push=z.push.ge(0),
        pushup=z.ridergap.gt(0),
        change=z.changed.eq(1),
        forward=z.frontgap.ge(0),
        start=z.cold_full.le(0.3),
        safe=z.trouble_full.lt(0.15),
        pace=z.change.ge(0),
    )
    for name, base in dict(reverse=a, aligned=b, third=c).items():
        own = horse.copy()
        if name != "third":
            own.update(
                bargain=z.under.ge(0.02),
                even=z.ev.ge(1),
                diff6=z.margin.ge(0.06),
                near=z.margin.lt(0.06),
            )
        # Singles plus a limited set of interactions with prechosen concentration measures.
        seen = set()
        for g, x in gates.items():
            for h, y in own.items():
                if h != "any" and g not in {"all", "over", "gap10", "pair5", "two"}:
                    continue
                mask = base & x & y
                sig = np.packbits(mask.to_numpy(dtype=bool)).tobytes()
                if sig in seen:
                    continue
                seen.add(sig)
                yield f"{name}.{g}.{h}", mask

    # Additional competing explanations. Never merge these rules with each other.
    outside = ~z.excluded & ~z.fav & z.d_rank.between(2, 5)
    for tag, metric in dict(
        rank=-z.d_rank, edge=z.edge8, price=z.ev8, position=z.sim - z.market
    ).items():
        selected = outside & metric.where(outside).groupby(z.race_id).rank(
            method="first", ascending=False
        ).eq(1)
        for label, condition in dict(
            over=z.over.gt(0),
            relative=z.reverse,
            large=z.fav_market.ge(0.30),
            isolated=z.price_gap.ge(0.10),
        ).items():
            for h in ["any", "stable", "mid", "push", "safe", "forward"]:
                yield f"rival.{tag}.{label}.{h}", selected & condition & horse[h]


def choose(z):
    r = pd.DataFrame(dict(rules(z)))
    pre = z.source.eq("JRDB") & z.year.lt(2024)
    y = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    q = (
        z.loc[pre, KEY]
        .assign(idx=z.index[pre])
        .merge(y, on=KEY, validate="1:1")
        .set_index("idx")
    )
    assert len(q) == pre.sum()
    rows = []
    for key, m in r.items():
        a = q[m.loc[q.index]]
        net = a.paid - 100
        rows.append(
            dict(
                pool=key.split(".")[0],
                rule=key,
                n=len(a),
                hits=int(a.win.sum()),
                roi=a.paid.mean(),
                net=net.sum(),
                stress=net.sum() - a.paid.max(),
                first=net[a.race_date.lt("2023")].sum(),
                second=net[a.race_date.ge("2023")].sum(),
            )
        )
    t = pd.DataFrame(rows)
    t["pass_gate"] = (
        t.n.ge(25) & t.hits.ge(4) & t.stress.gt(0) & t["first"].gt(0) & t.second.gt(0)
    )
    t.to_csv(OUT / "development.csv", index=False)
    choices = {}
    for k, v in t.groupby("pool"):
        ok = v[v.n.ge(25) & v.hits.ge(4)].sort_values(
            ["pass_gate", "stress", "n", "rule"], ascending=[False, False, False, True]
        )
        print(k, len(v), v.pass_gate.sum(), ok.head(3).to_string(index=False))
        if len(ok):
            choices[k] = ok.iloc[0].rule
    assert not r[z.excluded].any().any()
    assert r.groupby(z.race_id).sum().max().max() <= 1
    assert (
        r[[v for k, v in choices.items() if k != "rival"]]
        .sum(axis=1)
        .groupby(z.race_id)
        .sum()
        .max()
        <= 1
    )
    z.to_parquet(OUT / "decision.parquet", index=False)
    r.to_parquet(OUT / "rules.parquet", index=False)
    store(
        "selection",
        [
            Path(__file__),
            STAB,
            RIDER / "selection.json",
            RIDER / "trust.json",
            RIDER / "export.json",
            OUT / "rules.parquet",
            OUT / "decision.parquet",
            OUT / "development.csv",
        ],
        choices=choices,
        passed=t[t.pass_gate].rule.tolist(),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    choose(panel())
