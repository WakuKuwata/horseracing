"""Reconstruct the 706 exclusions; compare D runners-up using only pre-race data."""

from pathlib import Path

import numpy as np
import pandas as pd
from crowd_select import ARMS, KEY, PREV, RIDER, STAB, check, s
from crowd_select import OUT as OLD

OUT = OLD.with_name("odds-runnerup-20261211-v1")
FIN = OUT.with_name("odds-finish-20261211-v1")
FILES = [
    OLD / "audit.json",
    OLD / "selection.json",
    RIDER / "trust.json",
    FIN / "fits.json",
    PREV / "fits.json",
]


def save(name, files, **kw):
    s.eh.write(
        OUT / (name + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in files})
    )


def features():
    for p in FILES:
        check(p)
    x = pd.read_parquet(RIDER / "horses.parquet")
    v = pd.read_parquet(
        STAB,
        columns=KEY
        + "source decision d_rank d_p low market mean cv sd top_votes rank_max".split()
        + [k + "_rank" for k in ARMS],
    )
    x = x.merge(
        v,
        on=KEY + ["source", "decision", "d_rank", "d_p", "low", "market"],
        validate="1:1",
    )
    x = x.merge(pd.read_parquet(FIN / "predictions.parquet"), on=KEY, validate="1:1")
    pos = pd.read_parquet(
        PREV / "predictions.parquet",
        columns=KEY
        + ["known", "recent", "frame"]
        + [
            k + str(i)
            for k in ("pos", "win", "podium", "victory", "count")
            for i in range(5)
        ],
    )
    x = x.merge(pos, on=KEY + ["count0", "count1"], validate="1:1")
    assert (x.known.isna() | x.known.le(x.day)).all()
    assert len(x) == 60205 and x.groupby("race_id").decision.nunique().eq(1).all()
    tags = pd.read_csv(OLD / "decisions-ja.csv", dtype={"レースID": str}).set_index(
        "レースID"
    )
    assert tags.index.is_unique and set(tags.index) == set(x[x.strict].race_id)
    old = tags["旧案馬番"].fillna(tags["過剰不問174馬番"])
    x["old"] = x.horse_number.eq(x.race_id.map(old))
    x["excluded"] = x.race_id.isin(old.dropna().index)
    x["focus"] = x.horse_number.eq(x.race_id.map(tags["安定121馬番"])) & x.d_rank.eq(2)
    x["group174"] = x.horse_number.eq(x.race_id.map(tags["過剰不問174馬番"]))
    # The previous ledger uses a blank horse number when a policy abstains.
    for flag in ["old", "group174", "focus"]:
        x[flag] = x[flag].fillna(False).astype(bool)
    assert x.old.groupby(x.race_id).transform("any").equals(x.excluded)
    assert x[x.old].race_id.is_unique and x[x.old].groupby(
        "source"
    ).size().to_dict() == {"JRDB": 706, "JRA": 20}
    assert x[x.focus].groupby("source").size().to_dict() == {"JRDB": 75, "JRA": 3}
    x["d2"] = x.d_rank.eq(2)
    assert x[x.d2].race_id.is_unique and x.d2.sum() == 4066
    x["scope"] = np.select(
        [x.ties.gt(1), ~x.strict, x.fav],
        ["tie", "agree", "favorite"],
        default="different",
    )
    x["deb"] = x.class_name.eq("新馬")
    x["votes1"] = x[[k + "_rank" for k in ARMS]].eq(1).sum(axis=1)
    x["votes2"] = x[[k + "_rank" for k in ARMS]].le(2).sum(axis=1)
    x["consensus"] = x.top_votes.eq(8)
    x["edge"] = x["mean"] - x.market
    x["value8"] = x["mean"] * x.low
    x["winlift"] = x.direct - x.simple
    x["convlift"] = x.conv - x.conv0
    x["ability"] = x.dtop_d_p - x.d_p
    x["relative"] = x.d_p / x.dtop_d_p
    x["haspast"] = x.history_runs.gt(0)
    x["bothways"] = x[["press_p", "rally_p"]].min(axis=1)
    prob = x[["pos" + str(i) for i in range(5)]].to_numpy()
    wins = x[["win" + str(i) for i in range(5)]].to_numpy()
    x["blend5"] = (prob * wins).sum(axis=1)
    x["sd5"] = np.sqrt((prob * (wins - x.blend5.to_numpy()[:, None]) ** 2).sum(axis=1))
    x["floor5"] = x.blend5 - x.sd5
    x["balance"] = x.sd5 / x.blend5
    x["styles"] = (x[["count" + str(i) for i in range(5)]] > 0).sum(axis=1)
    x["successful_styles"] = (x[["podium" + str(i) for i in range(5)]] > 0).sum(axis=1)
    x["fav_under"] = x.fav_market - x.fav_d_p
    x["modelgap"] = x.dtop_market - x.market
    x["gain8"] = x.edge - x.race_id.map(x[x.dtop].set_index("race_id").edge)
    # Relative advantages over the D favourite are calculated for the same race.
    for side, flag in [("one", x.dtop), ("market1", x.fav)]:
        b = x[flag].set_index("race_id")
        assert b.index.is_unique
        for col in "horse_number low market mean d_p sim change chance_held trouble_full front_full direct conv joint_win floor5 history_convert".split():
            x[side + "_" + col] = x.race_id.map(b[col])
    x["vs1"] = x["mean"] - x.one_mean
    x["beat1"] = x.sim.gt(x.one_sim)
    x["resist"] = x.floor5.ge(x.one_floor5)
    x["usable"] = x.d2 & ~x.excluded & x.ties.eq(1)
    assert (x.loc[x.focus, "consensus"] & x.loc[x.focus, "group174"]).all()
    return x


def library(x):
    # All alternatives use D rank 2. The favourite group is separate from the original hypothesis.
    gates = dict(
        all=x.d2,
        near=x.ability.le(0.06),
        tight=x.ability.le(0.03),
        ratio=x.relative.ge(0.8),
        votes=x.votes1.gt(0),
        high=x.d_p.ge(0.18),
        edge=x.edge.ge(0.04),
        cheap=x.value8.ge(1.2),
        mid=x.value8.between(0.9, 1.5, inclusive="left"),
        price=x.low.between(4, 9),
        leader=x.one_market.ge(0.3),
        rankgap=x.market_rank.ge(4),
        otheredge=x.gain8.gt(0),
        scenario=x.beat1,
        floor=x.resist,
        back=x.chance_held.ge(0.14),
        front=x.front_full.ge(x.one_front_full),
        shift=x.change.ge(x.one_change),
        safe=x.trouble_full.le(0.15),
        balanced=x.balance.le(0.35),
        push=x.push.ge(0),
        dual=x.bothways.ge(0.05),
        strong=x.conv.ge(0.38),
        convert=x.conv.ge(x.one_conv),
        lift=x.winlift.gt(0) & x.haspast,
        convertlift=x.convlift.gt(0) & x.haspast,
        hist=x.history_wins.ge(1),
        versatile=x.successful_styles.ge(2),
        previous=x.recent_wins.gt(0),
        surprise=x.joint_win.gt(x.market),
        debut=x.deb,
        raced=~x.deb,
        maiden=x.class_name.eq("未勝利"),
        short=x.distance.le(1400),
        long=x.distance.gt(1400),
        turf=x.track_code.eq(1),
        dirt=x.track_code.eq(2),
    )
    for pool in ["different", "favorite", "agree"]:
        base = x.usable & x.scope.eq(pool)
        yield pool + ".raw.all", base
        for anchor, condition in dict(
            any=x.d2, near=gates["near"], edge=gates["edge"], debut=x.deb, raced=~x.deb
        ).items():
            for k, m in gates.items():
                if anchor != "any" and k not in (
                    "votes",
                    "high",
                    "back",
                    "front",
                    "scenario",
                    "shift",
                    "balanced",
                    "floor",
                    "convert",
                    "dual",
                    "lift",
                    "surprise",
                    "price",
                    "near",
                    "edge",
                    "push",
                    "mid",
                    "strong",
                ):
                    continue
                if (
                    anchor == k
                    or (anchor == "edge" and k == "near")
                    or (anchor == "debut" and k == "lift")
                ):
                    continue
                yield f"{pool}.{anchor}.{k}", base & x.consensus & condition & m


def main():
    OUT.mkdir(exist_ok=True)
    z = features()
    x = z[z.d2].reset_index(drop=True)
    pre = x.year.le(2023) & x.source.eq("JRDB")
    y = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    a = (
        x.loc[pre, KEY]
        .assign(i=x.index[pre])
        .merge(y, on=KEY, validate="1:1")
        .set_index("i")
    )
    assert len(a) == pre.sum()
    r = pd.DataFrame(dict(library(x)))
    assert not r.loc[~x.usable].any().any()
    rows = []
    for key, m in r.items():
        v = a[m.loc[a.index]]
        net = v.paid - 100
        rows.append(
            dict(
                pool=key.split(".")[0],
                rule=key,
                n=len(v),
                hits=int(v.win.sum()),
                net=int(net.sum()),
                roi=v.paid.mean(),
                stress=net.sum() - v.paid.max(),
                first=net[v.race_date.lt("2023")].sum(),
                second=net[v.race_date.ge("2023")].sum(),
            )
        )
    t = pd.DataFrame(rows)
    t["eligible"] = t.n.ge(25) & t.hits.ge(4)
    t["passed"] = t.eligible & t.stress.gt(0) & t["first"].gt(0) & t.second.gt(0)
    t["duplicate"] = r[pre].T.duplicated().to_numpy()
    choices = {}
    for pool, g in t.groupby("pool"):
        v = g[g.passed & ~g.duplicate].sort_values(
            ["stress", "n", "rule"], ascending=[False, False, True]
        )
        choices[pool] = v.rule.to_list()
        print(pool, len(g), g.eligible.sum(), len(v), v.head(6).to_string(index=False))
    t.to_csv(OUT / "development.csv", index=False)
    x.to_parquet(OUT / "rank2.parquet", index=False)
    z.to_parquet(OUT / "features.parquet", index=False)
    r.to_parquet(OUT / "flags.parquet", index=False)
    save(
        "selection",
        [
            Path(__file__),
            *FILES,
            STAB,
            OLD / "decisions-ja.csv",
            OUT / "features.parquet",
            OUT / "rank2.parquet",
            OUT / "flags.parquet",
            OUT / "development.csv",
        ],
        choices=choices,
        primary="different.any.near",
        split="2024-01-01",
    )


if __name__ == "__main__":
    main()
