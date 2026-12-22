"""Freeze the replay universe, 100 proposed rules per rank stratum, and pre-2024 selections."""

from pathlib import Path

import pandas as pd
from adapt_select import pick
from break_fit import OLD, OUT, save
from home_raw import KEY, check
from upset_fit import SW
from upside_fit import UP
from upside_score import front


def data():
    check(OUT / "fit.json")
    old = pd.read_parquet(OLD / "decision.parquet")
    prev = pd.read_parquet(UP / "flags.parquet")
    assert old.unseen.equals(old.eligible & ~prev.any(axis=1))
    used = prev.any(axis=1)
    for scope in ["strict", "race"]:
        used |= pd.read_parquet(OLD / (scope + ".parquet")).any(axis=1)
        used |= pd.DataFrame(dict(front(old, scope == "strict"))).any(axis=1)
    blocked = pd.concat(
        [pd.read_csv(OLD / (k + "-ja.csv"), dtype=str) for k in ["union", "simple"]]
    )
    races = old[old.eligible & ~old.race_id.isin(blocked.レースID)].race_id.unique()
    assert set(races).isdisjoint(
        pd.read_parquet(SW / "old.parquet", columns=["race_id"]).race_id
    )
    assert set(races).isdisjoint(
        pd.read_csv(UP / "combined-ja.csv", dtype=str).レースID
    )
    z = pd.read_parquet(OUT / "pred.parquet")
    fields = "source year class_name decision low market market_rank field_size distance track_code p_reach p_start p_fast cv mean".split()
    raw = pd.read_parquet(
        SW / "decision.parquet", columns=KEY + ["d_p", "d_rank"] + fields
    )
    z = (
        z.merge(raw, on=KEY + ["d_p", "d_rank"], validate="1:1")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert len(z) == 59600 and z.groupby("race_id").decision.nunique().eq(1).all()
    z["open_race"] = z.race_id.isin(races)
    z["unused"] = z.open_race & ~pd.MultiIndex.from_frame(z[KEY]).isin(
        pd.MultiIndex.from_frame(old.loc[used, KEY])
    )
    z["mid"] = z.d_rank.between(4, 7)
    z["allowed"] = z.unused & z.mid
    z["primary_block"] = z.race_id.isin(old.loc[old.exclude_primary, "race_id"])
    assert z[z.open_race].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 601,
        "JRA": 15,
    }
    assert z[z.allowed].groupby("source").size().to_dict() == {"JRDB": 328, "JRA": 10}
    z["joint"] = z.lead * z.hold
    z["total"] = z.joint + (1 - z.lead) * z.off
    z["direct"] = z.quick * z.close
    z["time_total"] = z.direct + (1 - z.quick) * z.slow
    z["base_joint"] = z.base_lead * z.base_hold
    z["base_total"] = z.base_joint + (1 - z.base_lead) * z.base_off
    z["blend"] = (z.total + z.time_total) / 2
    z["estimate"] = z.blend * z.low
    z["channel"] = z.joint * z.low
    z["advantage"] = z.hold - z.off
    z["gain"] = z.joint - z.base_joint
    z["pressure"] = z.lead.ge(0.30).groupby(z.race_id).transform("sum") - z.lead.ge(
        0.30
    ).astype(int)
    z["inside_fast"] = z.lead.groupby(z.race_id).cumsum() - z.lead
    z["rival"] = z.lead.where(z.d_rank.le(3), 0).groupby(z.race_id).transform("sum")
    z["leader_gap"] = z.lead - z.groupby("race_id").lead.transform("mean")
    for col in [
        "lead",
        "hold",
        "joint",
        "quick",
        "direct",
        "intent",
        "work",
        "ped_speed",
    ]:
        z["rank_" + col] = z.groupby("race_id")[col].rank(ascending=False, method="min")
    return z


def grid(z, mask):
    # Same thresholds across strata. Never use the actual path for selection.
    filters = dict(
        all=mask,
        debut=z.class_name.eq("新馬"),
        maiden=z.class_name.eq("未勝利"),
        crowded=z.pressure.ge(3),
        free=z.pressure.le(1),
        wide=z.draw.ge(0.5),
        inside=z.draw.lt(0.5),
        long=z.distance.gt(1400),
        staff=z.intent.gt(0),
        threat=z.advantage.ge(0.05),
    )
    styles = dict(
        position=(z.lead.ge(0.3), "joint"),
        finish=(z.hold.ge(0.10), "joint"),
        two=(z.rank_lead.le(5) & z.rank_hold.le(5), "joint"),
        quick=(z.rank_quick.le(4), "direct"),
        agree=(z.rank_lead.le(5) & z.rank_quick.le(5), "joint"),
        popular=(z.market_rank.le(5) & z.lead.ge(0.25), "joint"),
        price=(z.estimate.ge(1) & z.lead.ge(0.25), "joint"),
        path=(z.channel.ge(0.5), "joint"),
        boost=(z.gain.gt(0) & z.lead.ge(0.25), "gain"),
        support=(
            z.rank_lead.le(5) & (z.rank_work.le(5) | z.rank_ped_speed.le(5)),
            "joint",
        ),
    )
    for key, (flag, score) in styles.items():
        for name, t in filters.items():
            yield name + "." + key, pick(z, mask & t & flag, score)


def sets(z):
    return dict(
        mid=z.allowed, top=z.unused & z.d_rank.le(3), tail=z.unused & z.d_rank.ge(8)
    )


def main():
    z = data()
    z.to_parquet(OUT / "decision.parquet", index=False)
    print(
        z[z.allowed]
        .groupby(["source", "class_name"])
        .agg({"race_id": "nunique", "horse_id": "size"})
    )
    truth = pd.read_parquet(
        SW / "settled.parquet",
        columns=KEY + ["win", "paid"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    early = z[z.source.eq("JRDB") & z.year.lt(2024)].copy()
    e = (
        early.assign(ix=early.index)
        .merge(truth, on=KEY, validate="1:1")
        .set_index("ix")
    )
    assert len(e) == len(early)
    files = []
    rows = []
    for scope, m in sets(z).items():
        f = pd.DataFrame(dict(grid(z, m)))
        assert (
            f.shape == (59600, 100)
            and not f.loc[~m].any().any()
            and f.groupby(z.race_id).sum().max().max() <= 1
        )
        files.append(OUT / (scope + ".parquet"))
        f.to_parquet(files[-1], index=False)
        seen = set()
        for rule, flag in f.items():
            t = e[flag.loc[e.index]]
            ids = tuple(t.index)
            net = t.paid - 100
            rows.append(
                dict(
                    scope=scope,
                    rule=rule,
                    n=len(t),
                    hits=t.win.sum(),
                    net=net.sum(),
                    roi=t.paid.mean(),
                    repeat=ids in seen,
                    first=net[t.year.lt(2023)].sum(),
                    second=net[t.year.eq(2023)].sum(),
                    stress=net.sum() - t.paid.max(),
                )
            )
            seen.add(ids)
    v = pd.DataFrame(rows)
    v["passed"] = (
        ~v.repeat
        & v.n.ge(40)
        & v.hits.ge(5)
        & v["first"].gt(0)
        & v.second.gt(0)
        & v.stress.gt(0)
    )
    v.to_csv(OUT / "development.csv", index=False)
    selected = v[v.passed].sort_values(
        ["stress", "n", "rule"], ascending=[False, False, True]
    )
    print(selected.to_string(index=False), flush=True)
    save(
        "selection",
        [
            Path(__file__),
            OUT / "fit.json",
            *files,
            OUT / "development.csv",
            OUT / "decision.parquet",
        ],
        choices=(selected.scope + "." + selected.rule).tolist(),
        primary=["debut.position", "maiden.position"],
    )


if __name__ == "__main__":
    main()
