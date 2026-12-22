"""Fix one ticket per race from pre-race scores; choose on JRDB through 2023 only."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import KEY, OLD, OUT, PREV, check, save


def data():
    check(OUT / "fit.json")
    for k in ["selection", "audit", "export"]:
        check(OLD / (k + ".json"))
    cols = "year source decision low market market_rank d_rank d_p d_ev mean rank_max cv class_name deb field_size track_code distance strict ties bothways conv sim front_full old usable consensus one_d_p joint_win".split()
    z = pd.read_parquet(OLD / "features.parquet", columns=KEY + cols)
    z = (
        z.merge(pd.read_parquet(OUT / "predictions.parquet"), on=KEY, validate="1:1")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert len(z) == 60205 and z.groupby("race_id").decision.nunique().eq(1).all()
    z["original"] = z.old | (
        z.strict & z.usable & z.consensus & z.bothways.ge(0.05) & z.conv.ge(0.38)
    )
    d = pd.read_csv(OLD / "decisions-ja.csv", dtype={"レースID": str}).set_index(
        "レースID"
    )
    assert z[z.original].race_id.is_unique
    z["excluded"] = z.race_id.isin(z[z.original].race_id)
    assert z.excluded.equals(
        z.race_id.isin(d[d["併用79"] | d.旧案購入馬番.notna()].index)
    )
    assert z[z.original].groupby("source").size().to_dict() == {"JRA": 23, "JRDB": 785}
    assert z[~z.excluded].groupby("source").race_id.nunique().to_dict() == {
        "JRA": 109,
        "JRDB": 3149,
    }
    z["target"] = ~z.excluded & z.d_rank.between(4, 7)
    assert z[z.target].groupby("source").size().to_dict() == {"JRA": 436, "JRDB": 12585}
    z["history_ok"] = z.pastN.ge(1)
    z["evidence"] = z.duel_n.gt(0) | z.back_n.gt(0)
    z["both_seen"] = z.duel_n.gt(0) & z.back_n.gt(0)
    z["proved"] = z.duel_kept.gt(0) | z.back_placed.gt(0)
    z["varied"] = z.tempo_types.ge(2)
    z["best_pace"] = z[["adj_fast", "adj_level", "adj_slowpace"]].idxmax(axis=1)
    z["expected_ev"] = z.adaptive * z.low
    z["consensus_ev"] = z["mean"] * z.low
    z["market_gap"] = z.adaptive - z.market
    z["model_gap"] = z.adaptive - z.d_p
    z["contrarian"] = z.market_rank.gt(z.d_rank)
    z["weak_leaders"] = (
        z.adaptive.where(z.d_rank.le(3), 0).groupby(z.race_id).transform("sum").lt(0.50)
    )
    for k in [
        "new_duel_keep",
        "new_duel_win",
        "new_back_win",
        "new_back_top",
        "adj_floor",
        "adaptive",
        "conv",
        "bothways",
        "adj_mix",
        "base_won",
        "plain_floor",
    ]:
        z["r_" + k] = z[k].groupby(z.race_id).rank(ascending=False, method="min")
    z["pressure"] = z.r_new_duel_keep.le(5) & z.r_new_duel_win.le(5)
    z["chase"] = z.r_new_back_win.le(5) & z.r_new_back_top.le(5)
    z["tempo_ok"] = z.r_adj_floor.le(5) & z.floor_ratio.ge(0.75)
    z["score"] = z.pressure.astype(int) + z.chase.astype(int) + z.tempo_ok.astype(int)
    z["two"] = z.score.ge(2)
    z["balanced"] = z.score.eq(3)
    z["worst_rank"] = z[["r_new_duel_win", "r_new_back_win", "r_adj_floor"]].max(axis=1)
    z["stress"] = np.cbrt(z.new_duel_win * z.new_back_win * z.adj_floor)
    z["prior"] = np.cbrt(z.base_duel_win * z.base_back_win * z.plain_floor)
    z["gain"] = z.stress - z.prior
    return z


def pick(x, mask, score="stress"):
    return mask & x[score].where(mask).groupby(x.race_id).rank(
        ascending=False, method="first"
    ).eq(1)


def hypotheses(z):
    # Anchors and modifiers fixed before evaluation. Require actual horse history for new rules.
    valid = ~z.excluded & z.history_ok
    parts = {"middle": z.d_rank.between(4, 7), "upper": z.d_rank.between(1, 3)}
    for pool, rank in parts.items():
        a = rank & valid
        for kind, flag in dict(
            two=z.two,
            all3=z.balanced,
            pressure=z.pressure,
            chase=z.chase,
            tempo=z.tempo_ok,
            lift=z.gain.gt(0) & z.two,
            experienced=z.evidence & z.two,
            proved=z.proved & z.two,
            varied=z.varied & z.tempo_ok,
            floor3=z.r_adj_floor.le(3),
            dual=z.r_new_duel_win.le(5) & z.r_new_back_win.le(5),
            carry=z.worst_rank.le(5) & z.floor_ratio.ge(0.75),
        ).items():
            best = pick(z, a & flag)
            conditions = dict(
                any=rank,
                edge=z.market_gap.gt(0),
                ev=z.expected_ev.ge(1),
                price=z.low.between(4, 15),
                mid=z.consensus_ev.between(1, 1.5, inclusive="left"),
                agreed=z.rank_max.le(7 if pool == "middle" else 3),
                finish=z.conv.ge(0.32 if pool == "middle" else 0.38),
                form=z.bothways.ge(0.03 if pool == "middle" else 0.05),
                weak=z.weak_leaders,
                short=z.distance.le(1400),
                long=z.distance.gt(1400),
                grass=z.track_code.eq(1),
                dirt=z.track_code.eq(2),
                maiden=z.class_name.eq("未勝利"),
                one=z.class_name.eq("1勝"),
                surprise=z.contrarian,
                improve=z.history_gain.gt(0),
                nearer=z.d_rank.le(5 if pool == "middle" else 2),
                deeper=z.d_rank.ge(6 if pool == "middle" else 3),
            )
            for suffix, gate in conditions.items():
                yield f"{pool}.{kind}.{suffix}", best & gate
    # Rank-specific auxiliary scans. The two rank bands are independent exploratory families.
    for tag, rank in {
        "r45": z.d_rank.between(4, 5),
        "r67": z.d_rank.between(6, 7),
    }.items():
        for k, flag in dict(
            two=z.two,
            pressure=z.pressure,
            chase=z.chase,
            tempo=z.tempo_ok,
            experienced=z.evidence & z.two,
            stress=z.worst_rank.le(6),
            lift=z.gain.gt(0) & z.history_gain.gt(0) & z.worst_rank.le(7),
        ).items():
            best = pick(z, valid & rank & flag)
            for j, v in dict(
                any=rank,
                value=z.market_gap.gt(0),
                mid=z.consensus_ev.between(1, 1.5, inclusive="left"),
                turf=z.track_code.eq(1),
                dirt=z.track_code.eq(2),
                short=z.distance.le(1400),
                long=z.distance.gt(1400),
                win=z.conv.ge(0.30),
                stable=z.rank_max.le(7),
                prior=z.proved,
                one=z.class_name.eq("1勝"),
                maiden=z.class_name.eq("未勝利"),
            ).items():
                yield f"{tag}.{k}.{j}", best & v


def main():
    z = data()
    r = pd.DataFrame(dict(hypotheses(z)))
    assert not r[z.excluded | ~z.history_ok].any().any()
    assert r.groupby(z.race_id).sum().max().max() <= 1
    pre = z.source.eq("JRDB") & z.year.lt(2024)
    y = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY + ["win", "paid"],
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
    seen = set()
    for name, m in r.items():
        g = q[m.loc[q.index]]
        net = g.paid - 100
        sig = tuple(g.index)
        rows.append(
            dict(
                pool=name.split(".")[0],
                rule=name,
                duplicate=sig in seen,
                n=len(g),
                hits=g.win.sum(),
                net=net.sum(),
                roi=g.paid.mean(),
                first=net[g.race_date.lt("2023")].sum(),
                second=net[g.race_date.ge("2023")].sum(),
                stress=net.sum() - g.paid.max(),
            )
        )
        seen.add(sig)
    d = pd.DataFrame(rows)
    d["pass_gate"] = (
        ~d.duplicate
        & d.n.ge(40)
        & d.hits.ge(5)
        & d.stress.gt(0)
        & d["first"].gt(0)
        & d.second.gt(0)
    )
    chosen = {}
    for pool, v in d.groupby("pool"):
        ok = v[v.pass_gate].sort_values(
            ["stress", "n", "rule"], ascending=[False, False, True]
        )
        print(
            pool,
            len(v),
            len(ok),
            ok.head(6).round(2).to_string(index=False),
            flush=True,
        )
        chosen[pool] = ok.rule.to_list()
    d.to_csv(OUT / "development.csv", index=False)
    z.to_parquet(OUT / "decision.parquet", index=False)
    r.to_parquet(OUT / "flags.parquet", index=False)
    save(
        "selection",
        [
            Path(__file__),
            OLD / "selection.json",
            OLD / "audit.json",
            OLD / "export.json",
            OUT / "fit.json",
            OUT / "decision.parquet",
            OUT / "flags.parquet",
            OUT / "development.csv",
        ],
        choices=chosen,
        primary="middle.two.any",
        split="2024-01-01",
    )


if __name__ == "__main__":
    main()
