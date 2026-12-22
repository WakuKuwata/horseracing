"""Reconstruct race exclusions, freeze the selection from JRDB through 2023."""

from pathlib import Path

import evaluate_finish as e
import pandas as pd
from margins import OUT, check, f, save, sc

plan = [
    "JRDB through 2023 only. 1 unit per race. Prior candidates removed by entire race. JRA separate.",
    "Primary: D4-7, display [80,150], model gain >=0.5pp, at least one of narrow margin, improving margin, weaker rivals or relief of front pressure.",
    "Secondary by distance and D rank. Select maximum net with largest payout zeroed among >=20 bets >=3 wins, reject nonpositive. Break ties by net then volume then order. No later selection.",
    "Pick highest enhanced probability times quote, break ties D rank then horse number, also for union.",
]


def data():
    check(OUT / "learn.json")
    z, y, _, _ = sc.data()
    a = z.class_name.eq("未勝利")
    y = y[a].reset_index(drop=True)
    z = z[a].reset_index(drop=True)
    old = pd.read_csv(sc.OUT / "tickets.csv", dtype={"レースID": str})
    main = old[["mid45", "mid67", "short45", "all.primary.both", "joint.all"]].any(
        axis=1
    )
    ex = {"earlier": ~z.free, "finish": z.race_id.isin(old.loc[main, "レースID"])}
    p = z.free & z.midrank & z.d_ev.between(0.8, 1) & z.gain_win.ge(0.005)
    ex["fair_both_ranks"] = z.race_id.isin(z.loc[p, "race_id"])
    ex["short_value"] = z.race_id.isin(
        z.loc[z.free & z.short & z.r45 & z.band & z.gain_win.ge(0.005), "race_id"]
    )
    log = pd.DataFrame(ex)
    z["unused_now"] = ~log.any(axis=1)
    log["eligible"] = z.unused_now
    z["old52"] = e.one(z, p & z.short & z.r45)
    z["old_price"] = e.one(z, z.free & z.short & z.r45 & z.d_ev.between(0.8, 1))
    z["old_race"] = z.race_id.isin(z.loc[z.old52, "race_id"])
    z["old_control"] = z.old_price & ~z.old_race
    z["old_long"] = e.one(z, p & ~z.short & z.r45)
    z["old_long_base"] = e.one(z, z.free & ~z.short & z.r45 & z.d_ev.between(0.8, 1))
    orig = pd.read_csv(sc.OUT / "details.csv", dtype={"レースID": str})
    assert set(zip(z.loc[z.old52, "race_id"], z.loc[z.old52, "horse_number"])) == set(
        zip(
            orig.loc[orig.短距離未勝利52, "レースID"],
            orig.loc[orig.短距離未勝利52, "馬番"],
        )
    )
    assert not (z.unused_now & (z.old_race | z.old_long)).any()
    assert z.groupby("race_id").unused_now.nunique().max() == 1
    pred = pd.read_parquet(OUT / "forecast.parquet").rename(
        columns={"known": "prev_available"}
    )
    assert set(pred) & set(z) == set(f.key) | {"prev_finish"}
    z = z.merge(pred.drop(columns="prev_finish"), on=f.key, how="left", validate="1:1")
    assert z.enhanced.notna().all()
    assert (z.loc[z.old52, "gap"] - z.loc[z.old52, "beaten"]).abs().max() < 1e-6
    z["up"] = z.enhanced - z.reference
    z["value_new"] = z.enhanced * z.low
    z["relief_front"] = z.was_front.eq(1) & (z.fewer_fast.gt(0) | z.shorter.gt(0))
    z["close"] = z.gap.le(0.6)
    z["improve"] = z.gap_step.ge(0.2)
    z["easier"] = z.weaken.ge(2)
    z["case"] = z.close | z.improve | z.easier | z.relief_front
    z["supported"] = z.next_win.ge(1)
    z["faster"] = z.idm_step.ge(3)
    z["year"] = z.race_date.str[:4].astype(int)
    assert z[z.unused_now & ~z.short & z.source.eq("JRDB")].race_id.nunique() == 311
    return z, y, log


def one(z, b, sort="value_new"):
    return (
        z[b]
        .sort_values([sort, "d_rank", "horse_number"], ascending=[False, True, True])
        .drop_duplicates("race_id")
        .index
    )


def families(z):
    return {
        d + r: z.unused_now & dist & rank
        for d, dist in [("over", ~z.short), ("short", z.short)]
        for r, rank in [("45", z.r45), ("67", z.d_rank.between(6, 7)), ("13", z.top)]
    }


def gates(z):
    a = z.d_ev
    return (
        dict(
            fair=a.between(0.8, 1),
            wide=a.between(0.8, 1.5),
            value=z.band,
            model=z.value_new.gt(1) & z.low.le(30),
            lower=a.between(0.6, 1),
        ),
        dict(
            gain=z.up.ge(0.005),
            positive=z.up.gt(0),
            beatD=z.enhanced.gt(z.d_p),
            all=z.enhanced.gt(0),
        ),
        dict(
            case=z.case,
            close=z.close,
            growth=z.improve,
            easier=z.easier,
            field=z.supported,
            front=z.relief_front,
            idm=z.faster,
            any=z.gap.notna(),
        ),
    )


def grid(z):
    price, model, history = gates(z)
    tests = {}
    for family, mask in families(z).items():
        order = (
            z[mask]
            .sort_values(
                ["value_new", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .index
        )
        for i, x in price.items():
            for j, b in model.items():
                for k, h in history.items():
                    if j == "all" and k == "any":
                        continue
                    rows = order[(x & b & h).to_numpy()[order]]
                    tests[".".join([family, i, j, k])] = (
                        z.loc[rows, "race_id"].drop_duplicates().index
                    )
    return tests


def main():
    z, y, log = data()
    print(
        z[z.unused_now].groupby(["source", "short", z.year.lt(2024)]).race_id.nunique()
    )
    early = (z.source.eq("JRDB") & z.year.lt(2024)).to_numpy()
    out = {}
    for k, idx in grid(z).items():
        a = y.loc[idx[early[idx]]]
        net = int(a.paid.sum() - 100 * len(a))
        out[k] = dict(
            n=len(a),
            wins=int(a.win.sum()),
            net=net,
            stress=net - int(a.paid.max() if len(a) else 0),
        )
    choices = {}
    for family in families(z):
        options = [
            k
            for k, v in out.items()
            if k.startswith(family + ".")
            and v["n"] >= 20
            and v["wins"] >= 3
            and v["stress"] > 0
        ]
        choices[family] = max(
            options,
            key=lambda k: tuple(out[k][m] for m in ["stress", "net", "n"]),
            default=None,
        )
    print(choices)
    assert not (OUT / "selection.json").exists()
    pd.concat(
        [z[["race_id", "race_date", "source", "distance"]], log], axis=1
    ).drop_duplicates("race_id").to_csv(OUT / "exclusions.csv", index=False)
    save(
        "selection.json",
        [
            Path(__file__),
            OUT / "exclusions.csv",
            OUT / "learn.json",
            sc.OUT / "details.csv",
            sc.OUT / "tickets.csv",
            Path(sc.__file__),
            Path(e.__file__),
        ],
        plan=plan,
        choices=choices,
        results=out,
    )


if __name__ == "__main__":
    main()
