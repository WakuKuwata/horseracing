"""Freeze incremental rules without using fresh outcomes or later returns."""

from pathlib import Path

import pandas as pd
from transfer_fit import OUT, PREV, check, key, save


def pick(z, b, by):
    return (
        z[b]
        .sort_values([by, "d_rank", "horse_number"], ascending=[False, True, True])
        .drop_duplicates("race_id")
        .index
    )


def main():
    check(OUT / "choice.json")
    z = pd.read_parquet(OUT / "choice.parquet")
    z["price"] = z.low * z.combined
    z["adjusted"] = z.low * (z.d_p + z.change)
    z["benefit"] = z.delta.ge(0.005)
    possible = ~z.isfav & z.role_runs.gt(0)
    pressure = z.risk.ge(0.15)
    main_pool = possible & z.d_rank.le(7) & z.low.between(3, 20)
    main_gate = pressure & main_pool & z.benefit
    masks = {}

    def add(k, m, by):
        idx = pick(z, m, by)
        masks[k] = z.index.isin(idx)

    add("primary", main_gate, "conditional")
    add("risk_only", main_pool & pressure, "conditional")
    add("gain_only", main_pool & z.benefit, "conditional")
    add("risk_free", main_pool, "conditional")
    add("shift", pressure & possible & z.benefit, "conditional")
    add("duel", possible & z.p_spent.ge(0.025) & (z.duel - z.normal >= 0.005), "duel")
    add(
        "behind",
        possible & z.p_lost.ge(0.15) & (z.behind - z.normal >= 0.005),
        "behind",
    )
    add("pressure", pressure & possible, "conditional")
    add("all", possible, "conditional")
    add("strong", possible & pressure & z.benefit & z.d_rank.le(3), "conditional")
    add(
        "middle",
        possible & pressure & z.benefit & z.d_rank.between(4, 7),
        "conditional",
    )
    add("value", main_gate, "adjusted")
    add("support", possible & pressure & z.benefit & z.d_ev.ge(1), "conditional")
    add("oppose", possible & pressure & z.benefit & z.f_d_rank.gt(1), "conditional")
    dev = z.source.eq("JRDB") & ~z.fresh & z.year.le(2023)
    raw = pd.read_parquet(
        PREV / "replay.parquet",
        columns=key + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    samples = (
        z.loc[dev, key]
        .assign(i=z.index[dev])
        .merge(raw, on=key, validate="1:1")
        .set_index("i")
    )
    assert len(samples) == dev.sum()
    trials = []
    test = {}
    for fam, b in dict(
        top=z.d_rank.le(3),
        mid=z.d_rank.between(4, 7),
        seven=z.d_rank.le(7),
        any=z.d_rank.ge(1),
    ).items():
        for price, p in dict(
            broad=z.low.between(3, 20),
            fair=z.d_ev.between(0.5, 1),
            over=z.d_ev.ge(1) & z.low.le(30),
        ).items():
            for risk, r in dict(
                medium=pressure, high=z.risk.ge(0.2), spent=z.p_spent.ge(0.025)
            ).items():
                for effect, e in dict(
                    min=z.benefit,
                    high=z.delta.ge(0.015),
                    slow=z.benefit & z.drain.le(0.15),
                    challenged=z.benefit & z.f_d_rank.gt(1),
                ).items():
                    for by in ["conditional", "adjusted"]:
                        name = ".".join([fam, price, risk, effect, by])
                        idx = pick(z, possible & b & p & r & e, by)
                        test[name] = idx
                        a = samples.loc[samples.index.intersection(idx)]
                        net = int(a.paid.sum() - len(a) * 100)
                        stress = net - int(a.paid.max() if len(a) else 0)
                        trials.append(
                            dict(
                                name=name,
                                n=len(a),
                                hits=int(a.win.sum()),
                                net=net,
                                stress=stress,
                                roi=a.paid.mean(),
                            )
                        )
    df = pd.DataFrame(trials)
    df.to_csv(OUT / "training.csv", index=False)
    good = df[(df.n >= 40) & (df.hits >= 5) & (df.stress > 0)].sort_values(
        ["stress", "n", "name"], ascending=[False, False, True]
    )
    chosen = good.iloc[0]["name"] if len(good) else None
    if chosen:
        masks["selected"] = z.index.isin(test[chosen])
    print("Passing", len(good), "of", len(df), "selected", chosen)
    print(good.head())
    for tag, m in list(masks.items()):
        cohort = z.race_id.isin(z.loc[m, "race_id"])
        for k in [
            "d_p",
            "market",
            "plain",
            "normal",
            "joint_win",
            "conditional",
            "delta",
        ]:
            add(tag + "_same_" + k, cohort & ~z.isfav, k)
        masks[tag + "_favorite"] = cohort & z.isfav
    marks = pd.DataFrame(masks)
    assert marks.groupby(z.race_id).sum().max().max() == 1
    print(
        marks[z.fresh][[k for k in masks if "_" not in k]]
        .groupby(z.source)
        .sum()
        .to_string()
    )
    pd.concat([z[key], marks], axis=1).to_parquet(OUT / "flags.parquet", index=False)
    save(
        "selection",
        [
            Path(__file__),
            OUT / "choice.json",
            OUT / "training.csv",
            OUT / "flags.parquet",
        ],
        chosen=chosen,
        passed=len(good),
    )


if __name__ == "__main__":
    main()
