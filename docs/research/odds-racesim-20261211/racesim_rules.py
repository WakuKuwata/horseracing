"""Rule selection uses only JRDB settlements through 2023."""

from pathlib import Path

import pandas as pd
from racesim_fit import KEY, OUT, PREV, check, store

OLD = OUT.with_name("odds-transfer-20261211-v1") / "choice.parquet"


def panel():
    check(OUT / "simulation.json")
    z = pd.read_parquet(OUT / "forecasts.parquet")
    u = pd.read_parquet(
        OLD, columns=KEY + ["risk", "delta", "change", "conditional"]
    ).rename(
        columns={k: "prior_" + k for k in ["risk", "delta", "change", "conditional"]}
    )
    z = z.merge(u, on=KEY, how="left", validate="1:1")
    z["basis"] = z.strict & z.fav_role_runs.gt(0)
    z["both"] = z.basis & z.dtop_role_runs.gt(0)
    z["price"] = z.low * (z.d_p + z.change)
    z["oldprice"] = z.low * (z.d_p + z.prior_change)
    z["shiftprice"] = z.low * (z.d_p + z.transfer * z.fav_loss)
    z["simprice"] = z.low * z.sim
    z["relief"] = z.fav_loss - z.dtop_loss
    z["forward"] = z.front.ge(0.30)
    z["bidgap"] = z.fav_wish_front - z.fav_front
    z["advantage"] = z.dtop_change - z.fav_change
    z["stable"] = z.n_bad.ge(100) & z.n_normal.ge(100)
    return z


def pick(z, mask, by="d_p"):
    if by == "market":
        return (
            z[mask]
            .sort_values(["low", "horse_number"])
            .drop_duplicates("race_id")
            .index
        )
    return (
        z[mask & z[by].notna()]
        .sort_values([by, "d_rank", "horse_number"], ascending=[False, True, True])
        .drop_duplicates("race_id")
        .index
    )


def fixed(z):
    p = z.basis & ~z.fav & z.role_runs.gt(0)
    fair = z.d_ev.between(0.5, 1)
    signal = z.fav_loss.ge(0.15)
    uplift = z.transfer.ge(0.005) & z.stable
    choices = {}

    def add(name, m, by="d_p"):
        choices[name] = pick(z, m, by)

    add("primary", p & fair & signal & uplift, "shiftprice")
    add(
        "original",
        p & fair & z.prior_risk.ge(0.15) & z.prior_delta.ge(0.005),
        "oldprice",
    )
    add(
        "original_wide",
        ~z.fav
        & z.different
        & z.role_runs.gt(0)
        & fair
        & z.prior_risk.ge(0.15)
        & z.prior_delta.ge(0.005),
        "oldprice",
    )
    add("joint_gate", p & fair & signal & uplift, "d_ev")
    add(
        "confirm",
        p & fair & signal & uplift & z.prior_delta.ge(0.005) & z.prior_risk.ge(0.15),
        "oldprice",
    )
    add("no_shift", p & fair & signal, "d_ev")
    add("no_risk", p & fair & uplift, "shiftprice")
    add("no_both", p & fair, "d_ev")
    add("relative", p & fair & signal & z.change.ge(0.002), "price")
    add("lead", p & signal & z.front.ge(0.3), "sim")
    add("wait", p & z.fav_spent.ge(0.025) & z.front.lt(0.3) & z.fatigue.le(0.15), "sim")
    add("front_loss", p & z.fav_displaced.ge(0.1) & z.change.gt(0), "sim")
    add("Dprotected", p & z.dtop & z.relief.ge(0.1))
    add("Dgain", p & z.dtop & z.advantage.ge(0.005))
    add("other", p & ~z.dtop & signal & uplift, "if_bad")
    for k, m in dict(
        strict=z.strict,
        both=z.both,
        agree=~z.different & z.ties.eq(1),
        tie=z.ties.gt(1),
        broad=z.different,
        all=z.d_rank.gt(0),
    ).items():
        for name, by in dict(
            D="d_p", market="market", sim="sim", free="free", mix="mix"
        ).items():
            add(k + "_" + name, m, by)
    return choices


def grid(z):
    # Each cell has exactly one candidate per race, or abstains.
    p = z.basis & ~z.fav & z.role_runs.gt(0)
    ranking = ["shiftprice", "if_bad"]
    families = dict(
        any=p,
        upper=p & z.d_rank.le(3),
        middle=p & z.d_rank.between(4, 7),
        third=p & ~z.dtop,
    )
    prices = dict(
        fair=z.d_ev.between(0.5, 1),
        wide=z.low.between(3, 20),
        mid=z.d_ev.between(0.8, 1.5),
        over=z.d_ev.ge(1) & z.low.le(30),
    )
    risks = dict(
        loss=z.fav_loss.ge(0.15),
        spent=z.fav_spent.ge(0.025),
        miss=z.fav_displaced.ge(0.08),
        crowd=z.crowded.ge(0.4),
        relative=z.relief.ge(0.05),
    )
    gains = dict(
        move=z.transfer.ge(0.005) & z.stable,
        positive=z.change.ge(0.002),
        both=z.stable & z.transfer.ge(0.005) & z.change.gt(0),
        safe=z.fatigue.le(0.15) & z.transfer.gt(0) & z.stable,
        prior=z.prior_delta.ge(0.005)
        & z.prior_risk.ge(0.15)
        & z.transfer.gt(0)
        & z.stable,
    )
    ids = z.race_id
    for by in ranking:
        ix = (
            z[p & z[by].notna() & z.stable]
            .sort_values([by, "d_rank", "horse_number"], ascending=[False, True, True])
            .index
        )
        for a, u in families.items():
            for b, v in prices.items():
                for c, w in risks.items():
                    sub = ix[(u & v & w).to_numpy()[ix]]
                    for d, g in gains.items():
                        i = sub[g.to_numpy()[sub]]
                        yield (
                            ".".join([a, b, c, d, by]),
                            ids.loc[i].drop_duplicates().index,
                        )


def main():
    z = panel()
    m = z.year.le(2023) & z.source.eq("JRDB")
    a = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    v = (
        z.loc[m, KEY]
        .assign(i=z.index[m])
        .merge(a, on=KEY, validate="1:1")
        .set_index("i")
    )
    assert len(v) == m.sum()
    choices = fixed(z)
    trials = {}
    d = []
    for k, ix in grid(z):
        trials[k] = ix
        g = v.loc[v.index.intersection(ix)]
        net = int(g.paid.sum() - 100 * len(g))
        stress = net - int(g.paid.max() if len(g) else 0)
        d.append(
            dict(
                rule=k,
                n=len(g),
                hits=int(g.win.sum()),
                net=net,
                roi=g.paid.mean(),
                stress=stress,
                pre23=int((g.loc[g.race_date.lt("2023"), "paid"] - 100).sum()),
                y23=int((g.loc[g.race_date.ge("2023"), "paid"] - 100).sum()),
            )
        )
    r = pd.DataFrame(d)
    r.to_csv(OUT / "development.csv", index=False)
    good = r[(r.n >= 40) & (r.hits >= 5) & (r.stress > 0) & (r.y23 > 0) & (r.pre23 > 0)]
    chosen = {}
    for name, cols in dict(selected=["stress", "n"], volume=["n", "stress"]).items():
        if len(good):
            k = (
                good.sort_values(cols + ["rule"], ascending=[False, False, True])
                .iloc[0]
                .rule
            )
            choices[name] = trials[k]
            chosen[name] = k
    print(len(good), chosen, flush=True)
    for k, i in list(choices.items()):
        if "_" in k and k.split("_")[0] in [
            "strict",
            "both",
            "agree",
            "tie",
            "all",
            "broad",
        ]:
            continue
        same = z.race_id.isin(z.loc[i, "race_id"])
        for tag, by in dict(
            market="market",
            D="d_p",
            sim="sim",
            free="free",
            mix="mix",
            second="market",
            peer="d_p",
            gate="oldprice",
        ).items():
            elig = same
            if tag in ["second", "peer", "gate"]:
                elig = same & ~z.fav
            if tag == "gate":
                elig = elig & z.role_runs.gt(0) & z.d_ev.between(0.5, 1)
            choices[k + "_ref_" + tag] = pick(z, elig, by)
    for k, ix in choices.items():
        assert z.loc[ix, "race_id"].is_unique
    flags = pd.DataFrame({k: z.index.isin(ix) for k, ix in choices.items()})
    pd.concat([z[KEY], flags], axis=1).to_parquet(OUT / "flags.parquet", index=False)
    store(
        "selection",
        [
            Path(__file__),
            OLD,
            OUT / "simulation.json",
            OUT / "development.csv",
            OUT / "flags.parquet",
        ],
        chosen=chosen,
        passing=len(good),
        trials=len(r),
    )


if __name__ == "__main__":
    main()
