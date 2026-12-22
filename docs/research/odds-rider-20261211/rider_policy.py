"""Lock the decision before later-period settlement; retain the two existing ticket ledgers."""

from pathlib import Path

import pandas as pd
from rider_inputs import KEY, OUT, PREV, check, save


def maskset(z):
    pair = z.dtop | z.fav

    def lead(arm):
        return (z.dtop & z[arm + "_D"].gt(z[arm + "_M"])) | (
            z.fav & z[arm + "_D"].le(z[arm + "_M"])
        )

    def pick(col):
        return pair & z[col].where(pair).groupby(z.race_id).rank(
            method="first", ascending=False
        ).eq(1)

    def gate(arm):
        a = z[arm + "_D"]
        b = z[arm + "_M"]
        return (
            lead(arm)
            & (a + b).ge(0.40)
            & (a - b).abs().ge(0.04)
            & (z["prob_" + arm] * z.low).ge(0.80)
        )

    masks = dict(
        D=z.dtop,
        M=z.fav,
        always=z.chosen,
        base=lead("base"),
        odds=lead("odds"),
        personal=pick("p_full"),
        personal_base=pick("p_base"),
        mix=pick("p_mix"),
        price=pick("ev"),
        main=gate("full"),
        main_base=gate("base"),
        main_odds=gate("odds"),
    )
    for label in ["310", "389"]:
        b = z["old" + label]
        exists = b.groupby(z.race_id).transform("any")
        masks["old" + label] = b
        for k in [
            "always",
            "D",
            "M",
            "main",
            "main_base",
            "main_odds",
            "personal",
            "price",
        ]:
            masks[k + "on" + label] = masks[k] & exists
        masks["extra" + label] = masks["main"] & ~exists
        masks["extend" + label] = b | masks["extra" + label]
        main = masks["main"]
        switch = main.groupby(z.race_id).transform("any")
        masks["replace" + label] = (b & ~switch) | (main & exists)
        # Use the previous alternative when the leaders are not separable.
        masks["union" + label] = (b & ~switch) | main
        masks["filter" + label] = b & (~z.fav | z.chosen)
        masks["guard" + label] = b & ~(pair & ~z.chosen & z.margin.ge(0.04))
    return masks


def variants(z):
    pair = z.dtop | z.fav
    factors = dict(
        all=pair,
        secure=z.cold_full.le(0.30) & ~z.trap,
        rider=z.push.ge(0),
        positive=z.lift.ge(0),
        steady=z.start_delay.lt(25) & z.gap_sd.le(0.35),
        style=z.flexible | (~z.need & z.trouble_full.lt(0.15)),
    )
    for score, m in dict(
        chance=z.chosen,
        value=pair
        & z.ev.groupby(z.race_id).rank(ascending=False, method="first").eq(1),
    ).items():
        for confidence in [0.35, 0.45, 0.55]:
            for margin in [0.0, 0.03, 0.06]:
                for price in [0.0, 0.8, 0.95]:
                    b = (
                        m
                        & z.confidence.ge(confidence)
                        & z.margin.ge(margin)
                        & z.ev.ge(price)
                    )
                    for tag, f in factors.items():
                        yield f"{score}-{confidence}-{margin}-{price}-{tag}", b & f


def conditions(z, rows):
    masks = maskset(z)
    for name, code in rows.items():
        if not code:
            continue
        selected = next(v for k, v in variants(z) if k == code)
        masks[name] = selected
        for label in ["310", "389"]:
            b = z["old" + label]
            extra = selected & ~b.groupby(z.race_id).transform("any")
            masks[name + "extra" + label] = extra
            masks[name + "extend" + label] = b | extra
    return masks


def main():
    check(OUT / "trust.json")
    z = pd.read_parquet(OUT / "trust.parquet")
    a = z.source.eq("JRDB") & z.year.le(2023)
    truth = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    dev = (
        z.loc[a, KEY]
        .assign(ix=z.index[a])
        .merge(truth, on=KEY, validate="1:1")
        .set_index("ix")
    )
    assert len(dev) == a.sum()
    old = z.old389.groupby(z.race_id).transform("any")
    results = []
    for k, m in variants(z):
        for tag, eligible in dict(direct=m, increment=m & ~old).items():
            v = dev.loc[eligible.loc[dev.index]]
            net = int(v.paid.sum() - len(v) * 100)
            results.append(
                dict(
                    pool=tag,
                    rule=k,
                    n=len(v),
                    hits=int(v.win.sum()),
                    net=net,
                    roi=v.paid.mean(),
                    stress=net - int(v.paid.max() if len(v) else 0),
                    pre23=int((v[v.race_date.lt("2023")].paid - 100).sum()),
                    y23=int((v[v.race_date.ge("2023")].paid - 100).sum()),
                )
            )
    d = pd.DataFrame(results)
    choices = {}
    for tag in ["direct", "increment"]:
        allowed = d[
            d.pool.eq(tag)
            & d.n.ge(40)
            & d.hits.ge(5)
            & d.stress.gt(0)
            & d.pre23.gt(0)
            & d.y23.gt(0)
        ].sort_values(["stress", "n", "rule"], ascending=[False, False, True])
        choices[tag] = allowed.iloc[0].rule if len(allowed) else None
        print(tag, len(allowed), choices[tag], flush=True)
    masks = conditions(z, choices)
    flags = pd.DataFrame(masks)
    assert flags.groupby(z.race_id).sum().max().max() <= 1
    d.to_csv(OUT / "development.csv", index=False)
    pd.concat([z[KEY], flags], axis=1).to_parquet(OUT / "flags.parquet", index=False)
    save(
        "selection",
        [
            Path(__file__),
            OUT / "trust.json",
            OUT / "development.csv",
            OUT / "flags.parquet",
        ],
        choices=choices,
    )


if __name__ == "__main__":
    main()
