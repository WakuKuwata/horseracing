"""Outcome-free race partition, runner gates, then JRDB-only early selection."""

from pathlib import Path

import numpy as np
import pandas as pd
import select_top3 as top

prev = top.prev
OUT = prev.OUT.with_name("odds-shape-20261211-v1")
SPLIT = top.SPLIT
NAMES = ("1強", "2強", "3強", "上位5頭混戦", "全体混戦")
ARMS = prev.ARMS


def classify(p, scale=1.0, concentration=0.6):
    n = p.count(axis=1)
    total = p[[1, 2, 3, 4, 5]].sum(axis=1)
    adjusted = (total - 5 / n) / (1 - 5 / n).where(n > 5)
    cat = np.select(
        [
            (p[1] >= 0.20) & (p[1] - p[2] >= 0.10 * scale),
            (p[2] >= 0.15) & (p[2] - p[3] >= 0.06 * scale),
            (p[3] >= 0.12) & (p[3] - p[4] >= 0.04 * scale),
            adjusted.ge(concentration),
        ],
        [1, 2, 3, 4],
        default=5,
    )
    return pd.Series(cat, index=p.index), adjusted


def features():
    z, y = top.features()
    f = pd.read_parquet(prev.SRC)
    assert f.race_id.equals(z.race_id)
    p = z.pivot(index="race_id", columns="avg_rank", values="mean")
    assert len(p) == 4066 and p.count(axis=1).min() >= 5
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-8)
    shape, concentration = classify(p)
    z["shape"] = z.race_id.map(shape)
    z["field_n"] = z.race_id.map(p.count(axis=1))
    z["mass5"] = z.race_id.map(p[[1, 2, 3, 4, 5]].sum(axis=1))
    z["concentration"] = z.race_id.map(concentration)
    z["market"] = f.market
    z["p_market_diff"] = z.d_p - z.market
    for pos in (2, 4):
        z[f"avg{pos}"] = z.race_id.map(p[pos])
    for label, params in {
        "loose": (0.9, 0.6),
        "strict": (1.1, 0.6),
        "c55": (1, 0.55),
        "c65": (1, 0.65),
    }.items():
        z[label] = z.race_id.map(classify(p, *params)[0])
    # Rank the entire field in every arm separately for race-level agreement.
    agree = []
    for a in ARMS:
        # Keep even equal scores as separate horses in the field-size correction.
        place = f.groupby("race_id")[a + "_win"].rank(method="first", ascending=False)
        t = f.assign(place=place).pivot(
            index="race_id", columns="place", values=a + "_win"
        )
        assert t.count(axis=1).eq(p.count(axis=1)).all()
        agree.append(z.race_id.map(classify(t)[0]).eq(z["shape"]))
    z["shape_votes"] = pd.concat(agree, axis=1).sum(axis=1)
    z["add"] = (z.d_rank <= 5) & (z.d_gap >= 3) & (z.d_ev > 1.2) & ~z.D
    return z, y


def gates(z):
    base = z["add"]
    upper = z.d_rank <= 3
    high = z.d_ev > 2
    low = z.d_ev <= 1.5
    prev54 = upper & low & (z.avg_fourth >= 0.02) & (z.d_top_cv > 0.35) & (z.cv <= 0.1)
    prev35 = (
        ~upper & z.avg_distance.between(0, 0.02) & (z.avg_width <= 0.15) & (z.cv <= 0.1)
    )
    prev108 = ~upper & (z.d_top_cv <= 0.35)
    prev26 = (
        upper
        & ~low
        & ~high
        & (z.d_next >= 0.02)
        & (z.avg_three_width <= 0.08)
        & (z.rank_span <= 1)
    )
    fixed = dict(
        all=base,
        prior54=prev54,
        prior35=prev35,
        prior108=prev108,
        prior26=prev26,
        prior_main=prev54 | prev35,
        prior_wide=prev54 | prev35 | prev108,
        full_prior=prev54 | prev35 | prev108 | prev26,
    )
    for name, flag in fixed.items():
        yield "fixed." + name, base & flag
    # Product of a small grid of distinct price/rank bands and decision-time gates.
    bands = dict(
        top_low=upper & low,
        top_mid=upper & ~low,
        back_low=~upper & low,
        back_mid=~upper & ~low & ~high,
        back_high=~upper & high,
        top=upper,
        back=~upper,
        all=base,
    )
    filters = dict(
        any=base,
        cv08=z.cv <= 0.08,
        cv10=z.cv <= 0.10,
        span1=z.rank_span <= 1,
        rank_stable=(z.cv <= 0.10) & (z.rank_span <= 1),
        shape6=z.shape_votes >= 6,
        shape6_cv=(z.shape_votes >= 6) & (z.cv <= 0.10),
        gap34=z.d_gap <= 4,
        gap5=z.d_gap >= 5,
        stable34=(z.d_gap <= 4) & (z.rank_span <= 1),
        stable5=(z.d_gap >= 5) & (z.rank_span <= 1),
        support=z.ev_mean >= z.d_ev,
        mean150=z.ev_mean > 1.5,
        front_clear=(z.avg_fourth >= 0.02) & (z.cv <= 0.10),
        near3=z.avg_distance.abs().le(0.02) & (z.cv <= 0.10),
        close5=(z.d_top_cv <= 0.35),
        separate5=(z.d_top_cv > 0.35) & (z.cv <= 0.10),
        previous=prev54 | prev35 | prev108,
        prior_main=prev54 | prev35,
    )
    for b, sub in bands.items():
        for key, gate in filters.items():
            yield b + "." + key, base & sub & gate


def select(z, y):
    early = z.source.eq("JRDB") & z.race_date.lt(SPLIT)
    records = {}
    choices = {}
    library = dict(gates(z))
    for k in range(6):
        subset = early if not k else early & z["shape"].eq(k)
        stats = {}
        for name, m in library.items():
            assert not (m & z.D).any()
            if name.startswith("fixed."):
                continue
            t = y[m & subset]
            net = int(t.paid.sum() - 100 * len(t))
            stats[name] = dict(
                n=len(t),
                hits=int(t.win.sum()),
                net=net,
                stress=net - int(t.paid.max()) if len(t) else 0,
            )
        eligible = [
            name for name, d in stats.items() if d["n"] >= 15 and d["hits"] >= 2
        ]
        best = (
            max(
                eligible,
                key=lambda n: (stats[n]["stress"], stats[n]["net"], stats[n]["n"]),
            )
            if eligible
            else None
        )
        records[str(k)] = stats
        choices[str(k)] = dict(
            best=best, positive=best if best and stats[best]["stress"] > 0 else None
        )
    return records, choices


if __name__ == "__main__":
    z, y = features()
    records, choices = select(z, y)
    OUT.mkdir(exist_ok=False)
    prev.write(
        OUT / "selection.json",
        dict(
            source_sha=prev.sha(prev.SRC),
            script_sha=prev.sha(Path(__file__)),
            dependencies={
                Path(f).name: prev.sha(Path(f)) for f in [prev.__file__, top.__file__]
            },
            split=SPLIT,
            plan="D high held. Add ranks 1-5, gap>=3, EV>1.2. Stratify by mean forecast, 10/6/4pt gaps & adjusted concentration 0.60. Select one rule per class using JRDB through 2023, min 15 tickets and 2 wins. Max net after zeroing best payout, then net, n, order. Primary positive stress only, else skip. Secondary best, no-shape controls, prior policies, all descriptive grid and boundary sensitivity. Separate JRA; no production edits.",
            choices=choices,
            early=records,
        ),
    )
    for k, v in choices.items():
        print(k, v, records[k].get(v["best"]))
