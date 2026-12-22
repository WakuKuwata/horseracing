"""Preserve D's high picks, rank and price all extensions at decision time only."""

from pathlib import Path

import pandas as pd
import select45 as prev

OUT = prev.OUT.with_name("odds-top3-20261211-v1")
FAMILIES = ("mid", "low", "near_market")
SPLIT = prev.SPLIT


def features():
    z, y = prev.features()
    raw = pd.read_parquet(prev.SRC)
    assert z["race_id"].equals(raw.race_id)
    r = raw[[a + "_rank" for a in prev.ARMS]].to_numpy()
    z["top3_count"] = (r <= 3).sum(axis=1)
    z["same_count"] = (r == z.d_rank.to_numpy()[:, None]).sum(axis=1)
    z["mid_count"] = (
        (raw[[a + "_ev" for a in prev.ARMS]].to_numpy() > 1.5)
        & (raw[[a + "_ev" for a in prev.ARMS]].to_numpy() <= 2)
    ).sum(axis=1)
    for label, prob in [("d", "d_p"), ("avg", "mean")]:
        t = z.sort_values(
            ["race_id", prob, "horse_number"], ascending=[True, False, True]
        )
        top = t.groupby("race_id", sort=False).head(5).copy()
        top["place"] = top.groupby("race_id").cumcount() + 1
        mat = top.pivot(index="race_id", columns="place", values=prob)
        z[label + "_lead"] = z[label + "1"] - z[prob]
        z[label + "_fourth"] = z[prob] - z.race_id.map(mat[4])
        z[label + "_three_width"] = z[label + "1"] - z[label + "3"]
        if label == "d":
            z["d_next"] = t[prob] - t.groupby("race_id")[prob].shift(-1)
    assert (z.loc[z.d_rank <= 3, "d_next"] >= 0).all()
    z["avg_rank"] = z.groupby("race_id")["mean"].rank(method="min", ascending=False)
    z["mean_display"] = z["mean"] * z.low
    return z, y


def bands(z):
    top = z.d_rank <= 3
    mid = (z.d_ev > 1.5) & (z.d_ev <= 2)
    return {
        "mid": top & mid & (z.d_gap >= 3),
        "low": top & (z.d_ev > 1.2) & (z.d_ev <= 1.5) & (z.d_gap >= 3),
        "near_market": top & mid & (z.d_gap < 3),
    }


def gates(z):
    near = z.avg_distance.between(0, 0.02)
    tight = z.avg_width <= 0.15
    stable = z.cv <= 0.10
    previous = near & tight & stable
    prev_cv = z.d_top_cv <= 0.35
    # Fixed transfers plus rank-specific hypotheses.
    fixed = dict(
        all=z.d_rank.ge(1),
        transfer35=previous,
        transfer108=prev_cv,
        transfer_union=previous | prev_cv,
        abs3=z.avg_distance.abs().le(0.02) & tight & stable,
        rank1=z.d_rank.eq(1),
        rank2=z.d_rank.eq(2),
        rank3=z.d_rank.eq(3),
        gap5=z.d_gap.ge(5),
        all_mid=z.mid_count.eq(8),
        mean_high=z.ev_mean.gt(2),
        all_top3=z.top3_count.eq(8),
        cv08=z.cv.le(0.08),
        same_rank=z.rank_span.eq(0),
        topcv35=prev_cv,
        avgwidth15=tight,
        cv10=stable,
    )
    for k, m in fixed.items():
        yield "fixed." + k, m
    gaps = dict(
        lead5=z.avg_lead <= 0.05,
        lead10=z.avg_lead <= 0.10,
        near3=z.avg_distance.abs() <= 0.02,
        clear4=z.avg_fourth >= 0.02,
        next2=z.d_next >= 0.02,
        close_next=z.d_next <= 0.02,
    )
    races = dict(
        cv35=prev_cv,
        width15=tight,
        top3close=z.avg_three_width <= 0.08,
        spread=z.d_top_cv > 0.35,
    )
    stability = dict(
        cv08=z.cv <= 0.08,
        cv10=stable,
        rank1=z.rank_span <= 1,
        unanimous=z.top3_count.eq(8),
    )
    for k, m in gaps.items():
        yield "margin." + k, m
    for a, g in gaps.items():
        for b, c in races.items():
            for d, s in stability.items():
                yield "combo." + a + "_" + b + "_" + d, g & c & s


def library(z):
    for band, base in bands(z).items():
        for name, flag in gates(z):
            yield band + "." + name, base & flag


def select(z, y):
    early = (z.source == "JRDB") & (z.race_date < SPLIT)
    records = {}
    choices = {}
    for k, m in library(z):
        assert not (m & z.D).any()
        t = y[m & early]
        net = int(t.paid.sum() - len(t) * 100)
        records[k] = dict(
            n=len(t),
            hits=int(t.win.sum()),
            net=net,
            stress=net - int(t.paid.max()) if len(t) else 0,
        )
    for band in FAMILIES:
        eligible = [
            k
            for k, d in records.items()
            if k.startswith(band + ".combo.") and d["n"] >= 20 and d["hits"] >= 2
        ]
        choices[band] = (
            max(
                eligible,
                key=lambda k: tuple(records[k][v] for v in ("stress", "net", "n")),
            )
            if eligible
            else None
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
            features_sha=prev.sha(Path(prev.__file__)),
            code_sha=prev.sha(Path(__file__)),
            split=SPLIT,
            choices=choices,
            early=records,
            plan="D ranks 1-3. Primary D EV (150%,200%], popularity gap>=3. Controls D (120%,150%] same gap; (150%,200%] gap<3. Keep D high fixed, no overlap. Transfer previous 35 and 108 rules. Choose one composite per band using JRDB through 2023 (n>=20,hits>=2, best net with largest payout zero, then net, n, order), freeze for later. Output annual and new-only, separate JRA. Other gates exploratory.",
        ),
    )
    print(len(records), choices)
    for k in choices.values():
        print(k, records.get(k))
