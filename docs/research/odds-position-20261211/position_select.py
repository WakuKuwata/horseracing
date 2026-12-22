"""Freeze early-only choices. Later-period win and payment columns are absent here."""

from pathlib import Path

import numpy as np
import pandas as pd
from position_panel import HORSES, NAMES, OUT, check, f, write


def matrix(z, k):
    return z[[k + str(i) for i in range(5)]].to_numpy(dtype=float, copy=True)


def panel():
    check(OUT / "fits.json")
    odds = pd.read_parquet(
        HORSES,
        columns=f.key
        + "source decision low d_p d_ev d_rank market market_rank cv".split(),
    )
    ex = pd.read_csv(OUT / "exclusions.csv", dtype={"race_id": str})
    z = odds.merge(
        pd.read_parquet(OUT / "predictions.parquet"), on=f.key, validate="1:1"
    )
    z = z.merge(ex[["race_id", "unused", "class_name"]], on="race_id", validate="m:1")
    assert len(z) == 60205 and np.allclose(z.low * z.d_p, z.d_ev, atol=1e-5)
    assert (z.known.isna() | z.known.le(pd.to_datetime(z.race_date))).all()
    z["year"] = z.race_date.str[:4].astype(int)
    z["eligible"] = z.role_runs.gt(0)
    z["new"] = z.unused & z.eligible
    z["short"] = z.distance.le(1400)
    z["maiden"] = z.class_name.eq("未勝利")
    z["mid"] = z.d_rank.between(4, 7)
    z["top"] = z.d_rank.le(3)
    z["over"] = ~z.short
    n = matrix(z, "count")
    assert np.array_equal(z.role_runs, n.sum(1))
    pr = matrix(z, "pos")
    old = matrix(z, "personal")
    # A field of 5 has no midfield slot in this coding.
    for a in [pr, old]:
        a[z.field_size.eq(5).to_numpy(), 3] = 0
        a /= a.sum(axis=1, keepdims=True)
    for key, a in [("pos", pr), ("personal", old)]:
        for i in range(5):
            z[key + str(i)] = a[:, i]
    w = matrix(z, "win")
    h = matrix(z, "drain")
    idx = np.arange(len(z))
    most = pr.argmax(1)
    best = np.where(pr > 0, w, -1).argmax(1)
    seen = (n > 0) & (pr > 0)
    supported = np.where(seen, w, -1).argmax(1)
    z["likely"] = most
    z["best"] = best
    z["supported"] = np.where(seen.any(1), supported, -1)
    z["breadth"] = seen.sum(1)
    z["tested"] = n[idx, best] > 0
    z["repeat"] = n[idx, most] > 0
    z["p_best"] = pr[idx, best]
    z["p_likely"] = pr[idx, most]
    z["p_supported"] = np.where(seen.any(1), pr[idx, supported], 0)
    z["w_best"] = w[idx, best]
    z["w_likely"] = w[idx, most]
    z["optimal"] = z.best.eq(z.likely)
    z["evidence"] = z.supported.eq(z.likely)
    z["near_peak"] = ((w >= w[idx, best, None] * 0.90) * pr).sum(1)
    z["coverage"] = (pr * seen).sum(1)
    z["drain"] = (pr * h).sum(1)
    z["cost_best"] = h[idx, best]
    z["adv"] = ((pr - old) * w).sum(1)
    z["wear_change"] = ((pr - old) * h).sum(1)
    z["front_chance"] = pr[:, :2].sum(1)
    z["lead_chance"] = pr[:, 0]
    z["room"] = z.front_chance.ge(0.30) & z.rival_fast.le(3)
    z["reserve"] = z.drain.le(0.15)
    z["raw_mix"] = (pr * w).sum(1)
    z["basic_mix"] = (pr * matrix(z, "basic")).sum(1)
    z["direct_raw"] = z.direct
    for name, col in [
        ("mix", "raw_mix"),
        ("basic_mix", "basic_mix"),
        ("direct", "direct_raw"),
    ]:
        z[name] = z[col] / z[col].groupby(z.race_id).transform("sum")
    z["benefit"] = z.mix - z.direct
    z["better"] = z.mix.gt(z.d_p)
    z["value"] = z.low * z.mix
    z["fit"] = z.evidence & z.reserve
    z["front_like"] = z.likely.le(1)
    z["pursuit"] = z.likely.ge(2)
    return z


def prices(z):
    return dict(
        broad=z.low.between(3, 20),
        discount=z.d_ev.between(0.5, 1),
        middle=z.d_ev.between(0.8, 1.5),
        model=z.value.ge(0.90) & z.low.le(30),
    )


def angles(z):
    return dict(
        peak=z.near_peak.ge(0.45),
        known=z.evidence,
        shift=z.adv.ge(0.002),
        rise=z.benefit.ge(0.005),
        rated=z.better,
        likely=z.p_supported.ge(0.3),
        exact=z.optimal,
        history=z.coverage.ge(0.75),
    )


def conditions(z):
    return dict(
        fresh=z.reserve,
        avoid=z.wear_change.le(0),
        quiet=z.clash.lt(0.30),
        pressure=z.clash.ge(0.30),
        few=z.rival_fast.le(3),
        slowclose=z.pursuit & z.reserve,
        lead=z.front_like,
        all=z.low.gt(0),
    )


def families(z):
    return dict(upper=z.top, mid=z.mid, first7=z.d_rank.le(7), all=z.d_rank.gt(0))


def order(z, by="value"):
    return z.sort_values(
        [by, "d_rank", "horse_number"], ascending=[False, True, True]
    ).index


def pick(z, m, by="value"):
    i = order(z[m], by)
    return z.loc[i, "race_id"].drop_duplicates().index


def grid(z):
    tests = {}
    idx = order(z[z.new])
    ids = z.race_id
    cs = conditions(z)
    for fam, g in families(z).items():
        for a, x in prices(z).items():
            for b, y in angles(z).items():
                rows = idx[(g & x & y).to_numpy()[idx]]
                for d, h in cs.items():
                    i = rows[h.to_numpy()[rows]]
                    tests[".".join([fam, a, b, d])] = ids.loc[i].drop_duplicates().index
    return tests


def main():
    z = panel()
    flags = grid(z)
    early = z[z.source.eq("JRDB") & z.year.le(2023)]
    truth = pd.read_parquet(
        HORSES,
        columns=f.key + ["paid", "win"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    r = (
        early[f.key]
        .assign(row=early.index)
        .merge(truth, on=f.key, validate="1:1")
        .set_index("row")
    )
    assert len(r) == len(early)
    results = {}
    for k, i in flags.items():
        a = r.loc[i.intersection(r.index)]
        net = int(a.paid.sum() - len(a) * 100)
        mini = a.race_date.lt("2023")
        results[k] = dict(
            n=len(a),
            hits=int(a.win.sum()),
            net=net,
            stress=net - int(a.paid.max() if len(a) else 0),
            pre23=int((a.paid[mini] - 100).sum()),
            y23=int((a.paid[~mini] - 100).sum()),
        )
    choices = {}
    for family in families(z):
        options = [
            k
            for k, r in results.items()
            if k.startswith(family + ".")
            and r["n"] >= 20
            and r["hits"] >= 3
            and r["stress"] > 0
        ]
        key = max(
            options,
            key=lambda k: (results[k]["stress"], results[k]["net"], results[k]["n"]),
            default=None,
        )
        consistent = [
            k for k in options if min(results[k]["pre23"], results[k]["y23"]) > 0
        ]
        wide = max(
            consistent,
            key=lambda k: (results[k]["n"], results[k]["stress"]),
            default=None,
        )
        choices[family] = key
        choices[family + "_wide"] = wide
    print(choices)
    print(z[z.new].groupby(["source", "short"]).race_id.agg(["size", "nunique"]))
    assert not (OUT / "selection.json").exists()
    plan = [
        "Primary: D1-7 quote 3-20, most likely position = best previously observed position, expected slow-final risk <=15%. Also check 4-7.",
        "Secondary grid. Choose highest stressed net with >=20 bets, >=3 wins and positive stressed net using only JRDB through 2023. Wide: max n then stressed net if net positive both through 2022 and in 2023.",
        "At most one per race by mix times quote then D rank then number. No later selection. All earlier studies have used these dates.",
    ]
    write(
        "selection.json",
        [Path(__file__), OUT / "fits.json", OUT / "exclusions.csv"],
        results=results,
        choices=choices,
        plan=plan,
        roles=NAMES,
    )


if __name__ == "__main__":
    main()
