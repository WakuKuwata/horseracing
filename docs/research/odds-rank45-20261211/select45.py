"""Construct race-level features and select extensions using only JRDB through 2023."""

import json
from pathlib import Path

import pandas as pd
import rules

OUT = rules.ROOT / "odds-rank45-20261211-v1"
SRC = rules.OUT / "horses.parquet"
SPLIT = rules.SPLIT
ARMS = rules.ARMS
sha = rules.sha


def read(p):
    return json.loads(p.read_text())


def write(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def features():
    assert sha(SRC) == read(rules.OUT / "results.json")["evidence"][SRC.name]
    f = pd.read_parquet(SRC)
    assert (
        len(f) == 60205
        and not f.duplicated(["race_date", "race_id", "horse_number"]).any()
    )
    assert (
        f.groupby("race_id")[["race_date", "decision", "source"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert f.groupby("race_id").size().min() >= 5
    assert f.D.equals(f.d_rank.le(3) & f.d_gap.ge(3) & f.d_ev.gt(2))
    # Positions are order statistics, including ties. All horses as known at decision time.
    cols = [
        "source",
        "race_date",
        "race_id",
        "horse_id",
        "horse_number",
        "decision",
        "low",
        "d_rank",
        "d_p",
        "d_gap",
        "d_ev",
        "market_rank",
        "D",
        "D_race",
        "mean",
        "ev_mean",
        "cv",
        "rank_span",
    ]
    z = f[cols].copy()
    for label, prob in [("d", "d_p"), ("avg", "mean")]:
        ordered = f.sort_values(
            ["race_id", prob, "horse_number"], ascending=[True, False, True]
        )
        top = ordered.groupby("race_id", sort=False).head(5).copy()
        top["position"] = top.groupby("race_id").cumcount() + 1
        mat = top.pivot(index="race_id", columns="position", values=prob)
        for pos in [1, 3, 5]:
            z[label + str(pos)] = z.race_id.map(mat[pos])
        z[label + "_distance"] = z[label + "3"] - z[prob]
        z[label + "_ratio"] = z[prob] / z[label + "3"]
        z[label + "_width"] = z[label + "1"] - z[label + "5"]
        z[label + "_balance"] = z[label + "5"] / z[label + "1"]
        z[label + "_top_cv"] = z.race_id.map(mat.std(axis=1, ddof=0) / mat.mean(axis=1))
    ranks = f[[a + "_rank" for a in ARMS]].to_numpy()
    z["votes5"] = (ranks <= 5).sum(axis=1)
    z["votes45"] = ((ranks >= 4) & (ranks <= 5)).sum(axis=1)
    z["same_side"] = (ranks >= 4).all(axis=1)
    z["base45"] = z.d_rank.isin([4, 5]) & z.d_gap.ge(3)
    z["old173"] = f["rank.ev_mean_gt2"]
    assert (z.loc[z.base45, "d_distance"] >= 0).all()
    return z, f[["paid", "win", "refund"]]


def gates(z):
    # A vote for proximity, a vote for race balance and a vote for stability.
    signals = dict(
        pp2=z.d_distance <= 0.02,
        ratio80=z.d_ratio >= 0.8,
        width15=z.d_width <= 0.15,
        balance40=z.d_balance >= 0.40,
        cv10=z.cv <= 0.10,
        votes6=z.votes5 >= 6,
        pp1=z.d_distance <= 0.01,
        pp3=z.d_distance <= 0.03,
        ratio70=z.d_ratio >= 0.7,
        width10=z.d_width <= 0.1,
        width20=z.d_width <= 0.2,
        topcv35=z.d_top_cv <= 0.35,
        span1=z.rank_span <= 1,
        cv08=z.cv <= 0.08,
        votes8=z.votes5 == 8,
        all_below3=z.same_side,
        avg_close=z.avg_distance.between(0, 0.02),
        avg_compact=z.avg_width <= 0.15,
    )
    yield "all", z.base45
    for k, v in signals.items():
        yield k, v
    for near in ("pp2", "ratio80", "avg_close"):
        for tight in ("width15", "balance40", "avg_compact"):
            for stable in ("cv10", "votes6", "span1"):
                total = sum(signals[k].astype(int) for k in (near, tight, stable))
                for q in (2, 3):
                    yield f"{near}_{tight}_{stable}_{q}", total >= q


def masks(z):
    for family, gate in [
        ("D200", z.d_ev > 2),
        ("M200", z.ev_mean > 2),
        ("D120", z.d_ev > 1.2),
    ]:
        for name, m in gates(z):
            yield family + "." + name, z.base45 & gate & m


def select(z, y):
    early = (z.source == "JRDB") & (z.race_date < SPLIT)
    records = {}
    selected = {}
    for name, flag in masks(z):
        assert not (flag & z.D).any()
        t = y.loc[early & flag]
        net = int(t.paid.sum() - 100 * len(t))
        records[name] = dict(
            n=len(t),
            hits=int(t.win.sum()),
            net=net,
            stress=net - int(t.paid.max()) if len(t) else 0,
        )
    for family in ("D200", "M200", "D120"):
        eligible = [
            k
            for k, d in records.items()
            if k.startswith(family + ".")
            and k.endswith(("_2", "_3"))
            and d["n"] >= 20
            and d["hits"] >= 2
        ]
        selected[family] = (
            max(
                eligible,
                key=lambda k: tuple(records[k][c] for c in ("stress", "net", "n")),
            )
            if eligible
            else None
        )
    return records, selected


if __name__ == "__main__":
    z, y = features()
    records, selected = select(z, y)
    OUT.mkdir(exist_ok=False)
    write(
        OUT / "selection.json",
        dict(
            source=sha(SRC),
            script=sha(Path(__file__)),
            split=SPLIT,
            plan="All D 4-5, market gap >=3, never D high. D200 primary, mean200 and D120 separate. Report fixed rule pp2_width15_cv10_2 and all baselines. Within each family choose one composite on JRDB before 2024 by net after zeroing largest payout (min 20 bets, 2 hits), then net, then n, then library order. Compare later, annual, JRA separately and new races only. No pooled ROI. Other patterns descriptive only.",
            selected=selected,
            early=records,
        ),
    )
    print(len(records), selected)
    for f, k in selected.items():
        print(
            f, records[f + ".all"], records[f + ".pp2_width15_cv10_2"], records.get(k)
        )
