"""Only forecast-time columns may enter the rule library."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = "DEFGHAIJ"
ROOT = Path("artifacts/jrdb-morning-dataset")
SRC = ROOT / "odds-offset-20261211-v1"
OUT = ROOT / "odds-stability-20261211-v1"
SPLIT = "2024-01-01"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    data = SRC / "scored.parquet"
    assert (
        sha(data) == json.loads((SRC / "results.json").read_text())["hashes"][data.name]
    )
    f = pd.read_parquet(data)
    assert not f.duplicated(["race_date", "race_id", "horse_id", "horse_number"]).any()
    assert f.groupby("race_id")[["source", "decision"]].nunique().eq(1).all().all()
    assert f.slot.eq("t15").all() and len(f) == 60205
    cols = [
        "race_date",
        "race_id",
        "horse_id",
        "horse_number",
        "source",
        "decision",
        "low",
        "market",
        "market_rank",
    ]

    def matrix(suffix):
        return f[[a + "_" + suffix for a in ARMS]].to_numpy()

    p, r, e, g = map(matrix, ("win", "rank", "ev", "gap"))
    current = (r <= 3) & (g >= 3) & (e > 1.20)
    high = current & (e > 2)
    assert np.array_equal(high, matrix("high")) and np.array_equal(
        current, matrix("current")
    )
    group = f[cols].copy()
    rank_ok = (r <= 3) & (g >= 3)
    for name, values in dict(
        mean=p.mean(1),
        sd=p.std(1),
        cv=p.std(1) / p.mean(1),
        spread=np.ptp(p, axis=1),
        pmin=p.min(1),
        pmax=p.max(1),
        rank_mean=r.mean(1),
        rank_span=np.ptp(r, axis=1),
        rank_sd=r.std(1),
        rank_max=r.max(1),
        rank_min=r.min(1),
        gap_min=g.min(1),
        gap_mean=g.mean(1),
        ev_min=e.min(1),
        ev_mean=e.mean(1),
        ev_max=e.max(1),
        ev_votes=(e > 2).sum(1),
        top_votes=(r <= 3).sum(1),
        rank_votes=rank_ok.sum(1),
        current_votes=current.sum(1),
        high_votes=high.sum(1),
        extreme_votes=(high & (g >= 5)).sum(1),
        low_votes=high[:, :4].sum(1),
        upper_votes=high[:, 4:].sum(1),
        tilt=p[:, 4:].mean(1) / p[:, :4].mean(1) - 1,
        D=high[:, 0],
        d_ev=e[:, 0],
        d_rank=r[:, 0],
        d_gap=g[:, 0],
        d_p=p[:, 0],
        D_current=current[:, 0],
    ).items():
        group[name] = values
    group["which"] = [
        "".join(a for a, b in zip(ARMS, row, strict=True) if b) for row in high
    ]
    group["D_race"] = group.race_id.isin(group.loc[group.D, "race_id"])
    # Mutually exclusive pools. Relax the EV and rank screens separately.
    group["pool"] = np.select(
        [
            group.D,
            high.any(1),
            current.any(1),
            ((r <= 5) & (g >= 3) & (e > 2)).any(1),
            ((r <= 3) & (g >= 1) & (e > 2)).any(1),
        ],
        ["D", "strict", "value", "rank", "gap"],
        default="other",
    )
    return group, f[["paid", "win", "refund", "top2", "top3"]]


def library(z):
    # Every entry is disjoint from D. Only use simple gates with an explicit interpretation.
    gates = {
        "all": z.d_p.ge(0),
        "cv_le_08": z.cv <= 0.08,
        "cv_gt_08": z.cv > 0.08,
        "sd_le_1pp": z.sd <= 0.01,
        "sd_gt_1pp": z.sd > 0.01,
        "spread_le_3pp": z.spread <= 0.03,
        "spread_gt_3pp": z.spread > 0.03,
        "rank_same": z.rank_span == 0,
        "rank_span_le1": z.rank_span <= 1,
        "rank_span_ge2": z.rank_span >= 2,
        "tilt_low": z.tilt < -0.05,
        "tilt_flat": z.tilt.abs() <= 0.05,
        "tilt_up": z.tilt > 0.05,
        "mean_p_ge10": z["mean"] >= 0.10,
        "min_p_ge10": z.pmin >= 0.10,
        "ev_mean_gt2": z.ev_mean > 2,
        "ev_min_gt15": z.ev_min > 1.5,
        "ev_votes_ge4": z.ev_votes >= 4,
        "current_ge4": z.current_votes >= 4,
        "current_8": z.current_votes == 8,
        "rank_votes_8": z.rank_votes == 8,
        "all_top3": z.top_votes == 8,
        "gap_min_ge3": z.gap_min >= 3,
        "gap_mean_ge5": z.gap_mean >= 5,
        "D_current": z.D_current,
        "D_out": ~z.D_current,
        "new_race": ~z.D_race,
        "odds_le15": z.low <= 15,
        "odds_gt15": z.low > 15,
    }
    pools = {k: z.pool.eq(k) for k in ("strict", "value", "rank", "gap")}
    # Strict-only diagnostics and broader stability tests
    specific = {
        "strict": {
            "single": z.high_votes == 1,
            "multi": z.high_votes >= 2,
            "at_least4": z.high_votes >= 4,
            "at_least6": z.high_votes >= 6,
            "lower_only": z.upper_votes == 0,
            "upper_only": z.low_votes == 0,
            "both_halves": (z.upper_votes > 0) & (z.low_votes > 0),
            "extreme": z.extreme_votes > 0,
            "D_low_EV": (z.d_rank <= 3) & (z.d_gap >= 3),
            "D_rank_out": z.d_rank > 3,
            "D_gap_out": (z.d_rank <= 3) & (z.d_gap < 3),
        },
        "value": {
            "all_top3_gap5": (z.rank_max <= 3) & (z.gap_min >= 5),
            "all_top3_lowcv": (z.rank_max <= 3) & (z.cv <= 0.08),
            "current8_lowcv": (z.current_votes == 8) & (z.cv <= 0.08),
            "current8_highcv": (z.current_votes == 8) & (z.cv > 0.08),
            "evmean_le15": z.ev_mean <= 1.5,
            "evmean_gt15": z.ev_mean > 1.5,
            "evmean_12_15_current8": z.ev_mean.between(1.2, 1.5)
            & (z.current_votes == 8),
        },
        "rank": {
            "rank_max5": z.rank_max <= 5,
            "rank_max5_gap3": (z.rank_max <= 5) & (z.gap_min >= 3),
            "rank_max5_evmin2": (z.rank_max <= 5) & (z.ev_min > 2),
            "ev_min_gt2": z.ev_min > 2,
        },
        "gap": {
            "ev_min_gt2": z.ev_min > 2,
            "ev_min_gt2_top3": (z.ev_min > 2) & (z.rank_max <= 3),
        },
    }
    for pool, base in pools.items():
        for name, mask in (gates | specific[pool]).items():
            yield pool + "." + name, base & mask


if __name__ == "__main__":
    z, outcomes = prepare()
    early = (z.source == "JRDB") & (z.race_date < SPLIT)
    assert not (z.D & z.pool.isin(["strict", "value", "rank", "gap"])).any()
    selections = []
    summaries = []
    for name, mask in library(z):
        u = outcomes[early & mask]
        assert not (mask & z.D).any()
        summaries.append(
            dict(
                name=name,
                n=len(u),
                hits=int(u.win.sum()),
                net=int(u.paid.sum() - 100 * len(u)),
                stress=int(u.paid.sum() - 100 * len(u) - u.paid.max()) if len(u) else 0,
            )
        )
    for pool in ("strict", "value", "rank", "gap"):
        rows = [d for d in summaries if d["name"].startswith(pool + ".")]
        # One primary per pool. Always include the best eligible comparator, even if negative.
        n_min, hits_min = (12, 2) if pool == "strict" else (30, 3)
        eligible = [d for d in rows if d["n"] >= n_min and d["hits"] >= hits_min]
        if eligible:
            selections.append(
                max(eligible, key=lambda d: (d["stress"], d["net"], d["n"]))["name"]
            )
    OUT.mkdir(exist_ok=False)
    (OUT / "selection.json").write_text(
        json.dumps(
            dict(
                rules_sha=sha(Path(__file__)),
                source_sha=sha(SRC / "scored.parquet"),
                split=SPLIT,
                arms=ARMS,
                plan="JRDB through 2023 only. Choose by net after zeroing the best win, then net then n. Strict n>=12 hits>=2, other pools n>=30 hits>=3. Report all 4 including negative controls, check >100 in each period and robustness. Others descriptive only. JRA separately.",
                early=summaries,
                selected=selections,
            ),
            indent=2,
        )
    )
    print(len(summaries), [r for r in summaries if r["name"] in selections])
