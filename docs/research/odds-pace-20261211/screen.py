"""Select gates only on the first period and keep all policy identifiers."""

from pathlib import Path

import forecast as f
import numpy as np
import pandas as pd

s, OUT = f.s, f.OUT
plan = [
    "JRDB through 2023 for screening, 2024+ for temporal evaluation. All JRA separate. All five years previously explored.",
    "Over 1400m only. Prior model 117 (retain original including D-race other horse); outside D and previous 372 races strict and relaxed. One horse per race after gate ordered by D rank.",
    "Primary transparent signal: expected front 3 in a slower race, or non-front late type in a faster race. Alternative: >=1pp top3 improvement with situational info.",
    "No change to D or the 8 models. Preselect one rule per family using >=15 tickets >=2 winners positive profit when best payout zeroed. Highest stressed profit, then net, then n.",
    "Report all trials, no selection from later races. Former 27 are reference only.",
]


def load():
    assert all(
        s.eh.sha(Path(k)) == v
        for k, v in s.eh.read(OUT / "fits.json")["hashes"].items()
    )
    z, y = s.load()
    z = z.merge(
        pd.read_parquet(OUT / "forecast.parquet").rename(
            columns={"outside": "outside_fast"}
        ),
        on=f.key,
        validate="1:1",
        how="left",
    )
    assert z.pos.notna().all()
    # Convert initial proportional scores to probabilities preserving a sum of three.
    for name in ("neutral", "situated"):
        prob = z[name]
        for _ in range(3):
            if prob.max() <= 1:
                break
            fixed = prob.ge(1)
            free = prob.where(~fixed, 0)
            prob = (
                free
                * (3 - fixed.groupby(z.race_id).transform("sum"))
                / free.groupby(z.race_id).transform("sum")
            ).where(~fixed, 1.0)
        assert prob.between(0, 1).all() and np.allclose(
            prob.groupby(z.race_id).sum(), 3
        )
        z[name] = prob
    z["lift"] = z.situated - z.neutral
    z["ahead"] = z.pos_rank.le(3)
    z["late_type"] = ~z.ahead & z.kick
    z["ready"] = z.evidence.ge(0.5) & z.first3.notna()
    z["front_fit"] = z.ready & z.ahead & z.pace_shift.ge(0)
    z["late_fit"] = z.ready & z.late_type & z.pace_shift.lt(0)
    z["flow"] = z.front_fit | z.late_fit
    z["retention_fit"] = z.ready & (
        (z.ahead & z.retain_shift.ge(0)) | (z.late_type & z.retain_shift.lt(0))
    )
    z["upgrade"] = z.lift.ge(0.01) & z.ready
    z["old27"] = z.extension & z.dirt & z.match
    z["flow_class"] = np.select(
        [~z.ready, z.front_fit, z.late_fit, z.ahead, z.late_type],
        ["不明", "先行有利", "差し有利", "先行逆風", "差し逆風"],
        default="中立",
    )
    return z, y


def gates(z):
    return {
        "flow": z.flow,
        "lead": z.front_fit,
        "close": z.late_fit,
        "hold": z.retention_fit,
        "both": z.flow & z.retention_fit,
        "either": z.flow | z.retention_fit,
        "up": z.upgrade,
        "up2": z.ready & z.lift.ge(0.02),
        "positive": z.ready & z.lift.gt(0),
        "up_or_flow": z.upgrade | z.flow,
        "up_and_flow": z.flow & z.lift.gt(0),
        "up_and_hold": z.retention_fit & z.lift.gt(0),
        "free_lead": z.ready & z.ahead & z.inside.le(1) & z.near.eq(0),
        "lone": z.ready & z.pos_rank.eq(1) & (z.pos - z.rival).ge(0.1),
        "speed_duel": z.ready & z.late_type & z.fast_count.ge(4),
        "draw": z.ready & z.ahead & z.frame.le(4) & z.inside.le(1),
        "clear": z.ready & z.ahead & z.near.eq(0),
        "front": z.ready & z.ahead,
        "closing": z.ready & z.late_type,
        "pressure": z.ready & z.pace_shift.lt(-0.10),
    }


def pick(z, mask):
    idx = (
        z[mask].sort_values(["d_rank", "horse_number"]).drop_duplicates("race_id").index
    )
    return pd.Series(z.index.isin(idx), index=z.index)


def grid(z):
    flags = {}
    for family, base in s.groups(z).items():
        for surf, mask in [("all", ~z.short), ("dirt", z.dirt), ("turf", ~z.dirt)]:
            for label, m in gates(z).items():
                flags[family + "." + surf + "." + label] = pick(z, base & mask & m)
    return flags


def select(z, y, flags):
    early = z.source.eq("JRDB") & z.race_date.lt("2024")
    rows = {}
    for k, flag in flags.items():
        b = y[early & flag]
        net = int(b.paid.sum() - 100 * len(b))
        rows[k] = dict(
            n=len(b),
            hits=int(b.win.sum()),
            net=net,
            stress=net - int(b.paid.max() if len(b) else 0),
        )
    winners = {}
    for family in s.groups(z):
        keys = [
            k
            for k, v in rows.items()
            if k.startswith(family + ".") and v["n"] >= 15 and v["hits"] >= 2
        ]
        best = max(
            keys,
            key=lambda k: tuple(rows[k][m] for m in ("stress", "net", "n")),
            default=None,
        )
        winners[family] = dict(
            best=best, pick=best if best and rows[best]["stress"] > 0 else None
        )
    return dict(
        choices=winners,
        early=rows,
        plan=plan,
        hashes={
            str(p): s.eh.sha(p)
            for p in [
                Path(__file__),
                OUT / "fits.json",
                Path(s.__file__),
                s.p.OUT / "manifest.json",
            ]
        },
    )


if __name__ == "__main__":
    z, y = load()
    result = select(z, y, grid(z))
    assert not (OUT / "plan.json").exists()
    s.eh.write(OUT / "plan.json", result)
    for k, v in result["choices"].items():
        print(k, v, result["early"].get(v["best"]))
