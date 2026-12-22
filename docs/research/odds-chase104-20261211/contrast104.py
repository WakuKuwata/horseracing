"""Same-race alternatives and residual allocation. Explanatory only."""

import pandas as pd
import numpy as np
from chase import OUT, write


def ci(vals):
    rng = np.random.default_rng(235)
    n = len(vals)
    total = rng.multinomial(n, np.full(n, 1 / n), size=20000) @ vals.to_numpy(float)
    diff = total[:, 0] / np.maximum(1, total[:, 1]) - total[:, 2] / np.maximum(
        1, total[:, 3]
    )
    return np.quantile(diff, [0.025, 0.975])


def main():
    x = pd.read_parquet(OUT / "panel.parquet")
    z = pd.read_parquet(OUT / "flags.parquet")
    j = x[x.source.eq("JRDB")].copy()
    j["m_order"] = (
        j.sort_values(["market_rank", "horse_number"]).groupby("race_id").cumcount() + 1
    )
    profile = []
    pairs = []
    results = []
    for tag, flag in [
        ("104", j.prior104),
        ("103", j.prior103),
        ("C088", z.C088),
        ("C091", z.C091),
        ("C081_other", z.C081 & ~z.C088),
    ]:
        t = j[flag.reindex(j.index)]
        a = j[j.race_id.isin(t.race_id)].copy()
        a["part"] = np.select(
            [a.index.isin(t.index), a.m_order.eq(1), a.m_order.le(3)],
            ["bet", "first", "second_third"],
            default="rest",
        )
        assert not t.m_order.le(3).any()
        for part, v in a.groupby("part"):
            profile.append(
                dict(
                    scope=tag,
                    part=part,
                    races=len(t),
                    market=v.support.sum(),
                    D=v.D_win.sum(),
                    actual=v.win.sum(),
                    paid=v.paid.sum(),
                    n=len(v),
                )
            )
        # Alternative from same races without using outcomes or D rank
        for spec, cond in [
            (
                "market_band",
                a.market_rank.between(6, 7)
                if tag in ["104", "103"]
                else a.market_rank.between(4, 9),
            ),
            ("D_band", a.D_rank.between(4, 7)),
        ]:
            other = (
                a[cond & ~a.index.isin(t.index)]
                .groupby("race_id")
                .agg(other_pay=("paid", "mean"), alt_hit_rate=("win", "mean"))
            )
            v = t.join(other, on="race_id", how="inner")
            day = v.assign(n=1).groupby("race_date")[["paid", "n", "other_pay"]].sum()
            lo, hi = ci(day[["paid", "n", "other_pay", "n"]])
            results.append(
                dict(
                    scope=tag,
                    alternative=spec,
                    n=len(v),
                    roi=v.paid.mean(),
                    rate=v.win.mean(),
                    alternative_roi=v.other_pay.mean(),
                    alternative_rate=v.alt_hit_rate.mean(),
                    diff=v.paid.mean() - v.other_pay.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
        if tag not in ["104", "C088"]:
            continue
        for label, mask in dict(
            fav3=t.premium3.ge(0.05),
            blood_near=t.f_blood.gt(0) & t.near_podium.gt(0),
            last3=t.last_late_rank.le(3),
            strong=t.ease_last.le(0),
            lowK=t.retained.lt(0.2),
            late3=t.kick_rank.le(3),
            same=t.trip_change.eq(0),
            late_sustain=t.long_rank.le(3),
            extend=t.trip_change.gt(0),
            extend_relief=t.relief.ge(0.3).where(t.same_surface & t.trip_change.gt(0)),
            fast=t.clock_delta.lt(0).where(t.clock_delta.notna()),
        ).items():
            v = t[mask.notna()]
            m = mask.loc[v.index].astype(bool)
            if not m.any() or m.all():
                continue
            val = (
                pd.DataFrame(dict(p1=v.paid * m, n1=m, p0=v.paid * ~m, n0=~m))
                .groupby(v.race_date)
                .sum()
            )
            lo, hi = ci(val)
            p = v[m]
            q = v[~m]
            pairs.append(
                dict(
                    scope=tag,
                    factor=label,
                    n1=len(p),
                    win1=p.win.sum(),
                    roi1=p.paid.mean(),
                    n0=len(q),
                    win0=q.win.sum(),
                    roi0=q.paid.mean(),
                    diff=p.paid.mean() - q.paid.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    for name, values in [
        ("allocation", profile),
        ("same-races", results),
        ("differences", pairs),
    ]:
        write(pd.DataFrame(values), name)


if __name__ == "__main__":
    main()
