"""Day-paired contrasts and descriptive sensitivity checks of earlier tickets."""

import pandas as pd
import numpy as np
from turn import OUT
from settle import write
from explain import derive, stats


def main():
    x = derive(pd.read_parquet(OUT / "audit.parquet"))
    j = x[x.source.eq("JRDB")]
    z = j[j.old171]
    one = z.one
    a = z.distance.eq(1200)
    b = z.distance.eq(1400)
    rows = []
    for name, hi, lo in [
        ("14vs12", b, a),
        ("14vs12_one", b & one, a & one),
        ("14vs12_other", b & ~one, a & ~one),
        (
            "14vs12_no_maiden",
            b & z.class_name.ne("未勝利"),
            a & z.class_name.ne("未勝利"),
        ),
        ("onevsother", one, ~one),
        ("onevsother12", one & a, ~one & a),
        ("onevsother14", one & b, ~one & b),
        ("class_runs", one & z.path.eq("later"), one & z.path.eq("direct")),
    ]:
        d = (
            pd.DataFrame({"n1": hi, "r1": hi * z.paid, "n0": lo, "r0": lo * z.paid})
            .groupby(z.race_date)
            .sum()
            .reindex(j.race_date.unique(), fill_value=0)
            .to_numpy(float)
        )
        rng = np.random.default_rng(1211)
        out = []
        for _ in range(20):
            sim = rng.multinomial(len(d), np.repeat(1 / len(d), len(d)), size=2500) @ d
            sim = sim[(sim[:, 0] > 0) & (sim[:, 2] > 0)]
            out.extend(sim[:, 1] / sim[:, 0] - sim[:, 3] / sim[:, 2])
        lower, upper = np.quantile(out, [0.025, 0.975])
        rows.append(
            dict(
                test=name,
                n1=hi.sum(),
                n0=lo.sum(),
                roi1=z.paid[hi].mean(),
                roi0=z.paid[lo].mean(),
                diff=z.paid[hi].mean() - z.paid[lo].mean(),
                lo=lower,
                hi=upper,
                draws=len(out),
            )
        )
    write(pd.DataFrame(rows), "contrasts.csv")
    rows = []
    for name, t in [
        ("one", z[one]),
        ("14", z[b]),
        ("12", z[a]),
        ("14one", z[b & one]),
        ("12one", z[a & one]),
    ]:
        for part, mask in dict(
            all=t.win.notna(),
            no22=t.year.ne(2022),
            no24=t.year.ne(2024),
            no25=t.year.ne(2025),
            not_maiden=t.class_name.ne("未勝利"),
            no22pair=t.stage.ne("22"),
            prior_grade=t.c_n_one.ge(1),
            keep=t.y_keep.eq(1),
            not_keep=t.y_keep.eq(0),
            front23=t.s3.between(2, 3),
            passed=t.y_pass3.eq(1),
            pass_kept=t.y_pass4.eq(1),
            led_then_2=t.stage.eq("22") & t.y_lead3finish.eq(2),
            flat_gap=t.gap_reduction.le(0) & t.stage.eq("22"),
            gained_gap=t.gap_reduction.gt(0) & t.stage.eq("22"),
            nodrop=t.s4.le(t.s3) & t.gap_reduction.ge(0),
            maiden=t.class_name.eq("未勝利"),
        ).items():
            if mask.any():
                rows.append(dict(scope=name, subset=part, **stats(t[mask])))
    write(pd.DataFrame(rows), "sensitivity.csv")
    pool = j[
        j.valid
        & j.market_rank.le(5)
        & j.distance.le(1400)
        & j.D_rank.eq(4)
        & ~j.prior711.groupby(j.race_id).transform("any")
        & j.keep.notna()
    ]
    rows = []
    for name, t in [
        ("one", pool[pool.one]),
        ("14", pool[pool.distance.eq(1400)]),
        ("12", pool[pool.distance.eq(1200)]),
    ]:
        for both, v in t.groupby(t.both_n.ge(1)):
            rows.append(dict(scope=name, group="both", level=both, **stats(v)))
        for level, v in t.groupby("record"):
            rows.append(dict(scope=name, group="experience", level=level, **stats(v)))
    write(pd.DataFrame(rows), "controls.csv")


if __name__ == "__main__":
    main()
