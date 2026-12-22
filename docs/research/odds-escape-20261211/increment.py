"""Descriptive within-stratum comparisons and paired tests, no ticket selection."""

import pandas as pd
import numpy as np
from train import OUT
from replay import write


def main():
    x = pd.read_parquet(OUT / "audit.parquet")
    x = x[x.free & (x.source == "JRDB")]
    z = x[x.s4.eq(1)].copy()
    out = []
    for sample, t in [("all", z), ("late", z[z.year.ge(2024)])]:
        for skill in ["quiet", "cheap", "relaunch", "leader_burst", "front_resist"]:
            a = t[t[skill].notna()].copy()
            # Compare high/low halves within previous conditional forecast and quote strata.
            a["bucket"] = pd.qcut(a.lead_win, 10, labels=False) * 5 + pd.qcut(
                a.support, 5, labels=False
            )
            a = a[a.groupby("bucket")[skill].transform("size") >= 10].copy()
            a["high"] = a[skill].gt(a.groupby("bucket")[skill].transform("median"))
            a = a[a.groupby("bucket").high.transform("nunique") == 2]
            freq = a.groupby(["bucket", "high"]).win.transform("size")
            a["w"] = a.groupby("bucket").win.transform("size") / len(a) / freq
            record = dict(
                sample=sample, skill=skill, n=len(a), buckets=a.bucket.nunique()
            )
            for high, v in a.groupby("high"):
                assert np.isclose(v.w.sum(), 1)
                for col in ["win", "support", "lead_win", "D_win", skill]:
                    record[
                        ("high_" if high else "low_")
                        + ("signal" if col == skill else col)
                    ] = (v.w * v[col]).sum()
            a["delta"] = (
                (a.win.astype(float) - a.lead_win) * a.w * np.where(a.high, 1, -1)
            )
            day = a.groupby("race_date").delta.sum().to_numpy()
            # Fixed strata; day-resampled differences of residual contributions.
            rng = np.random.default_rng(1211)
            sim = (
                rng.multinomial(len(day), np.repeat(1 / len(day), len(day)), size=10000)
                @ day
            )
            record["adjusted_gap"] = day.sum()
            record["lo"], record["hi"] = np.quantile(sim, [0.025, 0.975])
            out.append(record)
    write(pd.DataFrame(out), "within.csv")
    rows = []
    for k, v in [("free", x), ("led", z), ("P052", x[x.P052]), ("P052_led", z[z.P052])]:
        for col in ["history_size", "head_win_n", "resisted_n"]:
            rows.append(
                dict(
                    sample=k,
                    history=col,
                    n=len(v),
                    missing=v[col].eq(0).sum(),
                    missing_rate=v[col].eq(0).mean(),
                )
            )
    write(pd.DataFrame(rows), "history.csv")
    p = x[x.P052]
    rows = []
    for group, a in [
        ("early", p[p.year < 2024]),
        ("late", p[p.year >= 2024]),
        ("all", p),
    ]:
        for k, v in [("all", a), ("led", a[a.s4.eq(1)]), ("other", a[a.s4.ne(1)])]:
            rows.append(
                dict(
                    period=group,
                    route=k,
                    n=len(v),
                    wins=v.win.sum(),
                    paid=v.paid.sum(),
                    live_odds=v.low.mean(),
                    quote_if_won=(v.low * v.win * 100).sum(),
                    mean_forecast=v.overall.mean(),
                    market=v.support.mean(),
                    quiet=v.quiet.mean(),
                    resist=v.front_resist.mean(),
                    relaunch=v.relaunch.mean(),
                )
            )
    write(pd.DataFrame(rows), "price.csv")


if __name__ == "__main__":
    main()
