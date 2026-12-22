"""Condition-specific outcomes, diagnostics and fastest-rival comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
from home_raw import check
from rider_score import ci
from run_panel import OUT, save


def profile(x):
    rows = []
    buckets = []
    rivals = []
    adjust = []
    for source in ["JRDB", "JRA"]:
        t = x[x.focus & x.source.eq(source)].copy()
        t["position"] = pd.cut(t.s4, [3, 6, 9, 18], labels=["4-6", "7-9", "10+"])
        t["finish_speed"] = pd.cut(
            t.rank_end, [1, 2, 3, 5, 18], labels=["2", "3", "4-5", "6+"]
        )
        t["corner"] = np.select(
            [t.s3.gt(t.s4), t.s3.eq(t.s4), t.s3.lt(t.s4)],
            ["up", "equal", "down"],
            default="unknown",
        )
        t["gap600"] = pd.cut(
            t.deficit,
            [-1, 0.5, 1, 1.2, 1.5, 100],
            labels=["0-.5", ".6-1", "1.1-1.2", "1.3-1.5", "1.6+"],
        )
        t["gap4"] = pd.cut(t.space, [-1, 1, 3, 100], labels=["near", "mid", "far"])
        t["effort"] = np.select(
            [t.burst.eq(1), t.sustained.eq(1), t.good_finish.eq(0)],
            ["burst", "sustained", "other"],
            default="unknown",
        )
        t["anticipate"] = t.ahead.gt(0)
        t["history"] = np.select(
            [
                t.hist_sustained_avg.gt(0) & t.hist_burst_avg.gt(0),
                t.hist_burst_avg.gt(0),
                t.hist_sustained_avg.gt(0),
                t.hist_burst_avg.eq(0),
            ],
            ["both", "burst", "sustained", "neither"],
            default="unknown",
        )
        for cols in [
            "experience",
            "corner",
            "position",
            "finish_speed",
            "gap600",
            "gap4",
            "class_name",
            "effort",
            "speed_lap",
            "slow_lap",
            "move",
            "d_rank",
            "history",
            "anticipate",
            "straight_long",
            "hill",
            "wet",
            "track_code",
            "experience effort",
            "experience history",
            "experience d_rank",
            "position corner",
            "history position",
            "position finish_speed",
            "corner finish_speed",
            "track_code straight_long",
            "experience class_name",
            "speed_lap effort",
            "slow_lap effort",
        ]:
            for k, g in t.groupby(cols.split(), dropna=False, observed=True):
                a = g[g.route_ok.eq(1)]
                rows.append(
                    dict(
                        source=source,
                        feature=cols,
                        level="|".join(map(str, k)),
                        n=len(g),
                        wins=g.win.sum(),
                        back=g.passwin.count(),
                        backwins=g.passwin.sum(),
                        routes=len(a),
                        hits=a.win.sum(),
                        rate=a.win.mean(),
                        joint=g.specific.mean(),
                        top=a.placed.mean(),
                        p=g.p_run_pick.mean(),
                        payment=a.loc[a.win, "paid"].sum(),
                        burst=g.burst.mean(),
                        sustained=g.sustained.mean(),
                    )
                )
        f = (
            x[x.fastest.eq(1) & x.source.eq(source)]
            .sort_values(["race_id", "deficit", "horse_number"])
            .drop_duplicates("race_id")
        )
        z = t[t.specific.eq(1)].merge(
            f[["race_id", "name", "s4", "deficit", "edge"]],
            on="race_id",
            suffixes=("", "_rival"),
        )
        assert len(z) == t.specific.sum()
        z["ahead4"] = z.s4_rival - z.s4
        z["ahead600"] = z.deficit_rival - z.deficit
        z["lost600"] = z.edge_rival - z.edge
        rivals.append(
            z[
                "source race_date race_id name class_name d_rank experience s3 s4 rank_end effort deficit space name_rival s4_rival ahead4 ahead600 lost600 paid".split()
            ]
        )
        for k in [
            "burst",
            "sustained",
            "second_wave",
            "route_top",
            "route_win",
            "route_ok",
            "pick",
            "behind_win",
            "passwin",
            "market",
            "d_p",
            "p_late_combined",
            "ahead",
        ]:
            col = (
                k
                if k in ["market", "d_p", "p_late_combined", "ahead"]
                else "p_run_" + k
            )
            for y in dict.fromkeys(
                [
                    k
                    if k
                    in ["burst", "sustained", "second_wave", "route_top", "route_ok"]
                    else "specific",
                    "specific",
                    "route_win",
                    "passwin",
                ]
            ):
                a = t[t[y].notna()]
                for b, g in a.groupby(
                    pd.qcut(a[col], 4, duplicates="drop", labels=False)
                ):
                    buckets.append(
                        dict(
                            source=source,
                            indicator=k,
                            target=y,
                            quartile=b + 1,
                            n=len(g),
                            forecast=g[col].mean(),
                            positive=g[y].sum(),
                            rate=g[y].mean(),
                            support=g.market.mean(),
                        )
                    )
        if source != "JRDB":
            continue
        for y in ["specific", "passwin", "route_win"]:
            u = t[t[y].notna()].copy()
            u["rankband"] = u.d_rank.le(5)
            u["support"] = pd.qcut(u.market, 10, labels=False)
            for k in [
                "p_run_burst",
                "p_run_sustained",
                "p_run_pick",
                "p_run_second_wave",
                "p_late_combined",
                "ahead",
                "hist_sustained_avg",
                "hist_burst_avg",
            ]:
                a = u[u[k].notna()].copy()
                a["arm"] = (
                    a[k]
                    .gt(0 if k.startswith("hist_") or k == "ahead" else a[k].median())
                    .astype(int)
                )
                a["weight"] = a.groupby(
                    ["rankband", "support", "track_code"]
                ).arm.transform("mean")
                a = a[a.weight.between(0, 1, inclusive="neither")]
                w = a.arm - a.weight
                pos = w.clip(lower=0)
                neg = (-w).clip(lower=0)
                high = (pos * a[y]).sum() / pos.sum()
                low = (neg * a[y]).sum() / neg.sum()
                infl = (pos * (a[y] - high) - neg * (a[y] - low)) * len(a) / pos.sum()
                lo, hi = ci(a, infl + high - low)
                adjust.append(
                    dict(
                        indicator=k,
                        target=y,
                        n=len(a),
                        high=high,
                        low=low,
                        diff=high - low,
                        lo=lo,
                        hi=hi,
                    )
                )
    return dict(
        profile=pd.DataFrame(rows),
        ability=pd.DataFrame(buckets),
        rivals=pd.concat(rivals),
        adjusted=pd.DataFrame(adjust),
    )


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    files = profile(x)
    for k, v in files.items():
        v.to_csv(OUT / (k + ".csv"), index=False)
    save(
        "profile",
        [Path(__file__), OUT / "result.json", *[OUT / (k + ".csv") for k in files]],
    )


if __name__ == "__main__":
    main()
