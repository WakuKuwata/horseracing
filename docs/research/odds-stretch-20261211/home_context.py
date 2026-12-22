"""Within market-support and rank bands. Descriptive, not used for purchases."""

from pathlib import Path

import numpy as np
import pandas as pd
from home_analysis import masks
from home_raw import OUT, check, save
from rider_score import ci


def contrasts(x):
    rows = []
    t = x[x.focus & x.source.eq("JRDB") & x.reach.eq(1)].copy()
    t["band"] = t.d_rank.le(5)
    t["support"] = pd.qcut(t.market, 10, labels=False)
    flags = {
        k: t[k].gt(t[k].median())
        for k in [
            "new_attack",
            "new_resist",
            "new_recovery",
            "new_convert",
            "new_sustain",
        ]
    }
    for k in ["power_attack_avg", "hold_resist_avg", "rally_recovery_avg"]:
        flags[k] = t[k].gt(0).where(t[k].notna())
    flags.update(
        long=t.straight_long,
        hill=t.hill,
        wet=t.wet,
        danger=t.threats.ge(3),
        turf=t.track_code.eq(1),
    )
    for name, flag in flags.items():
        cols = ["band", "support"]
        if name != "turf":
            cols.append("track_code")
        a = t.assign(arm=flag).dropna(subset=["arm"]).copy()
        a["arm"] = a.arm.astype(int)
        a["p"] = a.groupby(cols).arm.transform("mean")
        a = a[a.p.between(0, 1, inclusive="neither")].copy()
        w = a.arm - a.p
        pos = w.clip(lower=0)
        neg = (-w).clip(lower=0)
        hi = (pos * a.win).sum() / pos.sum()
        low = (neg * a.win).sum() / neg.sum()
        influence = w * (a.win - np.where(a.arm, hi, low)) * len(a) / pos.sum()
        lo, up = ci(a, influence + hi - low)
        rows.append(
            dict(
                metric=name,
                n=len(a),
                positive=a.arm.sum(),
                high=hi,
                low=low,
                diff=hi - low,
                lower=lo,
                upper=up,
            )
        )
    return pd.DataFrame(rows)


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    df = contrasts(x)
    df.to_csv(OUT / "adjusted.csv", index=False)
    print(df.round(4).to_string(index=False))
    m = masks(x)
    out = []
    for rule in ["A", "B", "C", "AB", "ABC", "front", "wide", "old552"]:
        g = x[x.source.eq("JRDB") & m[rule]]
        for col in [
            "class_name",
            "reach",
            "track_code",
            "hill",
            "straight_long",
            "wet",
            "d_rank",
            "threats3",
        ]:
            for k, u in g.assign(threats3=g.threats.ge(3)).groupby(col, dropna=False):
                out.append(
                    dict(
                        rule=rule,
                        feature=col,
                        level=k,
                        n=len(u),
                        hits=u.win.sum(),
                        roi=u.paid.mean(),
                        net=u.paid.sum() - len(u) * 100,
                        at_front=u.reach.sum(),
                        converted=u.convert.sum(),
                        back=u.behind.sum(),
                    )
                )
    pd.DataFrame(out).to_csv(OUT / "paths.csv", index=False)
    save(
        "context",
        [
            Path(__file__),
            OUT / "analysis.json",
            OUT / "adjusted.csv",
            OUT / "paths.csv",
        ],
    )


if __name__ == "__main__":
    main()
