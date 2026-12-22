"""After freezing all decisions, settle and compare on the common set of races."""

from pathlib import Path

import numpy as np
import pandas as pd
from racesim_score import ci, periods
from rider_inputs import KEY, OUT, PREV, SIM, check, s, save
from rider_policy import conditions, variants


def load():
    check(OUT / "selection.json")
    z = pd.read_parquet(OUT / "trust.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert z[KEY].equals(flags[KEY])
    for k, m in conditions(z, s.eh.read(OUT / "selection.json")["choices"]).items():
        assert m.equals(flags[k])
    result = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY + ["win", "paid", "refund", "early", "gap", "fight", "fade"],
    )
    z = z.merge(result, on=KEY, validate="1:1")
    assert z[KEY].equals(flags[KEY]) and z.groupby("race_id").win.sum().eq(1).all()
    assert z.groupby("race_id").decision.nunique().eq(1).all()
    assert z.groupby("source").race_id.nunique().to_dict() == {"JRA": 31, "JRDB": 988}
    for prefix, k, n, hits, paid in [
        ("combined", "310", 310, 84, 46340),
        ("old", "389", 389, 98, 55950),
    ]:
        old = z[z["old" + k]]
        b = pd.read_csv(
            SIM / (prefix + "-favorite-ja.csv"), dtype={"レースID": str, "馬ID": str}
        )
        y = b.set_index("レースID").loc[old.race_id]
        assert np.array_equal(y.払戻円, old.paid) and np.array_equal(
            y.馬ID, old.horse_id
        )
        a = old[old.source.eq("JRDB")]
        assert (len(a), a.win.sum(), a.paid.sum()) == (n, hits, paid)
    z["slow"] = z.gap.ge(0.8).astype(float).where(z.gap.notna())
    z["front_real"] = z.early.le(3).astype(float).where(z.early.notna())
    z["led"] = z.early.eq(1).astype(float).where(z.early.notna())
    z["behind"] = (
        z.recent_pos.le(0.4)
        & z.early.gt(3)
        & ((z.early - 1) / (z.field_size - 1) - z.recent_pos >= 0.18)
    )
    z["trouble"] = (
        ((z.behind | (z.fade.eq(1) & z.gap.le(0.2) & z.fight.eq(1))) & ~z.win)
        .astype(float)
        .where(z.recent_pos.notna() & z.early.notna() & z.fade.notna() & z.gap.notna())
    )
    z["result"] = z.race_id.map(
        z[z.win].set_index("race_id")["dtop"].map({True: "D", False: "other"})
    )
    z.loc[z.race_id.isin(z[z.win & z.fav].race_id), "result"] = "M"
    return z, flags.drop(columns=KEY)


def summary(x, interval=False):
    if not len(x):
        return dict(n=0, hits=0, net=0)
    d = (x.paid - 100).groupby(x.race_date).sum()
    lo, hi = ci(x, x.paid) if interval else (None, None)
    return dict(
        n=len(x),
        hits=int(x.win.sum()),
        rate=x.win.mean(),
        roi=x.paid.mean(),
        net=int(d.sum()),
        zero=(x.paid.sum() - x.paid.max()) / len(x),
        zero2=(x.paid.sum() - x.paid.nlargest(2).sum()) / len(x),
        days=len(d),
        red=(d < 0).sum(),
        omit=d.sum() - d.max(),
        lo=lo,
        hi=hi,
        D=int(x.dtop.sum()),
        M=int(x.fav.sum()),
        other=int((~x.dtop & ~x.fav).sum()),
        refunds=int(x.refund.sum()),
    )


def main():
    z, m = load()
    out = []

    def write(k, data):
        p = OUT / (k + ".csv")
        pd.DataFrame(data).to_csv(p, index=False)
        out.append(p)

    scores = []
    pairs = []
    daily = []
    focus = [
        "main",
        "always",
        "direct",
        "increment",
        "old310",
        "old389",
        "base",
        "odds",
        "main_base",
        "main_odds",
        "extra310",
        "extra389",
        "extend310",
        "extend389",
        "guard310",
        "guard389",
        "filter310",
        "filter389",
        "replace310",
        "replace389",
        "union310",
        "union389",
    ]
    for k, mask in m.items():
        for src in ["JRDB", "JRA"]:
            v = z[mask & z.source.eq(src)]
            for per, b in periods(v):
                if len(b) == 0 and per != "all":
                    continue
                scores.append(
                    dict(
                        source=src,
                        rule=k,
                        period=per,
                        **summary(b, per in ["all", "later", "early"] and k in focus),
                    )
                )
                if (
                    per not in ["all", "early", "later"]
                    or not len(b)
                    or k
                    not in focus
                    + ["alwayson310", "alwayson389", "mainon310", "mainon389"]
                ):
                    continue
                for other in ["D", "M", "old310", "old389", "base", "odds", "always"]:
                    if other == k:
                        continue
                    q = z[m[other] & z.race_id.isin(b.race_id)].set_index("race_id")
                    g = b[b.race_id.isin(q.index)]
                    if not len(g):
                        continue
                    ref = q.loc[g.race_id]
                    assert np.array_equal(ref.decision, g.decision)
                    delta = g.paid - ref.paid.to_numpy()
                    lo, hi = (
                        ci(g, delta)
                        if k
                        in [
                            "main",
                            "always",
                            "direct",
                            "increment",
                            "old310",
                            "old389",
                            "replace310",
                            "replace389",
                        ]
                        else (None, None)
                    )
                    pairs.append(
                        dict(
                            source=src,
                            rule=k,
                            period=per,
                            ref=other,
                            n=len(g),
                            same=(g.horse_id == ref.horse_id.to_numpy()).sum(),
                            roi=g.paid.mean(),
                            refroi=ref.paid.mean(),
                            delta=delta.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
            if k in focus:
                for day, g in v.groupby("race_date"):
                    daily.append(
                        dict(
                            source=src,
                            rule=k,
                            date=day,
                            n=len(g),
                            hits=int(g.win.sum()),
                            net=int(g.paid.sum() - len(g) * 100),
                        )
                    )
    write("scores", scores)
    write("paired", pairs)
    write("daily", daily)
    trials = []
    for k, b in variants(z):
        x = z[b & z.source.eq("JRDB")]
        for tag, v in dict(
            direct=x, increment=x[~x.race_id.isin(z[m.old389].race_id)]
        ).items():
            for per, g in dict(
                all=v, early=v[v.year.le(2023)], later=v[v.year.ge(2024)]
            ).items():
                trials.append(dict(rule=k, pool=tag, period=per, **summary(g)))
    write("grid", trials)
    a = pd.DataFrame(scores)
    print(
        a.query("source=='JRDB' and period=='all'")[
            "rule n hits roi net D M other".split()
        ]
        .round(2)
        .to_string(index=False)
    )
    save("scored", [Path(__file__), OUT / "selection.json", *out])


if __name__ == "__main__":
    main()
