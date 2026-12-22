"""Separate path calibration from pre-race betting results. Never restrict settlement by outcome."""

from pathlib import Path

import numpy as np
import pandas as pd
from break_fit import OUT, save
from break_select import grid, sets
from home_raw import KEY, check
from rider_score import ci, summary
from scipy.stats import rankdata
from upset_fit import SW
from upset_score import periods


def load():
    check(OUT / "selection.json")
    z = pd.read_parquet(OUT / "decision.parquet")
    flags = {k: pd.read_parquet(OUT / (k + ".parquet")) for k in sets(z)}
    for k, m in sets(z).items():
        assert flags[k].equals(pd.DataFrame(dict(grid(z, m))))
    facts = pd.read_parquet(
        SW / "settled.parquet",
        columns=KEY
        + "source decision low win paid quote refund fav dtop name s3 s4 rank_end real_finish".split(),
    )
    t = pd.read_parquet(
        OUT / "panel.parquet",
        columns=KEY + ["start", "fast", "won"],
        filters=[("evaluate", "=", True)],
    )
    x = z.merge(facts, on=KEY + ["source", "decision", "low"], validate="1:1").merge(
        t, on=KEY, validate="1:1"
    )
    assert z[KEY].equals(x[KEY]) and x.won.eq(x.win).all()
    x["observed"] = x.groupby("race_id").start.transform("count").gt(0)
    x["took"] = x.start.eq(1)
    x["took_win"] = x.took & x.win
    x["quick_win"] = x.fast.eq(1) & x.win
    x["upset"] = x.d_rank.gt(3).where(x.win, False).groupby(x.race_id).transform("max")
    x["result"] = x.start * x.won
    x["fast_result"] = x.fast * x.won
    return x, flags


def binary(t, y, c, ref=None):
    valid = y.notna()
    t = t[valid]
    if not len(t):
        return dict(n=0)
    p = t[c].astype(float).clip(1e-9, 1 - 1e-9)
    y = y[valid].astype(float)
    h = int(y.sum())
    n = len(t)
    bs = (p - y) ** 2
    res = dict(
        n=n,
        hits=h,
        rate=y.mean(),
        pred=p.mean(),
        brier=bs.mean(),
        nll=-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean(),
        auc=(rankdata(p)[y.eq(1)].sum() - h * (h + 1) / 2) / (h * (n - h))
        if h and n > h
        else None,
    )
    if ref:
        d = bs - (t[ref] - y) ** 2
        res.update(diff=d.mean(), lo=None, hi=None)
        if n >= 100:
            res["lo"], res["hi"] = ci(t, d)
    return res


def stats(t):
    for src, x in t.groupby("source"):
        for scope, on in dict(all=x.d_rank.gt(0), new=x.unused, mid=x.allowed).items():
            for cat, b in dict(
                all=x.d_rank.gt(0),
                debut=x.class_name.eq("新馬"),
                maiden=x.class_name.eq("未勝利"),
            ).items():
                a = x[on & b]
                if not len(a):
                    continue
                for label, y, cols in [
                    ("lead", a.start, ["base_lead", "lead", "p_start"]),
                    (
                        "hold",
                        a.won.where(a.took),
                        ["base_hold", "hold", "d_p", "market"],
                    ),
                    ("off", a.won.where(a.start.eq(0)), ["base_off", "off"]),
                    ("front_win", a.result, ["base_joint", "joint"]),
                    ("quick", a.fast, ["p_fast", "quick"]),
                    ("close", a.won.where(a.fast.eq(1)), ["close"]),
                    ("fast_win", a.fast_result, ["direct"]),
                    (
                        "overall",
                        a.won,
                        ["d_p", "market", "base_total", "total", "time_total", "blend"],
                    ),
                ]:
                    for k in cols:
                        ref = (
                            cols[0]
                            if k in ["lead", "hold", "joint", "off", "blend"]
                            else None
                        )
                        yield dict(
                            source=src,
                            scope=scope,
                            group=cat,
                            target=label,
                            model=k,
                            **binary(a, y, k, ref),
                        )


def measures(v, interval=False):
    return dict(
        **summary(v, interval),
        lead_n=v.start.count(),
        lead_hits=v.took.sum(),
        lead_wins=v.took_win.sum(),
        quick_wins=v.quick_win.sum(),
        expected=v.blend.sum(),
        quote_roi=v.quote.mean(),
        refund=v.refund.sum(),
        with_rank_roi=v.loc[v.observed, "paid"].mean(),
        main_excluded_n=(~v.primary_block).sum(),
        main_excluded_roi=v.loc[~v.primary_block, "paid"].mean(),
    )


def main():
    x, flags = load()
    x.to_parquet(OUT / "settled.parquet", index=False)
    perf = pd.DataFrame(stats(x))
    perf.to_csv(OUT / "accuracy.csv", index=False)
    rows = []
    days = []
    seen = set()
    for scope, f in flags.items():
        for name, mask in f.items():
            t = x[mask]
            assert t.race_id.is_unique
            for src in ["JRDB", "JRA"]:
                v = t[t.source.eq(src)]
                key = (src, scope, tuple(v.index))
                for p, w in periods(v):
                    if p not in ["all", "early", "later"]:
                        continue
                    rows.append(
                        dict(
                            scope=scope,
                            rule=name,
                            source=src,
                            period=p,
                            duplicate=key in seen,
                            **measures(w),
                        )
                    )
                seen.add(key)
                for day, w in v.groupby("race_date"):
                    days.append(
                        dict(
                            scope=scope,
                            rule=name,
                            source=src,
                            date=day,
                            n=len(w),
                            hits=w.win.sum(),
                            net=(w.paid - 100).sum(),
                        )
                    )
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(days).to_csv(OUT / "daily.csv", index=False)
    save(
        "result",
        [
            Path(__file__),
            OUT / "selection.json",
            OUT / "settled.parquet",
            OUT / "accuracy.csv",
            OUT / "scores.csv",
            OUT / "daily.csv",
        ],
    )
    print(a.query("period=='all' & source=='JRDB' & roi>100").groupby("scope").size())


if __name__ == "__main__":
    main()
