"""Replay the previous 2,630, then lock 100 candidate rules on pre-2024 results."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_raw import KEY, check, s
from run_panel import OUT as PREV
from run_rules import masks as previous

OUT = PREV.with_name("odds-swap-20261211-v1")


def save(k, paths, **kw):
    s.eh.write(
        OUT / (k + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in paths})
    )


def ids(x, flag):
    return x.race_id.isin(x.loc[flag, "race_id"])


def get(x, flag, col):
    u = x[flag].set_index("race_id")
    assert u.index.is_unique
    return x.race_id.map(u[col])


def original(x, pool, limit=5):
    return pick(
        x,
        pool & x.rr_pick.le(limit) & x.ahead.gt(0) & x.p_cleared.lt(0.15),
        "p_run_pick",
    )


def features():
    x = pd.read_parquet(PREV / "decision.parquet")
    pool = x.focus & x.experience
    x["before"] = original(x, pool)
    x["signal"] = x.before & x.consensus_ev.ge(1)
    assert x.signal.equals(previous(x)["pre47"])
    x["best_d"] = pick(x, pool, "d_p")
    x["old100"] = x.best_d & ids(x, x.signal) & x.class_name.eq("未勝利")
    assert x[x.old100].groupby("source").size().to_dict() == {"JRDB": 100, "JRA": 5}
    x["old2630"] = x.old2530 | x.old100
    x["excluded"] = ids(x, x.old2630)
    x["remain"] = pool & ~x.excluded
    x["upper"] = x.remain & x.class_name.isin(["1勝", "2勝", "3勝", "オープン"])
    assert x[~x.excluded].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 1287,
        "JRA": 41,
    }
    assert x[x.upper].groupby("source").size().to_dict() == {"JRDB": 807, "JRA": 32}
    x["blend"] = np.sqrt(x.d_p * x.market)
    x["evD"] = x.d_p * x.low
    assert np.allclose(x.consensus_ev, x["mean"] * x.low)
    assert x.groupby("race_id").decision.nunique().eq(1).all()
    aux = pd.read_parquet(
        PREV / "panel.parquet",
        columns=KEY
        + "age field_size venue frame previous_days_ago prev_finish trip_change past_top relative_idm_rank form_time_gap_km_mean3".split(),
        filters=[("evaluate", "=", True)],
    )
    u = x.merge(aux, on=KEY, validate="1:1")
    assert u[KEY].equals(x[KEY])
    return u


def signals(x):
    valid = x.upper
    price = x.consensus_ev.ge(1)
    top = x.rr_pick.le(5)
    ahead = x.ahead.gt(0)
    holds = x.p_cleared.lt(0.15)

    def signal(flag):
        return pick(x, valid & flag, "p_run_pick") & price

    return dict(
        exact=signal(top & ahead & holds),
        wide=signal(x.rr_pick.le(7) & ahead & holds),
        anypace=signal(top & ahead),
        anypos=signal(top & holds),
        top=signal(top),
        any=signal(valid),
        free=original(x, valid),
        alternate=signal(~x.best_d & holds),
        threat=signal(x.rr_sustained.le(5) & holds),
        late=signal(x.pos_combined.le(5) & holds),
    )


def grid(x):
    d = x.best_d & x.upper
    for k, f in signals(x).items():
        on = ids(x, f)
        swap = d & ~f
        for name, m in dict(
            D=d,
            swap=swap,
            low=swap & x.consensus_ev.lt(1),
            popular=swap & x.market.gt(get(x, f, "market")),
            speed=swap & x.p_late_fastest.gt(get(x, f, "p_late_fastest")),
            steady=swap & x.p_run_sustained.gt(get(x, f, "p_run_sustained")),
            price=d & x.consensus_ev.lt(1),
            market=pick(x, x.upper, "market"),
            blend=pick(x, x.upper, "blend"),
            mean=pick(x, x.upper, "mean"),
        ).items():
            yield k + "." + name, on & m


def main():
    paths = [
        PREV / (k + ".json")
        for k in ["selection", "result", "checks", "maiden", "export"]
    ]
    for path in paths:
        check(path)
    x = features()
    flags = pd.DataFrame(dict(grid(x)))
    assert (
        flags.shape == (59600, 100)
        and not flags.loc[~x.upper].any().any()
        and flags.groupby(x.race_id).sum().max().max() <= 1
    )
    x.to_parquet(OUT / "decision.parquet", index=False)
    flags.to_parquet(OUT / "flags.parquet", index=False)
    pre = x[x.upper & x.source.eq("JRDB") & x.year.lt(2024)]
    fact = pd.read_parquet(
        PREV / "settled.parquet",
        columns=KEY + ["win", "paid"],
        filters=[("source", "=", "JRDB"), ("race_date", "<", "2024")],
    )
    a = pre.assign(ix=pre.index).merge(fact, on=KEY, validate="1:1").set_index("ix")
    assert len(a) == len(pre)
    rows = []
    seen = set()
    for k, m in flags.items():
        v = a[m.loc[a.index]]
        sig = tuple(v.index)
        net = v.paid - 100
        rows.append(
            dict(
                rule=k,
                duplicate=sig in seen,
                n=len(v),
                hits=v.win.sum(),
                net=net.sum(),
                zero=net.sum() - v.paid.max(),
                first=net[v.year.lt(2023)].sum(),
                second=net[v.year.eq(2023)].sum(),
                roi=v.paid.mean(),
            )
        )
        seen.add(sig)
    t = pd.DataFrame(rows)
    t["passed"] = (
        ~t.duplicate
        & t.n.ge(40)
        & t.hits.ge(5)
        & t.zero.gt(0)
        & t["first"].gt(0)
        & t.second.gt(0)
    )
    t.to_csv(OUT / "development.csv", index=False)
    picks = (
        t[t.passed]
        .sort_values(["zero", "n", "rule"], ascending=[False, False, True])
        .rule.tolist()
    )
    print(t[["duplicate", "passed"]].sum(), picks)
    print(x[x.upper].groupby(["source", "year"]).race_id.nunique())
    save(
        "selection",
        [
            Path(__file__),
            *paths,
            OUT / "development.csv",
            OUT / "decision.parquet",
            OUT / "flags.parquet",
        ],
        picks=picks,
    )


if __name__ == "__main__":
    main()
