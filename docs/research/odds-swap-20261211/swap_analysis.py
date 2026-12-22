"""Diagnostics on old 34 pairs, transfer to older classes and price controls."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from adapt_select import pick
from home_raw import check
from rider_score import ci
from swap_score import compare, metrics
from swap_select import OUT, ids, original, save, signals


def choices(x):
    flags = pd.read_parquet(OUT / "flags.parquet")
    group = signals(x)
    old = x.old100
    switch = old & ~x.signal
    low = x.consensus_ev.lt(1)
    first = x.class_name.eq("1勝")
    price = x.consensus_ev.ge(1)
    ma = x.focus & x.experience & x.class_name.eq("未勝利")
    on = ma & ids(x, old)
    common = x.d_rank.eq(4) & x.market_rank.le(5) & low
    other = ma & ~on
    adv = flags["anypace.low"]
    broad = flags["anypace.market"]
    out = {}

    def push(name, f, alt=None):
        if alt is not None:
            assert not (f & ~ids(x, alt)).any()
        out[name] = (f, alt)

    for k, f in dict(
        maiden=old,
        agreed=old & x.signal,
        changed=switch,
        low24=switch & low,
        high10=switch & ~low,
        changed4=switch & x.d_rank.eq(4),
        changed5=switch & x.d_rank.eq(5),
        newWin=switch & x.win,
        newLoss=switch & ~x.win,
        market_top=switch & x.market_rank.le(5),
        market_back=switch & x.market_rank.gt(5),
        fast_better=switch
        & x.p_late_fastest.gt(
            x.race_id.map(x[x.signal].set_index("race_id").p_late_fastest)
        ),
    ).items():
        push(k, f, x.signal)
        push(k + "_original", x.signal & ids(x, f))
    for k, f in dict(
        d4low=ma & common,
        other_d4low=other & common,
        one_d4low=x.upper & first & common,
        upper_d4low=x.upper & common,
        remain_maiden=other & x.best_d,
        upperD=x.upper & x.best_d,
        oneD=x.upper & first & x.best_d,
        higherD=x.upper & ~first & x.best_d,
        upperM=pick(x, x.upper, "market"),
    ).items():
        push(k, f)
    for k, f in dict(
        transfer=flags["exact.D"],
        changed13=flags["exact.swap"],
        low9=flags["exact.low"],
        transfer1=flags["exact.D"] & first,
        transfer2=flags["exact.D"] & ~first,
    ).items():
        push(k, f, x.signal)
        push(k + "_original", x.signal & ids(x, f))
    for k, f in dict(
        A=adv,
        A1=adv & first,
        A2=adv & ~first,
        increment=adv & ~ids(x, flags["exact.low"]),
        B=broad,
        B1=broad & first,
        B2=broad & ~first,
        all48=flags["anypace.D"],
        swap22=flags["anypace.swap"],
        high6=flags["anypace.swap"] & price,
        onlyB=broad & ~ids(x, adv),
        B_changed=broad & ~group["anypace"],
    ).items():
        push(k, f, group["anypace"])
    push("sig48", group["anypace"])
    push("Aoriginal", group["anypace"] & ids(x, adv))
    push("Amarket", broad & ids(x, adv))
    push("AB", adv | (broad & ~ids(x, adv)), group["anypace"])
    push("Aoutside", x.upper & x.best_d & low & ~ids(x, adv))
    push("Boutside", pick(x, x.upper, "market") & ~ids(x, broad))
    push("D4_noSignal", x.upper & common & ~ids(x, adv))
    push(
        "maidenA_outside",
        other
        & x.best_d
        & low
        & ids(x, original(x.assign(p_cleared=0), other) & price)
        & ~(original(x.assign(p_cleared=0), other) & price),
    )
    for j in [3, 4, 5, 6, 7]:
        alt = pick(x, x.upper & x.rr_pick.le(j) & x.ahead.gt(0), "p_run_pick") & price
        push("rank" + str(j), x.best_d & x.upper & low & ids(x, alt), alt)
    for v in [0.8, 0.9, 1.1, 1.2]:
        push(
            "price" + str(v),
            flags["anypace.swap"] & x.consensus_ev.lt(v),
            group["anypace"],
        )
    return out


def add_history(x):
    from late_raw import OUT as LATE

    h = pd.read_parquet(
        LATE / "history.parquet",
        columns=[
            "race_date",
            "horse_id",
            "known",
            "seconds_back",
            "finish",
            "s4",
            "late_rank",
            "meters",
            "track",
            "late_edge",
        ],
    )
    h = h.sort_values(["horse_id", "race_date"])
    h["previous_gap"] = h.seconds_back
    h["previous_s4"] = h.s4
    h["previous_end"] = h.late_rank
    h["top3end"] = h.late_rank.le(3).astype(float).where(h.late_rank.notna())
    h["near"] = h.seconds_back.le(0.5).astype(float).where(h.seconds_back.notna())
    for k in ["seconds_back", "late_edge", "top3end", "near"]:
        h["last3_" + k] = (
            h.groupby("horse_id")[k]
            .rolling(3, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    h["known"] = h.known.astype("datetime64[ns]")
    b = pd.merge_asof(
        x[["horse_id", "race_date"]]
        .assign(seq=x.index, day=pd.to_datetime(x.race_date).astype("datetime64[ns]"))
        .sort_values("day"),
        h.sort_values("known"),
        by="horse_id",
        left_on="day",
        right_on="known",
        suffixes=("", "_prev"),
    ).sort_values("seq")
    assert ((b.known <= b.day) | b.known.isna()).all()
    assert ((b.race_date_prev < b.race_date) | b.known.isna()).all()
    out = x.join(b.set_index("seq").filter(regex="^previous_|^last3_"))
    return out


def pair_stats(x, m):
    rows = []
    sub = []
    wins = []
    for k in [
        "changed",
        "low24",
        "high10",
        "newWin",
        "newLoss",
        "changed13",
        "A",
        "B_changed",
    ]:
        f, alt = m[k]
        v = x[f & x.source.eq("JRDB")].set_index("race_id")
        b = x[alt].set_index("race_id").loc[v.index]
        assert b.decision.equals(v.decision)
        for col in "d_rank mean d_p rank_max cv market market_rank low evD consensus_ev p_run_pick rr_pick n_history prev_finish previous_gap previous_end last3_seconds_back last3_top3end last3_near last3_late_edge trip_change previous_days_ago p_reach reach_avg p_cleared p_run_sustained p_run_burst p_late_fastest p_run_total p_run_route_win p_late_combined s3 s4 edge rank_end deficit real_finish final paid".split():
            t = (v[col] - b[col]).dropna()
            if not len(t):
                continue
            lo, hi = ci(v.loc[t.index], t)
            rows.append(
                dict(
                    group=k,
                    feature=col,
                    n=len(t),
                    orig=b.loc[t.index, col].mean(),
                    dest=v.loc[t.index, col].mean(),
                    delta=t.mean(),
                    left=b.loc[t.index, col].median(),
                    right=v.loc[t.index, col].median(),
                    gt=t.gt(0).sum(),
                    lt=t.lt(0).sum(),
                    lo=lo,
                    hi=hi,
                )
            )
        for label, t in [("orig", b), ("dest", v)]:
            for p in ["mean", "d_p", "market"]:
                prob = np.array([1.0])
                for z in t[p]:
                    prob = np.convolve(prob, [1 - z, z])
                sub.append(
                    dict(
                        group=k,
                        choice=label,
                        estimate=p,
                        n=len(t),
                        expected=t[p].sum(),
                        actual=t.win.sum(),
                        zero=prob[0],
                        atleast=prob[int(t.win.sum()) :].sum(),
                    )
                )
        for rule, flag in dict(
            fast=v.p_late_fastest.gt(b.p_late_fastest),
            market=v.market.gt(b.market),
            avg=v["mean"].gt(b["mean"]),
            stable=v.cv.lt(b.cv),
            prior=v.last3_seconds_back.lt(b.last3_seconds_back),
            stake=v.consensus_ev.lt(1),
            late=v.p_run_sustained.gt(b.p_run_sustained),
            early=v.p_reach.gt(b.p_reach),
            d4=v.d_rank.eq(4),
            fav5=v.market_rank.le(5),
            beyond5=v.rr_pick.gt(5),
            negative=v.ahead.le(0),
            turf=v.track_code.eq(1),
            long=v.distance.gt(1400),
            first=v.class_name.eq("1勝"),
        ).items():
            for yes, q in [(True, flag), (False, ~flag)]:
                w = v[q]
                if not len(w):
                    continue
                wins.append(
                    dict(
                        group=k,
                        condition=rule,
                        yes=yes,
                        n=len(w),
                        wins=w.win.sum(),
                        roi=w.paid.mean(),
                        original=b[q].paid.mean(),
                        top3=w.placed.sum(),
                    )
                )
    return dict(
        pairs=pd.DataFrame(rows), chance=pd.DataFrame(sub), splits=pd.DataFrame(wins)
    )


def main():
    check(OUT / "result.json")
    x = add_history(pd.read_parquet(OUT / "settled.parquet"))
    x.to_parquet(OUT / "analysis.parquet", index=False)
    m = choices(x)
    rows = []
    daily = []
    for k, (flag, alt) in m.items():
        for src in ["JRDB", "JRA"]:
            a = x[flag & x.source.eq(src)]
            for per, t in periods(a, True):
                if not len(t):
                    continue
                extra = compare(t, x[alt]) if alt is not None else {}
                rows.append(dict(rule=k, source=src, period=per, **metrics(t), **extra))
            for dt, g in a.groupby("race_date"):
                daily.append(
                    dict(
                        rule=k,
                        source=src,
                        date=dt,
                        n=len(g),
                        hits=g.win.sum(),
                        paid=g.paid.sum(),
                        net=(g.paid - 100).sum(),
                    )
                )
    out = dict(scores=pd.DataFrame(rows), daily=pd.DataFrame(daily), **pair_stats(x, m))
    for k, t in out.items():
        t.to_csv(OUT / (k + ".csv"), index=False)
    save(
        "analysis",
        [
            Path(__file__),
            OUT / "result.json",
            OUT / "analysis.parquet",
            *[OUT / (k + ".csv") for k in out],
        ],
    )


if __name__ == "__main__":
    main()
