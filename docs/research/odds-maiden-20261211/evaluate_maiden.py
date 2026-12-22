"""Frozen replay and post-selection diagnostics. Output includes losers and zero bets."""

from pathlib import Path

import numpy as np
import pandas as pd
from select_maiden import OUT, check, data, e, f, families, gates, grid, one, save, sc


def load():
    check(OUT / "selection.json")
    z, y, _ = data()
    plan = sc.s.eh.read(OUT / "selection.json")
    rules = grid(z)
    keep = {}
    for fam, choice in plan["choices"].items():
        keep[fam] = z.index.isin(rules[choice]) if choice else z.race_id.isna()
    for name, b in [("over", ~z.short), ("short", z.short), ("all", z.d_rank.gt(0))]:
        m = z.unused_now & b
        fixed = m & z.midrank & z.d_ev.between(0.8, 1.5)
        for label, k in dict(
            primary=fixed & z.up.ge(0.005) & z.case,
            base=fixed,
            history=fixed & z.case,
            model=fixed & z.up.ge(0.005),
            combined=m & np.logical_or.reduce(list(keep.values())[:6]),
            combined47=m
            & (keep["over45"] | keep["short45"] | keep["over67"] | keep["short67"]),
        ).items():
            keep[name + "_" + label] = z.index.isin(one(z, k))
    for fam, choice in plan["choices"].items():
        if not choice:
            continue
        m = families(z)[fam]
        x, b, h = [
            v[name] for v, name in zip(gates(z), choice.split(".")[1:], strict=True)
        ]
        for label, k in dict(price=x, signal=x & b, history=x & h).items():
            keep[fam + "_" + label] = z.index.isin(one(z, m & k))
        for label, sort in [("D", "d_p"), ("base", "reference")]:
            keep[fam + "_" + label] = z.index.isin(one(z, m & x & b & h, sort))
        assert set(one(z, m & x & b & h)) == set(rules[choice])
    for flag in keep.values():
        assert z.loc[flag, "unused_now"].all() and z.loc[flag, "race_id"].is_unique
    for tag in ["old52", "old_control", "old_long", "old_long_base", "old_price"]:
        keep[tag] = z[tag]
    keep["first_only"] = z.index.isin(
        z[z.old52].sort_values("race_date").drop_duplicates("horse_id").index
    )
    keep["old_same"] = z.old_price & z.old_race
    keep["old_excluded"] = z.index.isin(
        one(
            z,
            ~z.free & z.short & z.r45 & z.d_ev.between(0.8, 1) & z.gain_win.ge(0.005),
            "rating",
        )
    )
    keep["long_control"] = z.old_long_base & ~z.race_id.isin(
        z.loc[z.old_long, "race_id"]
    )
    for j in range(1, 4):
        keep["old_top" + str(j)] = z.old_race & z.d_rank.eq(j)
    t = pd.concat(
        [z, y, pd.DataFrame({k: v for k, v in keep.items() if k not in z})], axis=1
    )
    obs = pd.read_parquet(sc.r.q.OUT / "observed.parquet")
    t = t.merge(
        obs[f.key + ["placed", "final_corner", "early", "finish"]],
        on=f.key,
        how="left",
        validate="1:1",
    )
    assert t.win.eq(t.finish.eq(1)).all()
    t["pushwin"] = t.win & t.final_corner.le(3)
    t["top_loss"] = ~(t.top & t.win).groupby(t.race_id).transform("max")
    return t, keep, rules


def summarize(a):
    n = len(a)
    net = int(a.paid.sum() - n * 100)
    return dict(
        n=n,
        hits=int(a.win.sum()),
        roi=a.paid.mean(),
        net=net,
        stress=net - int(a.paid.max() if n else 0),
    )


def big(a, days, w):
    base = summarize(a)
    if a.empty:
        return base
    daily = a.groupby("race_date").paid.agg(["sum", "size"])
    daily["net"] = daily["sum"] - 100 * daily["size"]
    ci = [None, None]
    if w is not None:
        full = daily.reindex(days, fill_value=0)
        costs = w @ full["size"].values
        values = (w @ full["sum"].values)[costs > 0] / costs[costs > 0]
        if len(values) > 9800:
            ci = np.quantile(values, [0.025, 0.975])
    return dict(
        **base,
        hit=a.win.mean(),
        days=len(daily),
        red=int((daily.net < 0).sum()),
        worst=int(daily.net.min()),
        no_best_day=base["net"] - int(daily.net.max()),
        zero_best=100 + base["stress"] / len(a),
        lo=ci[0],
        hi=ci[1],
        places=int(a.placed.sum()),
        push=int(a.pushwin.sum()),
        refunds=int(a.refund.sum()),
        miss=a.top_loss.mean(),
        quote=(a.low * a.win * 100 + 100 * a.refund).mean(),
        D=a.d_p.mean(),
        p=a.enhanced.mean(),
        market=a.market.mean(),
        ref=a.reference.mean(),
        price=a.low.mean(),
        display=a.d_ev.mean(),
    )


def accuracy(u, days, w):
    for label, x in dict(
        full=u,
        new=u[u.unused_now],
        over=u[u.unused_now & ~u.short],
        over47=u[u.unused_now & ~u.short & u.midrank],
        short=u[u.unused_now & u.short],
    ).items():
        if x.empty:
            continue
        for k in [
            "d_p",
            "reference",
            "enhanced",
            "no_rivals",
            "no_margin",
            "no_growth",
            "no_loss",
            "no_relief",
            "market",
        ]:
            v = (x[k] - x.win) ** 2
            delta = v - (x.enhanced - x.win) ** 2
            ci = [None, None]
            if w is not None:
                a = (
                    delta.groupby(x.race_date)
                    .agg(["sum", "size"])
                    .reindex(days, fill_value=0)
                )
                ci = np.quantile(
                    (w @ a["sum"].to_numpy()) / (w @ a["size"].to_numpy()),
                    [0.025, 0.975],
                )
            yield dict(
                pool=label,
                model=k,
                n=len(x),
                races=x.race_id.nunique(),
                brier=v.mean(),
                gain=delta.mean(),
                lo=ci[0],
                hi=ci[1],
                pred=x[k].mean(),
                actual=x.win.mean(),
            )


def main():
    t, flags, rules = load()
    scores, tests, acc = [], [], []
    for source, a in t.groupby("source"):
        for period, u in e.sd.et.periods(a):
            if u.empty or period == "forward":
                continue
            core = period in ("early", "later", "all")
            days = sorted(u.race_date.unique())
            w = e.sd.ev.weights(len(days)) if core else None
            ident = dict(source=source, period=period)
            if core:
                acc.extend(dict(**ident, **r) for r in accuracy(u, days, w))
                for k, b in rules.items():
                    tests.append(
                        dict(
                            **ident, rule=k, **summarize(u.loc[u.index.intersection(b)])
                        )
                    )
            for k in flags:
                scores.append(dict(**ident, rule=k, **big(u[u[k]], days, w)))
    rows = []
    for k in flags:
        a = (
            t[t[k]]
            .groupby(["source", "race_date"])
            .paid.agg(["sum", "size"])
            .reset_index()
        )
        a["net"] = a["sum"] - 100 * a["size"]
        a["rule"] = k
        rows.append(a)
    cols = [
        "source",
        "race_date",
        "race_id",
        "decision",
        "venue",
        "surface",
        "distance",
        "horse_id",
        "horse_number",
        "d_rank",
        "market_rank",
        "low",
        "d_p",
        "d_ev",
        "market",
        "gain_win",
        "history_runs",
        "prev_id",
        "past_day",
        "prev_finish",
        "prev_early",
        "prev_final_corner",
        "prev_distance",
        "prev_track_code",
        "prev_split_rank",
        "prev_delta_sec",
        "prev_others_held",
        "idm",
        "prev_idm",
        "before_top",
        "today_top",
        "winner_idm",
        "next_runs",
        "next_win",
        "next_place",
        "gap",
        "gap_km",
        "gap_second",
        "gap_step",
        "gap_speed",
        "idm_step",
        "idm_speed",
        "kick_step",
        "was_front",
        "high_pressure",
        "collapsed",
        "alone_fade",
        "duel",
        "fewer_fast",
        "shorter",
        "weaken",
        "relative_step",
        "reference",
        "enhanced",
        "up",
        "unused_now",
        "case",
        "close",
        "improve",
        "easier",
        "relief_front",
        "supported",
        "faster",
    ] + list(flags)
    t[cols].to_csv(OUT / "pregame.csv.gz", index=False)
    detail = t[t[list(flags)].any(axis=1)][
        cols
        + [
            "early",
            "final_corner",
            "finish",
            "win",
            "placed",
            "paid",
            "refund",
            "top_loss",
        ]
    ]
    detail.to_csv(OUT / "details.csv", index=False, encoding="utf-8-sig")
    t.to_parquet(OUT / "replay.parquet", index=False)
    files = [
        Path(__file__),
        OUT / "selection.json",
        OUT / "pregame.csv.gz",
        OUT / "details.csv",
        OUT / "replay.parquet",
        sc.r.q.OUT / "observed.parquet",
    ]
    for k, v in dict(
        scores=scores, grid=tests, accuracy=acc, daily=pd.concat(rows)
    ).items():
        path = OUT / (k + ".csv")
        pd.DataFrame(v).to_csv(path, index=False)
        files.append(path)
    save("evaluated.json", files)


if __name__ == "__main__":
    main()
