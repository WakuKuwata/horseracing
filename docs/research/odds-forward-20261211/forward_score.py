"""Evaluate predictions and ticket rules separately on the same prior-position cohort."""

from pathlib import Path

import evaluate_maiden as em
import forward_select as c
import numpy as np
import pandas as pd
from forward_fit import OUT, check, f, record, s, sc


def masks(z, tests):
    plan = s.eh.read(OUT / "selection.json")
    choices = plan["choices"]
    keep = {}
    for k, key in choices.items():
        keep[k] = z.index.isin(tests[key]) if key else z.low.isna() & False
    for suffix in ("", "_stable"):
        for label, fams in dict(
            group47=["over47", "short47"],
            group13=["over13", "short13"],
            combined=list(c.families(z)),
        ).items():
            b = np.logical_or.reduce([keep[k + suffix] for k in fams])
            keep[label + suffix] = z.index.isin(c.choose(z, b))
    mask = z.fresh47 & z.low.between(3, 20)
    for k, b in dict(
        primary_base=mask,
        primary_front=mask & z.p_switch.ge(0.25),
        primary_hold=mask & z.p_hold.ge(0.12),
        primary=mask & z.main,
        primary_maiden=mask & z.main & z.maiden_race,
        primary_short=mask & z.main & z.short,
        primary_over=mask & z.main & ~z.short,
        old_pos=mask & z.pos.ge(0.25) & z.p_hold.ge(0.12),
    ).items():
        keep[k] = z.index.isin(c.choose(z, b))
    for k, key in choices.items():
        if key is None or k.endswith("stable"):
            continue
        fam, *terms = key.split(".")
        m = c.families(z)[fam]
        move, hold, price, rule = [g[n] for g, n in zip(c.gates(z), terms, strict=True)]
        for label, b in dict(
            no_move=m & hold & price & rule,
            no_hold=m & move & price & rule,
            base=m & price & rule,
            apply_maiden=m & move & hold & price & rule & z.maiden_race,
        ).items():
            keep[k + "_" + label] = z.index.isin(c.choose(z, b))
        assert (
            z.index.isin(c.choose(z, m & move & hold & price & rule)) == keep[k]
        ).all()
    for k, a in keep.items():
        assert z.loc[a, "unused_forward"].all() and z.loc[a, "race_id"].is_unique, k
    return pd.DataFrame(keep, index=z.index)


def prof(a):
    x = a[a.early.notna()]
    v = x[x.converted]
    b = x[~x.converted]
    return dict(
        n=len(a),
        observed=len(x),
        races=a.race_id.nunique(),
        p_switch=x.p_switch.mean(),
        prior=x.pos.mean(),
        neutral=x.neutral_switch.mean(),
        fronts=len(v),
        actual=x.converted.mean(),
        wins=int(a.win.sum()),
        front_wins=int(v.win.sum()),
        back_wins=int(b.win.sum()),
        hold_pred=v.p_hold.mean(),
        hold_actual=v.win.mean(),
        back_rate=b.win.mean(),
        hold_all=a.p_hold.mean(),
        d_prob=a.d_p.mean(),
        mix=a.mix.mean(),
        hit=a.win.mean(),
        roi=a.paid.mean(),
    )


def extend(a, days, w):
    m = em.big(a, days, w)
    m.pop("miss", None)
    return {**m, **prof(a)}


def richer(t):
    sub = t[t.unused_forward]
    return dict(
        all=t,
        new=sub,
        maiden=sub[sub.maiden_race],
        rest=sub[~sub.maiden_race],
        middle=sub[sub.midrank],
        short=sub[sub.short],
        over=sub[~sub.short],
        old52=t[t.old52],
        old_control=t[t.old_control],
        old_long=t[t.old_long],
        old99=t[t.old99],
    )


def skill(t, days, w):
    for pool, u in richer(t).items():
        x = u[u.early.notna()]
        for task, p, bench, r, y in [
            (
                "entry",
                "p_switch",
                [
                    "neutral_switch",
                    "pos",
                    "without_change",
                    "without_draw",
                    "without_course",
                    "without_rivals",
                ],
                x,
                "converted",
            ),
            ("hold", "p_hold", ["d_p", "mix"], x[x.converted], "win"),
            ("win", "mix", ["d_p", "market"], u, "win"),
        ]:
            if not len(r):
                continue
            for b in bench:
                loss = (r[p] - r[y]) ** 2
                ref = (r[b] - r[y]) ** 2
                ci = [None, None]
                if w is not None and r.race_date.nunique() >= 15:
                    daily = (
                        (ref - loss)
                        .groupby(r.race_date)
                        .agg(["size", "sum"])
                        .reindex(days, fill_value=0)
                    )
                    ci = np.quantile(
                        (w @ daily["sum"].values) / (w @ daily["size"].values),
                        [0.025, 0.975],
                    )
                yield dict(
                    pool=pool,
                    task=task,
                    baseline=b,
                    n=len(r),
                    ref=ref.mean(),
                    score=loss.mean(),
                    gain=ref.mean() - loss.mean(),
                    lo=ci[0],
                    hi=ci[1],
                )


def diagnostics(t):
    for k, u in richer(t).items():
        if u.empty:
            continue
        yield dict(pool=k, axis="all", level="all", **prof(u))
        for axis, vals in dict(
            switch_prob=pd.cut(
                u.p_switch, [0, 0.1, 0.2, 0.25, 0.35, 0.5, 1], right=False
            ),
            hold_prob=pd.cut(u.p_hold, [0, 0.05, 0.12, 0.2, 0.3, 1], right=False),
            draw=pd.cut(u.draw, [-1, 0.333, 0.666, 2]),
            distance=np.sign(u.cut),
            track=u.switch,
            turn=u.rotation,
            lane=u.lane,
            rivals=pd.cut(u.other_fast, [-1, 1, 3, 5, 19]),
            last=pd.cut(u.prev_position, [3, 5, 7, 10, 20]),
            gain=u.adv.ge(0.05),
            rank=pd.cut(u.d_rank, [0, 3, 5, 7, 20]),
            positioned=u.main,
            has_front=u.past_history_front.gt(0),
            front_case=u.p_switch.ge(0.25).astype(int) * 2
            + u.p_hold.ge(0.12).astype(int),
            surface=u.dirt,
            stretch=u.cut.lt(0) & u.prev_position.le(7),
            same_layout=u.bend.floordiv(10).eq(u.rotation),
        ).items():
            for val, b in u.groupby(vals, observed=True):
                yield dict(pool=k, axis=axis, level=str(val), **prof(b))


def load():
    check(OUT / "selection.json")
    z, y, log = c.data()
    tests = c.grid(z)
    flags = masks(z, tests)
    assert not set(flags) & set(z)
    t = pd.concat([z, y, flags], axis=1)
    obs = pd.read_parquet(sc.r.q.OUT / "observed.parquet")
    t = t.merge(
        obs[f.key + ["placed", "final_corner", "early", "finish"]],
        on=f.key,
        how="left",
        validate="1:1",
    )
    assert t.finish.eq(1).eq(t.win).all()
    t["converted"] = t.early.between(1, 3)
    t["enhanced"] = t.mix
    t["reference"] = t.d_p
    t["pushwin"] = t.win & t.final_corner.le(3)
    t["top_loss"] = np.nan
    return t, flags, tests


def main():
    t, flags, tests = load()
    rows, acc, diag, trials, daily = [], [], [], [], []
    for src, a in t.groupby("source"):
        for period, u in em.e.sd.et.periods(a):
            if u.empty or period == "forward":
                continue
            identity = dict(source=src, period=period)
            core = period in ["early", "later", "all"]
            days = sorted(u.race_date.unique())
            w = em.e.sd.ev.weights(len(days)) if core else None
            if core:
                acc.extend(dict(**identity, **q) for q in skill(u, days, w))
                diag.extend(dict(**identity, **q) for q in diagnostics(u))
                for k, i in tests.items():
                    v = u.loc[u.index.intersection(i)]
                    trials.append(dict(**identity, rule=k, **em.summarize(v)))
            for k in flags:
                v = u[u[k]]
                rows.append(dict(**identity, rule=k, **extend(v, days, w)))
                if period == "all":
                    d = v.groupby("race_date").paid.agg(["size", "sum"]).reset_index()
                    d["net"] = d["sum"] - 100 * d["size"]
                    daily.append(d.assign(source=src, rule=k))
    cols = "source race_id race_date decision venue surface distance class_name horse_id horse_number frame draw rotation lane card d_rank market_rank low d_ev d_p pos prev_code prev_day known_at prev_position prev_end prev_meters prev_surface cut switch other_fast inside_ratio outside_ratio fit_near past_history_front neutral_switch p_switch adv p_hold p_back joint mix score unused_forward old52 old_control old_long old99".split()
    names = cols + list(flags)
    t[names].to_csv(OUT / "pregame.csv.gz", index=False)
    sel = t[flags.any(axis=1) | t.old52 | t.old99][
        names + ["early", "final_corner", "finish", "win", "paid", "refund"]
    ]
    t.to_parquet(OUT / "replay.parquet", index=False)
    files = []
    for k, a in dict(
        scores=rows,
        accuracy=acc,
        profiles=diag,
        grid=trials,
        daily=pd.concat(daily),
        tickets=sel,
    ).items():
        path = OUT / (k + ".csv")
        pd.DataFrame(a).to_csv(path, index=False, encoding="utf-8-sig")
        files.append(path)
    record(
        "result.json",
        [
            Path(__file__),
            Path(em.__file__),
            OUT / "selection.json",
            OUT / "replay.parquet",
            OUT / "pregame.csv.gz",
            sc.r.q.OUT / "observed.parquet",
            *files,
        ],
    )


if __name__ == "__main__":
    main()
