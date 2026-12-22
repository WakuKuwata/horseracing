"""Evaluate forecasts on entire fields and settle purchases separately by source."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_select import pick
from home_raw import KEY, check, s
from rider_score import ci, summary
from scipy.stats import rankdata
from swap_score import compare
from upset_fit import OUT, SW, save
from upset_select import grid


def periods(u):
    yield "all", u
    yield "early", u[u.year.lt(2024)]
    yield "later", u[u.year.ge(2024)]
    yield from ((str(y), v) for y, v in u.groupby("year"))


def load():
    check(OUT / "selection.json")
    a = pd.read_parquet(OUT / "decision.parquet")
    f = pd.read_parquet(OUT / "flags.parquet")
    assert f.equals(pd.DataFrame(dict(grid(a))))
    y = pd.read_parquet(
        SW / "settled.parquet",
        columns=KEY
        + "decision low source win paid refund dtop fav quote name s4 rank_end".split(),
    )
    u = a.merge(y, on=KEY + ["decision", "low", "source"], validate="1:1")
    assert u[KEY].equals(a[KEY])
    u["miss"] = u.groupby("race_id").win.transform("sum").astype(int)
    assert u.miss.isin([0, 1]).all()
    assert not u.loc[f.any(axis=1), "refund"].any()
    return u, f


def accuracy(t):
    r = t.drop_duplicates("race_id")
    w = t[t.miss.eq(1)]
    for name, p, c, j in [
        ("D", "base", "rest", "d_p"),
        ("learn", "upset", "share", "joint"),
        ("market", "market_rest", "market_share", "market"),
    ]:
        if w.empty:
            continue
        pp = r[p]
        y = r.miss
        n = y.sum()
        m = len(y) - n
        auc = (rankdata(pp)[y.eq(1)].sum() - n * (n + 1) / 2) / (n * m) if m else np.nan
        brier = (pp - y) ** 2
        ce = -np.log(w.loc[w.win, c])
        jbs = (t[j] - t.win.astype(int)) ** 2
        mid = t.mid
        yield dict(
            model=name,
            races=len(r),
            miss=n,
            observed=y.mean(),
            expected=pp.mean(),
            auc=auc,
            brier=brier.mean(),
            nll=-(y * np.log(pp) + (1 - y) * np.log1p(-pp)).mean(),
            conditional_nll=ce.mean(),
            conditional_top=w[pick(w, w.miss.eq(1), c)].win.mean(),
            conditional_47=w.loc[w.mid, "win"].sum() / n,
            predicted_47=w.loc[w.mid, c].sum() / n,
            joint_brier=jbs[mid].mean(),
            joint_rate=t.loc[mid, "win"].mean(),
            joint_p=t.loc[mid, j].mean(),
        )


def describe(t):
    for k, g in t.groupby(
        pd.cut(t.upset, [0, 0.25, 0.30, 0.35, 0.40, 0.45, 1]), observed=True
    ):
        r = g.drop_duplicates("race_id")
        yield dict(
            band=str(k),
            races=len(r),
            pred=r.upset.mean(),
            actual=r.miss.mean(),
            miss=r.miss.sum(),
            mid=g[g.mid].win.sum(),
            fav5=g[g.mid & g.fav5].win.sum(),
            others=g[~g.mid].win.sum(),
        )
    for k, f in {
        "all": t.mid,
        "market5": t.fav5,
        "lower": ~t.fav5,
        "both_first": t.top_cond & t.best_market,
        "market_only": ~t.top_cond & t.best_market,
        "learn_only": t.top_cond & ~t.best_market,
        "neither": ~t.top_cond & ~t.best_market,
        "ev100": t.ev.ge(1),
        "evlow": t.ev.lt(1),
        "gain": t.gain.gt(0),
        "no_gain": t.gain.le(0),
    }.items():
        for rank in [0, 4, 5, 6, 7]:
            v = t[t.mid & f & (t.d_rank.eq(rank) if rank else True)]
            if not len(v):
                continue
            w = v[v.miss.eq(1)]
            yield dict(
                band=k,
                rank=rank,
                races=v.race_id.nunique(),
                n=len(v),
                hits=v.win.sum(),
                roi=v.paid.mean(),
                rate=v.win.mean(),
                joint=v.joint.mean(),
                conditional_n=len(w),
                conditional_p=w.share.mean(),
                conditional_rate=w.win.mean(),
            )


def main():
    x, flags = load()
    x.to_parquet(OUT / "settled.parquet", index=False)
    results = []
    performance = []
    bands = []
    daily = []
    controls = []
    diffs = []
    for src, t in x.groupby("source"):
        for scope, field in dict(
            all=t, listed=t[t.listed], fresh=t[t.fresh], removed=t[~t.fresh]
        ).items():
            for period, v in periods(field):
                if not len(v):
                    continue
                performance.extend(
                    dict(source=src, scope=scope, period=period, **r)
                    for r in accuracy(v)
                )
            if scope in ["all", "fresh"]:
                bands.extend(
                    dict(source=src, scope=scope, **r) for r in describe(field)
                )
                r = field.drop_duplicates("race_id")
                w = field[field.win]
                for stage, v, d in [
                    ("miss_brier", r, (r.upset - r.miss) ** 2 - (r.base - r.miss) ** 2),
                    ("share_nll", w, np.log(w.rest / w.share)),
                    (
                        "joint_brier",
                        field[field.mid],
                        (
                            (field.joint - field.win.astype(int)) ** 2
                            - (field.d_p - field.win.astype(int)) ** 2
                        )[field.mid],
                    ),
                ]:
                    lo, hi = ci(v, d)
                    diffs.append(
                        dict(
                            source=src,
                            scope=scope,
                            stage=stage,
                            delta=d.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
        t = t[t.fresh]
        refs = {c: t[pick(t, t.mid, c)] for c in ["d_p", "market", "share", "combo"]}
        for name, flag in flags.items():
            g = t[flag.loc[t.index]]
            for period, v in periods(g):
                if not len(v):
                    continue
                results.append(
                    dict(
                        source=src,
                        rule=name,
                        period=period,
                        **summary(v, period in ["all", "early", "later"]),
                        miss=v.miss.sum(),
                        expected=v.joint.sum(),
                        quote_roi=v.quote.mean(),
                        fav5=v.fav5.sum(),
                        avg_share=v.share.mean(),
                        expected_miss=v.upset.mean(),
                        avg_market=v.market.mean(),
                        avg_ev=v.ev.mean(),
                        pred_race_hit=v.loc[v.miss.eq(1), "share"].sum(),
                    )
                )
            for dt, v in g.groupby("race_date"):
                daily.append(
                    dict(
                        source=src,
                        rule=name,
                        day=dt,
                        n=len(v),
                        hits=v.win.sum(),
                        paid=v.paid.sum(),
                        net=(v.paid - 100).sum(),
                    )
                )
            if len(g):
                for c, alt in refs.items():
                    controls.append(
                        dict(source=src, rule=name, control=c, **compare(g, alt))
                    )
    exports = dict(
        scores=results,
        accuracy=performance,
        bands=bands,
        daily=daily,
        controls=controls,
        deltas=diffs,
    )
    files = []
    for k, rows in exports.items():
        files.append(OUT / (k + ".csv"))
        pd.DataFrame(rows).to_csv(files[-1], index=False)
    save(
        "result",
        [Path(__file__), OUT / "selection.json", OUT / "settled.parquet", *files],
    )
    stats = pd.DataFrame(results)
    names = s.eh.read(OUT / "selection.json")["picks"] + ["miss35.popular"]
    print(
        stats[stats.rule.isin(names) & stats.period.isin(["all", "early", "later"])][
            ["source", "rule", "period", "n", "hits", "roi", "net"]
        ]
    )


if __name__ == "__main__":
    main()
