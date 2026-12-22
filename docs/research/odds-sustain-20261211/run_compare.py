"""Matched races, sensitivity of profits to high payouts, and routes to wins."""

from pathlib import Path

import pandas as pd
from adapt_score import periods
from adapt_select import pick
from home_raw import check
from rider_score import ci, summary
from run_panel import OUT, save
from run_rules import masks


def main():
    check(OUT / "stress.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    old = pd.read_parquet(OUT / "old.parquet")
    m = masks(x)
    rows = []
    pairs = []
    daily = []
    detail = []
    for rule, mask in m.items():
        assert (
            x[mask].race_id.is_unique
            and x.loc[mask, "focus"].all()
            and x.loc[mask, "experience"].all()
        )
        for src in ["JRDB", "JRA"]:
            u = x[mask & x.source.eq(src)]
            for per, t in periods(u, True):
                if not len(t):
                    continue
                b = t[t.reach.eq(0)]
                rows.append(
                    dict(
                        source=src,
                        rule=rule,
                        period=per,
                        **summary(t, True),
                        rear=len(b),
                        special=t.specific.sum(),
                        relevant=t.route_ok.sum(),
                        only=t.paid.where(t.specific.eq(1), 0).mean(),
                        passed=b.win.sum(),
                        from_back=b.paid.sum(),
                        from_front=t[t.reach.eq(1)].paid.sum(),
                        best=b.fastest.sum(),
                        fastwin=b.loc[b.fastest.eq(1), "win"].sum(),
                        collapse=b.cleared.sum(),
                        collapsewin=b.loc[b.cleared.eq(1), "win"].sum(),
                        quote=t.quote.mean(),
                        d=t.d_p.mean(),
                        market=t.market.mean(),
                        estimate=t.p_run_total.mean(),
                        zero3=(t.paid.sum() - t.paid.nlargest(3).sum()) / len(t),
                    )
                )
            if not len(u) or rule.startswith("test_"):
                continue
            for per, t in periods(
                pd.concat([old[old.source.eq(src)], u], ignore_index=True)
            ):
                if not len(t):
                    continue
                assert t.race_id.is_unique
                rows.append(
                    dict(source=src, rule="old+" + rule, period=per, **summary(t, True))
                )
            for dt, t in u.groupby("race_date"):
                daily.append(dict(source=src, rule=rule, date=dt, **summary(t)))
            for col in [
                "d_rank",
                "class_name",
                "track_code",
                "hill",
                "wet",
                "straight_long",
                "reach",
                "fastest",
                "cleared",
                "route_ok",
                "burst",
                "sustained",
            ]:
                for key, t in u.groupby(col, dropna=False):
                    detail.append(
                        dict(
                            source=src,
                            rule=rule,
                            dimension=col,
                            level=key,
                            n=len(t),
                            hits=t.win.sum(),
                            rear=t.passwin.count(),
                            passed=t.passwin.sum(),
                            specific=t.specific.sum(),
                            roi=t.paid.mean(),
                            net=t.paid.sum() - 100 * len(t),
                        )
                    )
            field = x[x.race_id.isin(u.race_id)]
            for name, k in dict(
                D="d_p",
                market="market",
                old="p_late_combined",
                new="p_run_pick",
                quick="p_run_burst",
                stay="p_run_sustained",
                fastest="p_late_fastest",
                total="p_run_total",
            ).items():
                for scope, pool in dict(
                    rank47=field.focus & field.experience, all=field.d_rank.gt(0)
                ).items():
                    a = field[pick(field, pool, k)].set_index("race_id")
                    assert len(a) == len(u)
                    for per, t in periods(u):
                        if not len(t):
                            continue
                        t = t.set_index("race_id")
                        b = a.loc[t.index]
                        assert b.decision.equals(t.decision)
                        delta = t.paid - b.paid
                        lo, hi = ci(t, delta)
                        pairs.append(
                            dict(
                                source=src,
                                rule=rule,
                                period=per,
                                scope=scope,
                                metric=name,
                                same=t.horse_id.eq(b.horse_id).sum(),
                                gain=delta.mean(),
                                lower=lo,
                                upper=hi,
                                **summary(b),
                            )
                        )
    files = dict(
        scores=pd.DataFrame(rows),
        paired=pd.DataFrame(pairs),
        daily=pd.DataFrame(daily),
        detail=pd.DataFrame(detail),
    )
    for k, v in files.items():
        v.to_csv(OUT / (k + ".csv"), index=False)
    save(
        "compare",
        [
            Path(__file__),
            Path(__file__).with_name("run_rules.py"),
            OUT / "stress.json",
            *[OUT / (k + ".csv") for k in files],
        ],
    )


if __name__ == "__main__":
    main()
