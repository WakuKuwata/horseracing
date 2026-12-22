"""Held-out calibration of positions, competition and the conditional winner distribution."""

from pathlib import Path

import numpy as np
import pandas as pd
from racesim_fit import OUT, check, store
from racesim_score import ci, load


def accuracy(a):
    x = a[a.complete]

    def err(k):
        return sum((x[k + str(i)] - x["actual" + str(i)]) ** 2 for i in range(5))

    def row(q, name, base, test):
        diff = base - test
        lo, hi = ci(q, diff)
        return dict(
            metric=name,
            n=len(q),
            base=base.mean(),
            model=test.mean(),
            gain=diff.mean(),
            lo=lo,
            hi=hi,
        )

    yield row(x, "area", err("want"), err("area"))
    y = x.actualfront
    yield row(x, "front", (x.wish_front - y) ** 2, (x.front - y) ** 2)
    yield row(x, "rank", (x.wish - x.midrank).abs(), (x.place - x.midrank).abs())
    q = a[a.fade.notna()]
    yield row(q, "fatigue", (q.fade - q.drain) ** 2, (q.fade - q.fatigue) ** 2)
    r = a[a.fav & a.early_known]
    yield row(r, "contest", (r.fight - r.clash) ** 2, (r.fight - r.contest) ** 2)
    q = a[a.fav & a.fav_event.notna() & a.prior_risk.notna()]
    yield row(
        q, "loss", (q.fav_event - q.prior_risk) ** 2, (q.fav_event - q.fav_loss) ** 2
    )
    w = a[a.win]
    for k in ["free", "held", "mix", "market", "d_p"]:
        yield row(w, "win_vs_" + k, -np.log(w[k]), -np.log(w.sim))
    v = w[w.fav_event.eq(1) & w.stable & w.prior_conditional.notna()]
    if len(v):
        for k in ["if_normal", "prior_conditional", "market", "d_p"]:
            p = v[k] if k.startswith(("if", "prior")) else v[k] / (1 - v["fav_" + k])
            yield row(v, "receiver_vs_" + k, -np.log(p), -np.log(v.if_bad))


def favs(z):
    a = z[z.fav]
    f = a[a.recent_pos.le(0.4) & a.fav_event.notna()]
    for name, b in dict(
        all=a,
        known=a[a.fav_event.notna()],
        front=f,
        pressure=f[f.displaced.ge(0.08)],
        free=f[f.displaced.lt(0.08)],
        busy=f[f.crowded.ge(0.4)],
        quiet=f[f.crowded.lt(0.4)],
        burn=a[a.spent.ge(0.025)],
        other=a[a.spent.lt(0.025)],
        high=f[f.loss.ge(0.3)],
        low=f[f.loss.lt(0.3)],
        dispute=a[a.fight_both.ge(0.02)],
        clear=a[a.fight_both.lt(0.02)],
        fav_change=a[a.change.lt(-0.003)],
        d_gain=a[a.advantage.ge(0.005)],
        actual_back=f[f.actualdrop.eq(1)],
        actual_kept=f[f.actualdrop.eq(0)],
        duel=a[a.actualduel.eq(1)],
        no_duel=a[a.actualduel.eq(0)],
    ).items():
        if not len(b):
            continue
        agg = {
            k: b[k].mean()
            for k in "requests crowded contest fight wish_front front actualfront displaced drop actualdrop fatigue fade duel actualduel burn actualburn loss event slot_cost fight_cost slot_gain fight_gain dtop_win win market d_p sim shared_front both_want".split()
        }
        yield dict(
            name=name,
            n=len(b),
            event_n=b.event.count(),
            fade_n=b.fade.count(),
            front_n=b.actualfront.count(),
            burn_n=b.actualburn.count(),
            roi=b.paid.mean(),
            winner_D=b.dtop_paid.mean(),
            **agg,
        )


def receivers(z):
    x = z[z.win & ~z.fav & z.fav_event.notna()]
    for name, b in dict(
        adverse=x[x.fav_event.eq(1)],
        normal=x[x.fav_event.eq(0)],
        rear=x[x.fav_actualdrop.eq(1)],
        spent=x[x.fav_actualburn.eq(1)],
        other_front=x[x.fav_event.eq(0) & x.fav_recent_pos.le(0.4)],
    ).items():
        if not len(b):
            continue
        yield dict(
            name=name,
            n=len(b),
            d1=int(b.dtop.sum()),
            dmid=int(b.d_rank.between(4, 7).sum()),
            dlong=int(b.d_rank.ge(8).sum()),
            m23=int(b.market_rank.between(2, 3).sum()),
            front=int(b.front.ge(0.30).sum()),
            safe=int(b.fatigue.le(0.15).sum()),
            gain=int(b.change.gt(0).sum()),
            transfer=int((b.stable & b.transfer.gt(0)).sum()),
            usable=int(b.stable.sum()),
            actualfront=b.actualfront.mean(),
        )
    g = z[z.fav_event.eq(1) & z.stable & ~z.fav & z.prior_conditional.notna()]
    for k in [
        "if_bad",
        "if_normal",
        "transfer",
        "d_p",
        "market",
        "prior_conditional",
        "sim",
    ]:
        b = g.sort_values([k, "horse_number"], ascending=[False, True]).drop_duplicates(
            "race_id"
        )
        yield dict(name="top_" + k, n=len(b), hits=int(b.win.sum()), roi=b.paid.mean())


def positions(z):
    a = z[z.complete].copy()
    for name, m in dict(
        all=a.d_rank.notna(),
        fav=a.fav,
        d_top=a.dtop,
        d_middle=a.d_rank.between(4, 7),
        both=a.fav | a.dtop,
        deep=a.d_rank.ge(8),
        heavy=a.displaced.ge(0.1),
        free=a.displaced.lt(0.03),
        congested=a.crowded.ge(0.50),
        uncrowded=a.crowded.lt(0.2),
        duel_high=a.duel.ge(0.2),
        duel_low=a.duel.lt(0.05),
        miss_high=a["drop"].ge(0.35),
        miss_low=a["drop"].lt(0.1) & a.recent_pos.le(0.4),
    ).items():
        b = a[m]
        if len(b):
            yield dict(
                name=name,
                n=len(b),
                fade_n=b.fade.count(),
                duel_n=b.actualduel.count(),
                **{
                    k: b[k].mean()
                    for k in "wish place midrank wish_front front actualfront displaced awarded fatigue fade duel actualduel slot_cost fight_cost change slot_gain fight_gain sim market d_p win".split()
                },
            )


def main():
    check(OUT / "score.json")
    z, flags = load()
    files = []
    for label, func in dict(
        accuracy=accuracy, favorite=favs, receiver=receivers, position=positions
    ).items():
        rows = []
        for source, a in z.groupby("source"):
            for pool, b in dict(
                all=a,
                strict=a[a.strict],
                both=a[a.both],
                agree=a[~a.different & a.ties.eq(1)],
                later=a[a.strict & a.year.ge(2024)],
                selected=a[a.race_id.isin(z[flags.selected].race_id)],
            ).items():
                if len(b):
                    rows.extend(dict(source=source, pool=pool, **d) for d in func(b))
        file = OUT / (label + ".csv")
        pd.DataFrame(rows).to_csv(file, index=False)
        files.append(file)
    store("analysis", [Path(__file__), OUT / "score.json", *files])


if __name__ == "__main__":
    main()
