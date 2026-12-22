"""Accuracy, diagnostic slices and winner redistribution by adverse favorite state."""

from pathlib import Path

import numpy as np
import pandas as pd
from transfer_fit import OUT, check, save
from transfer_score import bootstrap, load, periods


def summarize(x, meta):
    f = x[x.isfav & x.f_state.ge(0)]
    forward = f.f_leading.eq(1)
    slices = dict(
        all=f.isfav,
        front=forward,
        back=~forward,
        back_actual=f.f_back,
        kept=forward & ~f.f_back,
        duel=f.f_duel,
        not_duel=~f.f_duel,
        risk_high=f.risk.ge(0.15),
        risk_low=f.risk.lt(0.15),
        risk_top=f.risk.ge(0.25),
        spent_high=f.p_spent.ge(0.025),
        spent_low=f.p_spent.lt(0.025),
        rear_high=f.p_lost.ge(0.15),
        rear_low=f.p_lost.lt(0.15),
    )
    for k, m in dict(
        close=f.f_matched.ge(2),
        fast=f.f_rival_fast.ge(4),
        inside=f.f_draw.le(0.33),
        out=f.f_draw.ge(0.67),
        short=f.short,
        dirt=f.track_code.eq(2),
        lowD=f.f_d_rank.gt(1),
        drain=f.f_drain.ge(0.15),
        strong=f.f_low.le(2.5),
        clash=f.f_clash.ge(0.3),
        habit=f.f_habit.ge(0.67),
        new=f.role_runs.le(2),
        weak=f.f_d_p.lt(f.f_market),
        hurry=f.f_recent_pos.le(0.15),
        shorter=f.f_trip_change.le(-200),
        longer=f.f_trip_change.ge(200),
        pressure=f.f_rail_pressure.ge(3),
        actual_duel=f.f_duel,
        actual_clash=f.f_fight.eq(1),
        moved=f.f_back,
    ).items():
        slices["front_" + k] = forward & m
        slices["front_no_" + k] = forward & ~m
    for name, mask in slices.items():
        a = f[mask]
        if not len(a):
            continue
        yield dict(
            **meta,
            group=name,
            n=len(a),
            wins=int(a.win.sum()),
            win=a.win.mean(),
            D=a.d_p.mean(),
            market=a.market.mean(),
            roi=a.paid.mean(),
            misses=int(a.f_state.eq(1).sum()),
            burns=int(a.f_state.eq(2).sum()),
            events=int(a.event.sum()),
            rate=a.event.mean(),
            pred=a.risk.mean(),
            back=a.f_back.mean(),
            duel=a.f_duel.mean(),
            fade=a.f_fade.mean(),
            spent=a.f_state.eq(2).mean(),
            pred_spent=a.p_spent.mean(),
            other=a.f_state.eq(3).mean(),
            favorite=a.p_hold.mean(),
        )


def redistribution(x, meta):
    other = x[~x.isfav & x.f_state.gt(0)]
    for name, b in dict(
        lost=other.f_state.eq(1),
        spent=other.f_state.eq(2),
        adverse=other.event,
        ordinary=other.f_state.eq(3),
        ordinary_front=other.f_state.eq(3) & other.f_leading.eq(1),
        ordinary_duel=other.f_state.eq(3) & other.f_duel,
        ordinary_high=other.f_state.eq(3) & other.risk.ge(0.15),
    ).items():
        u = other[b]
        if not len(u):
            continue
        n = u.race_id.nunique()
        for k, m in dict(
            all=u.d_rank.gt(0),
            m2=u.market_rank.eq(2),
            m23=u.market_rank.between(2, 3),
            Dtop=u.d_rank.le(3),
            Dmid=u.d_rank.between(4, 7),
            Dlow=u.d_rank.ge(8),
            early=u.fast,
            pocket=u.likely.eq(2),
            late=u.likely.ge(3),
            actual_front=u.role.isin([0, 1]),
            inner=u.draw_diff.lt(0),
            quicker=u.speed_diff.lt(-0.1),
            further=u.recent_pos.sub(u.f_recent_pos).gt(0.18),
            safe=u.drain.le(0.15),
            improve=u.delta.ge(0.005),
            lose=u.delta.le(-0.005),
            top_pick=u.conditional.groupby(u.race_id)
            .rank(method="first", ascending=False)
            .eq(1),
            max_delta=u.delta.groupby(u.race_id)
            .rank(method="first", ascending=False)
            .eq(1),
        ).items():
            a = u[m]
            yield dict(
                **meta,
                state=name,
                group=k,
                n=n,
                starts=len(a),
                hits=int(a.win.sum()),
                share=a.win.sum() / n,
                market=a.q_market.sum() / n,
                D=a.q_d_p.sum() / n,
                base=a.plain.sum() / n,
                normal=a.normal.sum() / n,
                adverse=a.conditional.sum() / n,
                behind=a.behind.sum() / n,
                duel=a.duel.sum() / n,
            )


def diag(x, meta):
    f = x[x.isfav & x.f_state.ge(0)]
    for name, p, y, ref in [
        ("event", f.risk, f.event, 0.1),
        ("lost", f.p_lost, f.f_state.eq(1), 0.1),
        ("spent", f.p_spent, f.f_state.eq(2), 0.01),
        ("hold_market", f.p_hold, f.win, f.market),
        ("hold_D", f.p_hold, f.win, f.d_p),
    ]:
        if not len(f):
            continue
        y = y.astype(float)
        diff = (y - ref) ** 2 - (y - p) ** 2
        lo, hi = bootstrap(f, diff)
        ranks = p.rank()
        auc = (
            (ranks[y.eq(1)].sum() - y.sum() * (y.sum() + 1) / 2)
            / (y.sum() * (len(y) - y.sum()))
            if 0 < y.sum() < len(y)
            else np.nan
        )
        yield dict(
            **meta,
            task=name,
            n=len(f),
            pred=p.mean(),
            obs=y.mean(),
            score=((y - p) ** 2).mean(),
            gain=diff.mean(),
            lo=lo,
            hi=hi,
            auc=auc,
        )
    for tag, g in dict(
        all=x,
        adverse=x[x.event],
        lost=x[x.f_state.eq(1)],
        spent=x[x.f_state.eq(2)],
        normal=x[x.f_state.eq(3)],
        loss=x[x.f_state.gt(0)],
        front=x[x.f_state.gt(0) & x.f_leading.eq(1)],
    ).items():
        if not len(g):
            continue
        if tag == "all":
            candidates = "combined baseline joint_win neutral d_p market".split()
            primary = "combined"
        else:
            g = g[~g.isfav].copy()
            g["oracle"] = np.select(
                [g.f_state.eq(1), g.f_state.eq(2)], [g.behind, g.duel], default=g.normal
            )
            g["avg"] = g.combined / (1 - g.p_hold)
            candidates = "oracle avg conditional normal plain q_d_p q_market if_fail q_direct".split()
            primary = "conditional" if tag in ["adverse", "lost", "spent"] else "avg"
        w = g[g.win]
        for k in candidates:
            a = g.sort_values(
                [k, "horse_number"], ascending=[False, True]
            ).drop_duplicates("race_id")
            log = -np.log(w[k])
            diff = log + np.log(w[primary])
            lo, hi = bootstrap(w, diff)
            yield dict(
                **meta,
                task=tag + "_" + k,
                n=len(w),
                score=log.mean(),
                gain=diff.mean(),
                lo=lo,
                hi=hi,
                obs=a.win.mean(),
                hits=int(a.win.sum()),
                roi=a.paid.mean(),
            )


def main():
    check(OUT / "score.json")
    z, t = load()
    files = []
    for name, fun in dict(
        accuracy=diag, favorite=summarize, receiver=redistribution
    ).items():
        out = []
        for src, v in z.groupby("source"):
            for per, x in periods(v):
                if per not in ["all", "early", "later"]:
                    continue
                if len(x):
                    out.extend(fun(x, dict(source=src, period=per)))
        path = OUT / (name + ".csv")
        pd.DataFrame(out).to_csv(path, index=False)
        files.append(path)
    save("analysis", [Path(__file__), OUT / "score.json", *files])


if __name__ == "__main__":
    main()
