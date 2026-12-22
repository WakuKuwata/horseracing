"""Evaluate fixed selections, runner calibration and separately labelled post hoc contrasts."""

from pathlib import Path

import compare_cross as paired
import pandas as pd
import score_cross as sc
import select_horse as h

OUT, ev = h.OUT, sc.ev


def measures(t, days=None, w=None):
    d = sc.metrics(t, days, w)
    if not len(t):
        return d
    d.update(
        model_pct=100 * t["mean"].mean(),
        d_pct=100 * t.d_p.mean(),
        market_pct=100 * t.market.mean(),
        model_error=100 * (t["mean"].mean() - t.win.mean()),
        market_error=100 * (t.market.mean() - t.win.mean()),
        pair_agree=t.pair_agree.mean(),
        avg_rank=t.avg_rank.mean(),
        min_pct=100 * t.pmin.mean(),
        max_pct=100 * t.pmax.mean(),
        model_lead=100 * t.model_lead.mean(),
        market_lead=100 * t.market_lead.mean(),
        avg_abs_diff=100 * t["diff"].abs().mean(),
        outside233=(~t.prior233).sum(),
    )
    if w is not None:
        daily = (
            t.assign(me=t["mean"] - t.win, qe=t.market - t.win, count_rows=1)
            .groupby("race_date")[["me", "qe", "count_rows"]]
            .sum()
        )
        m, q, n = (w @ daily.reindex(days, fill_value=0).to_numpy(dtype=float)).T
        for name, a in [("model", m), ("market", q)]:
            interval = ev.ci(100 * ev.ratios(a, n))
            if interval:
                d[name + "_err_lo"], d[name + "_err_hi"] = interval
    return d


def rules(z, g, design):
    masks = {
        k: z[k]
        for k in ["focus", "prior59", "prior17", "prior166", "prior217", "prior233"]
    }
    for k, spec in design["choices"].items():
        masks["pick." + k] = (
            g[k][spec["pick"]] if spec["pick"] else pd.Series(False, index=z.index)
        )
    change = masks["pick.focus"]
    masks.update(
        selected_only=change & ~z.prior166,
        rotate=z.prior166 | change,
        expand=z.prior233 | masks["pick.new_two"],
        add_only=masks["pick.new_two"] & ~z.D_race,
    )
    for tag, m in h.signals(z).items():
        masks["focus." + tag] = z.focus & m
    for tag in h.ORDER:
        masks["order." + tag] = z.focus & z.order.eq(tag)
    for label, flag in {
        "third": z.d_rank.eq(3),
        "model_only": z.role.eq("model_only"),
        "other": z.role.eq("other"),
        "mid": z.d_ev.gt(1.5),
        "low": z.d_ev.le(1.5),
        "stable": z.cv.le(0.08),
        "volatile": z.cv.gt(0.08),
        "split": z.shape_votes.lt(6),
        "solid": z.shape_votes.ge(6),
        "narrow": z.rank_span.le(1),
        "wide": z.rank_span.gt(1),
        "gap5": z["diff"].ge(0.05),
        "gap_under5": z["diff"].lt(0.05),
        "same_shape": z.ms.eq(2),
        "not_same": z.ms.ne(2),
    }.items():
        masks["change." + label] = change & flag
    flip = z.two & z.order.eq("reverse")
    fav = flip & z.market_rank.eq(1)
    for pt in [0, 3, 5, 7, 10]:
        masks[f"post.fav{pt}"] = fav & (z.q1 - z.q2).gt(pt / 100)
    masks["post.opp5"] = flip & z.market_rank.eq(2) & (z.q1 - z.q2).gt(0.05) & ~z.D
    masks["post.keep1"] = z.focus & z.order.eq("only_first")
    masks["post.union"] = z.prior233 | masks["post.fav5"]
    masks["post.combo"] = masks["post.fav5"] | change
    masks["post.fav5new"] = masks["post.fav5"] & ~z.D_race
    assert not (masks["post.fav5"] & z.prior233).any()
    for key, flag in masks.items():
        assert not (flag & z.D).any(), key
    masks["D"] = z.D
    for k in [
        "pick.focus",
        "pick.new_two",
        "expand",
        "rotate",
        "post.union",
        "post.combo",
        "post.fav5",
    ]:
        masks["D+" + k] = masks[k] | z.D
    return masks


def categories(t):
    for tag, mask in {
        "model1": t.avg_rank.eq(1),
        "model2": t.avg_rank.eq(2),
        "model3": t.avg_rank.eq(3),
        "fav": t.market_rank.eq(1),
        "second": t.market_rank.eq(2),
        "both": t.role.eq("both"),
        "model_only": t.role.eq("model_only"),
        "market_only": t.role.eq("market_only"),
        "focus": t.focus,
        "focus_demoted": t.focus & t.role.eq("model_only"),
        "focus_other": t.focus & t.role.ne("model_only"),
    }.items():
        yield tag, t[mask]


def main():
    z, y = h.load()
    design = h.s.prev.read(OUT / "selection.json")
    assert design == h.select(z, y)
    g = h.grid(z)
    masks = rules(z, g, design)
    data = pd.concat(
        [z, y, pd.DataFrame({k: v for k, v in masks.items() if k not in z})], axis=1
    )
    result, calibration, grid, contrasts, daily = [], [], [], [], []
    for source, panel in data.groupby("source"):
        for period, t in ev.subsets(panel):
            if t.empty:
                continue
            ident = dict(source=source, period=period)
            days = sorted(t.race_date.unique())
            core = period in ("all", "early", "later")
            w = ev.weights(len(days)) if core else None
            if core:
                grid.extend(sc.grid_scores(t, g, ident))
                if w is not None:
                    for first, second in [
                        ("pick.focus", "focus"),
                        ("rotate", "prior233"),
                        ("expand", "prior233"),
                        ("post.union", "prior233"),
                    ]:
                        if t[first].sum() > 6 and t[second].sum() > 6:
                            contrasts.append(
                                dict(
                                    **ident, **paired.compare(t, days, w, first, second)
                                )
                            )
                for scope, f in [("all", t), ("two", t[t.two]), ("other", t[~t.two])]:
                    for order, u in [("untied", f[~f.tie]), *list(f.groupby("order"))]:
                        for name, part in categories(u):
                            calibration.append(
                                dict(
                                    **ident,
                                    scope=scope,
                                    order=order,
                                    role=name,
                                    race_count=u.race_id.nunique(),
                                    **measures(
                                        part, days, w if scope == "two" else None
                                    ),
                                )
                            )
                for role, u in t[t.two & ~t.tie & t.role.ne("other")].groupby("role"):
                    for label, flag in {
                        "diff_under5": u["diff"].abs().lt(0.05),
                        "diff5_10": u["diff"]
                        .abs()
                        .between(0.05, 0.10, inclusive="left"),
                        "diff10": u["diff"].abs().ge(0.10),
                        "cv8": u.cv.le(0.08),
                        "over8": u.cv.gt(0.08),
                        "pair6": u.pair_agree.ge(6),
                        "pair_lt6": u.pair_agree.lt(6),
                        "shape6": u.shape_votes.ge(6),
                        "shape_lt6": u.shape_votes.lt(6),
                        "unanimous": u.pair_votes.isin([0, 8]),
                        "mixed": u.pair_votes.between(1, 7),
                    }.items():
                        calibration.append(
                            dict(
                                **ident,
                                scope="two",
                                order=label,
                                role=role,
                                race_count=u[flag].race_id.nunique(),
                                **measures(u[flag], days, w),
                            )
                        )
            for rule in masks:
                u = t[t[rule]]
                result.append(dict(**ident, rule=rule, **measures(u, days, w)))
                if period == "all" and rule in [
                    "D",
                    "focus",
                    "prior233",
                    "pick.focus",
                    "pick.new_two",
                    "expand",
                    "rotate",
                    "post.fav5",
                    "post.union",
                ]:
                    q = (
                        u.groupby("race_date")
                        .agg(
                            hits=("win", "sum"),
                            n=("paid", "size"),
                            paid=("paid", "sum"),
                        )
                        .reindex(days, fill_value=0)
                    )
                    daily.append(
                        q.assign(
                            source=source, rule=rule, net=q.paid - 100 * q.n
                        ).reset_index()
                    )
    scores = pd.DataFrame(result)
    base = scores.query("source=='JRDB' and period=='all'").set_index("rule")
    for k, n, net in [
        ("D", 151, 18460),
        ("focus", 76, 3140),
        ("prior233", 233, 8280),
        ("prior217", 217, 9420),
    ]:
        assert (base.loc[k, "n"], base.loc[k, "net"]) == (n, net)
    for key in masks:
        if key.startswith("D+"):
            assert (
                base.loc[key, "races"]
                == base.loc["D", "races"] + base.loc[key[2:], "new_races"]
            )
            assert base.loc[key, "net"] == 18460 + base.loc[key[2:], "net"]
    cols = [
        "source",
        "race_date",
        "race_id",
        "decision",
        "horse_id",
        "horse_number",
        "model",
        "market_shape",
        "order",
        "role",
        "avg_rank",
        "market_rank",
        "d_rank",
        "d_gap",
        "mean",
        "market",
        "d_p",
        "diff",
        "low",
        "d_ev",
        "pmin",
        "pmax",
        "cv",
        "rank_span",
        "pair_votes",
        "shape_votes",
        "pair_agree",
        "model_lead",
        "market_lead",
        "pair_diff",
        "win",
        "refund",
        "paid",
        "D_race",
    ]
    detail = data[
        data.two
        & (
            data.avg_rank.le(3)
            | data.market_rank.le(3)
            | data.focus
            | data["pick.new_two"]
        )
    ]
    tickets = data[
        data.D | data["add"] | data.new_pool | data["post.fav0"] | data["post.opp5"]
    ]
    for name, frame in dict(
        scores=scores,
        calibration=calibration,
        grid=grid,
        paired=contrasts,
        daily=pd.concat(daily),
        runners=detail[
            cols + ["focus", "D", "pick.focus", "pick.new_two", "post.fav5"]
        ],
        tickets=tickets[cols + list(masks)],
    ).items():
        pd.DataFrame(frame).to_csv(
            OUT / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.9f",
        )
    h.s.prev.write(
        OUT / "hashes.json",
        {
            str(f): h.c.a.sha(f)
            for f in [
                Path(__file__),
                Path(sc.__file__),
                Path(paired.__file__),
                OUT / "selection.json",
                *sorted(OUT.glob("*.csv")),
            ]
        },
    )


if __name__ == "__main__":
    main()
