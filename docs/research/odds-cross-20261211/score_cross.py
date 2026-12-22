"""Same-horse, same-quote replay, including empty cells and holdout periods."""

from pathlib import Path

import numpy as np
import pandas as pd
import select_cross as c

a, s, ev, OUT = c.a, c.s, c.a.ev, c.OUT


def metrics(t, days=None, w=None):
    d = a.score(t, days, w)
    for key in ("roi_ci", "net_ci"):
        d[key + "_low"], d[key + "_high"] = d.pop(key, None) or (None, None)
    if len(t):
        d.update(
            mean_pop=t.market_rank.mean(),
            same_pair_pct=100 * t.overlap2.eq(2).mean(),
            votes6_pct=100 * t.shape_votes.ge(6).mean(),
            stable8_pct=100 * t.cv.le(0.08).mean(),
            no_best_day_net=d["net_no_best_day"],
        )
    return d


def masks(z, design):
    g = c.grid(z)
    rules = {key: z[key] for key in ["prior166", "prior233", "focus", "fresh", "add"]}
    for k, flag in g["focus"].items():
        rules["two." + k] = flag
        rules["outside166." + k] = flag & ~z.prior166
    for name, flag in {
        "pair": z.overlap2.eq(2),
        "pair_diff": z.overlap2.ne(2),
        "split": z.shape_votes.lt(6),
        "consensus": z.shape_votes.ge(6),
        "stable": z.cv.le(0.08),
        "volatile": z.cv.gt(0.08),
        "top12": z.d_rank.le(2),
        "third": z.d_rank.eq(3),
        "middle": z.d_ev.gt(1.5),
        "low": z.d_ev.le(1.5),
    }.items():
        rules["two." + name] = z.focus & flag
    for which, col in [("", "ms"), ("_lo", "ms_lo"), ("_hi", "ms_hi")]:
        library = g if not which else c.grid(z, col)
        for family, spec in design["choices"].items():
            key = spec["pick"]
            rules["chosen_" + family + which] = (
                library[family][key] if key else pd.Series(False, index=z.index)
            )
    rules["filtered_novel"] = rules["chosen_focus"] & ~z.prior166
    rules["filtered_union"] = z.prior166 | rules["chosen_focus"]
    rules["expanded"] = z.prior233 | rules["chosen_fresh"]
    rules["filtered_expanded"] = rules["filtered_union"] | rules["chosen_fresh"]
    for flag in rules.values():
        assert not (flag & ~z["add"]).any()
    rules["D"] = z.D
    for key in [
        "focus",
        "chosen_focus",
        "prior233",
        "filtered_union",
        "expanded",
        "filtered_expanded",
    ]:
        rules["D+" + key] = z.D | rules[key]
    return rules


def grid_scores(t, library, info):
    for family, candidates in library.items():
        for key, flag in candidates.items():
            u = t[flag.loc[t.index]]
            yield dict(
                **info,
                family=family,
                rule=key,
                n=len(u),
                hits=u.win.sum(),
                races=u.race_id.nunique(),
                net=(u.paid - 100).sum(),
                roi=u.paid.mean(),
            )


def cross(t, info, profiles, groups):
    for i, model in c.NAMES.items():
        for j, market in c.NAMES.items():
            cell = t[t["shape"].eq(i) & t.ms.eq(j)]
            ident = dict(**info, model=model, market_shape=market)
            top = cell[cell.d_rank.le(5)]
            one = cell.drop_duplicates("race_id")
            wins = cell[cell.win]
            assert len(one) == len(wins)
            p = dict(races=len(one), runners=len(cell), pair_n=one.overlap2.eq(2).sum())
            if len(one):
                p.update(a.profile(cell))
                p.update(
                    mean_display=100 * top.d_ev.mean(),
                    market_top3=100 * wins.market_rank.le(3).mean(),
                    model_top2=100 * wins.avg_rank.le(2).mean(),
                    market_top2=100 * wins.market_rank.le(2).mean(),
                )
            profiles.append(dict(**ident, **p))
            extra = cell[cell["add"]]
            for rule, subset in {
                "D": cell[cell.D],
                "extra": extra,
                "top": extra[extra.d_rank.le(3)],
                "back": extra[extra.d_rank.gt(3)],
                "fresh": cell[cell.fresh],
            }.items():
                groups.append(
                    dict(**ident, pool=rule, segment="all", **metrics(subset))
                )
            if info["period"] == "all":
                for pool, subset in [
                    ("top5", top),
                    ("extra", extra),
                    ("top", extra[extra.d_rank.le(3)]),
                ]:
                    for key, u in a.slices(subset):
                        if key == "all" and pool != "top5":
                            continue
                        groups.append(
                            dict(**ident, pool=pool, segment=key, **metrics(u))
                        )
                    for pos in range(1, 6):
                        for label, lo, hi in [
                            ("low", 1.2, 1.5),
                            ("mid", 1.5, 2),
                            ("high", 2, np.inf),
                        ]:
                            if pool != "extra":
                                continue
                            u = subset[
                                subset.d_rank.eq(pos)
                                & subset.d_ev.gt(lo)
                                & subset.d_ev.le(hi)
                            ]
                            groups.append(
                                dict(
                                    **ident,
                                    pool=pool,
                                    segment=f"rank{pos}.{label}",
                                    **metrics(u),
                                )
                            )


def main():
    z, y = c.load()
    design = s.prev.read(OUT / "selection.json")
    assert c.select(z, y) == design
    library = c.grid(z)
    rules = masks(z, design)
    data = pd.concat([z, y], axis=1)
    profiles, groups, scores, grid, daily = [], [], [], [], []
    for source, panel in data.groupby("source"):
        for period, t in ev.subsets(panel):
            if t.empty:
                continue
            info = dict(source=source, period=period)
            days = sorted(t.race_date.unique())
            main_period = period in ("all", "early", "later")
            w = ev.weights(len(days)) if main_period else None
            if main_period:
                cross(t, info, profiles, groups)
                grid.extend(grid_scores(t, library, info))
            for rule, flag in rules.items():
                u = t[flag.loc[t.index]]
                scores.append(dict(**info, rule=rule, **metrics(u, days, w)))
                if period == "all" and rule in [
                    "D",
                    "focus",
                    "chosen_focus",
                    "filtered_novel",
                    "chosen_fresh",
                    "prior233",
                    "expanded",
                    "filtered_union",
                    "filtered_expanded",
                ]:
                    part = u.groupby("race_date").agg(
                        n=("paid", "size"), paid=("paid", "sum"), hits=("win", "sum")
                    )
                    part = part.reindex(days, fill_value=0)
                    daily.append(
                        part.assign(
                            source=source, rule=rule, net=part.paid - 100 * part.n
                        ).reset_index()
                    )
    out = pd.DataFrame(scores)
    jr = out.query('source=="JRDB" and period=="all"').set_index("rule")
    for key, n, net in [
        ("D", 151, 18460),
        ("focus", 76, 3140),
        ("prior166", 166, 6570),
        ("prior233", 233, 8280),
    ]:
        assert jr.loc[key, "n"] == n and jr.loc[key, "net"] == net
    for key in (
        "prior233",
        "expanded",
        "filtered_union",
        "filtered_expanded",
        "focus",
        "chosen_focus",
    ):
        for value in ("n", "net", "hits"):
            assert jr.loc["D+" + key, value] == jr.loc["D", value] + jr.loc[key, value]
        assert (
            jr.loc["D+" + key, "races"]
            == jr.loc["D", "races"] + jr.loc[key, "new_races"]
        )
    races = data.drop_duplicates("race_id")[
        [
            "source",
            "race_id",
            "race_date",
            "decision",
            "field_n",
            "model",
            "market_shape",
            "shape_votes",
            "overlap2",
            *[f"avg{i}" for i in c.NAMES],
            *[f"q{i}" for i in c.NAMES],
        ]
    ]
    tickets = data[data.D | data["add"]].copy()
    for k, flag in rules.items():
        tickets[k] = flag.loc[tickets.index]

    def save(name, frame):
        pd.DataFrame(frame).to_csv(
            OUT / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.9f",
        )

    for name, frame in dict(
        profiles=profiles,
        cells=groups,
        scores=out,
        grid=grid,
        daily=pd.concat(daily),
        races=races,
        tickets=tickets,
    ).items():
        save(name, frame)
    s.prev.write(
        OUT / "manifest.json",
        dict(
            hashes={
                p.name: a.sha(p)
                for p in [
                    Path(__file__),
                    OUT / "selection.json",
                    *sorted(OUT.glob("*.csv")),
                ]
            }
        ),
    )


if __name__ == "__main__":
    main()
