"""Stratified replay of D, incremental tickets, and previously studied rules."""

from pathlib import Path

import evaluate as ev
import evaluate45
import numpy as np
import pandas as pd
import select_shape as s

OUT = s.OUT
sha = s.prev.sha


def library(z, choices):
    m = dict(s.gates(z))

    def policy(which, shape):
        pick = pd.Series(False, index=z.index)
        for k in range(1, 6):
            rule = choices[str(k)][which]
            if rule:
                pick |= z[shape].eq(k) & m[rule]
        return pick

    m["policy"] = policy("positive", "shape")
    m["best"] = policy("best", "shape")
    m["flat"] = m[choices["0"]["positive"]]
    for key in ["loose", "strict", "c55", "c65"]:
        # Recalculate structure votes too, not just the class of the race.
        m["boundary." + key] = reclassify(z, choices, key)
    m["new"] = m["policy"] & ~z.D_race
    m["policy_outside_prior"] = m["policy"] & ~m["fixed.prior_wide"]
    m["prior_outside_policy"] = ~m["policy"] & m["fixed.prior_wide"]
    m["both"] = m["policy"] & m["fixed.prior_wide"]
    m["post.two_five"] = m["policy"] & z["shape"].isin([2, 5])
    assert all(not (mask & z.D).any() for mask in m.values())
    return m


def reclassify(z, choices, key):
    f = pd.read_parquet(s.prev.SRC)
    pars = {
        "loose": (0.9, 0.6),
        "strict": (1.1, 0.6),
        "c55": (1, 0.55),
        "c65": (1, 0.65),
    }[key]
    t = z.copy()
    t["shape"] = z[key]
    votes = 0
    for a in s.ARMS:
        col = a + "_win"
        rank = f.groupby("race_id")[col].rank(method="first", ascending=False)
        mat = f.assign(place=rank).pivot(index="race_id", columns="place", values=col)
        votes = votes + t.race_id.map(s.classify(mat, *pars)[0]).eq(t["shape"]).astype(
            int
        )
    t["shape_votes"] = votes
    g = dict(s.gates(t))
    flags = [
        t["shape"].eq(k) & g[rule]
        for k in range(1, 6)
        if (rule := choices[str(k)]["positive"])
    ]
    return pd.concat(flags, axis=1).any(axis=1)


def profile(t):
    one = t.drop_duplicates("race_id")
    wins = t[t.win]
    assert len(wins) == len(one)
    top = t[t.d_rank <= 5]
    out = dict(
        races=len(one),
        days=t.race_date.nunique(),
        rows=len(t),
        mean_field=one.field_n.mean(),
        top5_mean=one.mass5.mean(),
        concentration=one.concentration.mean(),
        votes=one.shape_votes.mean(),
        agree6_pct=100 * one.shape_votes.ge(6).mean(),
        winner_nll=-np.log(wins.d_p).mean(),
        market_nll=-np.log(wins.market).mean(),
        favorite_pct=100 * wins.market_rank.eq(1).mean(),
        mean_top5_cv=100 * top.cv.mean(),
        mean_top5_span=top.rank_span.mean(),
        mean_top5_gap=top.d_gap.mean(),
        mean_top5_abs_gap=top.d_gap.abs().mean(),
        mean_top5_abs_prob_gap=100 * top.p_market_diff.abs().mean(),
        D_gap3_pct=100 * top.d_gap.ge(3).mean(),
    )
    for i in range(1, 6):
        out[f"p{i}"] = 100 * one[f"avg{i}"].mean()
        out[f"Dwin{i}"] = 100 * wins.d_rank.eq(i).mean()
        out[f"Dtop{i}"] = 100 * wins.d_rank.le(i).mean()
    return out


def score(u, days=None, w=None):
    d = evaluate45.calc(u, days, w)
    if len(u):
        d.update(
            mean_rank=u.d_rank.mean(),
            mean_gap=u.d_gap.mean(),
            mean_display=100 * u.d_ev.mean(),
            market_wins=u.market.sum(),
            mean_cv_pct=100 * u.cv.mean(),
            mean_span=u.rank_span.mean(),
            shape_votes=u.shape_votes.mean(),
        )
    return d


def slices(t):
    ranks = t.d_rank
    yield "all", t
    for i in range(1, 6):
        yield "rank" + str(i), t[ranks == i]
    yield "rank6+", t[ranks > 5]
    for i, b in {"1-3": ranks <= 3, "4-5": ranks.between(4, 5)}.items():
        yield "rank" + i, t[b]
    for name, b in {
        "<=100": t.d_ev <= 1,
        "100-120": t.d_ev.between(1, 1.2, inclusive="right"),
        "120-150": t.d_ev.between(1.2, 1.5, inclusive="right"),
        "150-200": t.d_ev.between(1.5, 2, inclusive="right"),
        "200+": t.d_ev > 2,
        "gap<=0": t.d_gap <= 0,
        "gap1-2": t.d_gap.between(1, 2),
        "gap3-4": t.d_gap.between(3, 4),
        "gap5+": t.d_gap >= 5,
        "cv<=8": t.cv <= 0.08,
        "cv>8": t.cv > 0.08,
        "span<=1": t.rank_span <= 1,
        "span>1": t.rank_span > 1,
        "votes6+": t.shape_votes >= 6,
        "votes<6": t.shape_votes < 6,
    }.items():
        yield name, t[b]


def main():
    design = s.prev.read(OUT / "selection.json")
    assert design["source_sha"] == sha(s.prev.SRC) and design["script_sha"] == sha(
        Path(s.__file__)
    )
    for f in (s.prev.__file__, s.top.__file__):
        assert sha(Path(f)) == design["dependencies"][Path(f).name]
    z, y = s.features()
    records, choices = s.select(z, y)
    assert records == design["early"] and choices == design["choices"]
    m = library(z, choices)
    data = pd.concat([z, y], axis=1)
    core = [
        name
        for name in m
        if "." not in name or name.startswith(("fixed.", "post.", "boundary."))
    ]
    edges = [name for name in m if name.endswith(".any")]
    focus = [
        "policy",
        "flat",
        "fixed.prior_wide",
        "fixed.prior_main",
        "post.two_five",
        "new",
    ]
    results = {}
    profiles = []
    details = []
    scores = []
    search = []
    for source, panel in data.groupby("source"):
        results[source] = {}
        for period, t in ev.subsets(panel):
            if not len(t):
                continue
            results[source][period] = {}
            days = sorted(t.race_date.unique())
            w = ev.weights(len(days)) if period in ("all", "early", "later") else None
            for k in range(6):
                g = t if k == 0 else t[t["shape"] == k]
                if not len(g):
                    continue
                ident = dict(
                    source=source, period=period, structure=("全体", *s.NAMES)[k]
                )
                profiles.append(dict(**ident, **profile(g)))
                if period == "all":
                    for pool, v in [
                        ("field", g),
                        ("top5", g[g.d_rank <= 5]),
                        ("extra", g[g["add"]]),
                        ("D", g[g.D]),
                    ]:
                        for key, u in slices(v):
                            details.append(
                                dict(**ident, pool=pool, segment=key, **score(u))
                            )
                base = g[g.D]
                out = {"D": score(base, days, w)}
                for name in core + edges:
                    u = g[m[name].loc[g.index]]
                    d = score(u, days, w if name in focus else None)
                    if name in focus:
                        total = score(pd.concat([base, u]), days, w if not k else None)
                        assert total["n"] == d["n"] + out["D"]["n"]
                        assert total["net"] == d["net"] + out["D"]["net"]
                        assert total["races"] == d["new_races"] + out["D"]["races"]
                        d["with_D"] = total
                        d["only_new"] = score(u[~u.D_race], days)
                    out[name] = d
                if period in ("all", "early", "later"):
                    for name in records["0"]:
                        u = g[m[name].loc[g.index]]
                        search.append(
                            dict(
                                **ident,
                                rule=name,
                                n=len(u),
                                races=u.race_id.nunique(),
                                hits=u.win.sum(),
                                roi=u.paid.mean(),
                                net=(u.paid - 100).sum(),
                                chosen=choices[str(k)]["positive"] == name,
                            )
                        )
                for name, d in out.items():
                    scores.append(
                        dict(
                            **ident,
                            rule=name,
                            **{
                                a: v
                                for a, v in d.items()
                                if not isinstance(v, (dict, list))
                            },
                            lo=(d.get("roi_ci") or [None, None])[0],
                            hi=(d.get("roi_ci") or [None, None])[1],
                        )
                    )
                results[source][period][str(k)] = out
    jr = results["JRDB"]["all"]["0"]
    for name, n, net in [
        ("D", 151, 18460),
        ("fixed.prior54", 54, 1610),
        ("fixed.prior35", 35, 2940),
        ("fixed.prior108", 108, 4000),
        ("fixed.prior26", 26, 1670),
    ]:
        assert (jr[name]["n"], jr[name]["net"]) == (n, net)
    data["structure"] = data["shape"].map(dict(enumerate(s.NAMES, 1)))
    for key in core:
        data[key] = m[key]

    def save(frame, name):
        frame.to_csv(
            OUT / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.8f",
        )

    save(
        data[data.D | data["add"]].sort_values(
            ["source", "race_date", "race_id", "horse_number"]
        ),
        "tickets",
    )
    save(
        data.drop_duplicates("race_id")[
            [
                "source",
                "race_date",
                "race_id",
                "decision",
                "structure",
                "field_n",
                "avg1",
                "avg2",
                "avg3",
                "avg4",
                "avg5",
                "mass5",
                "concentration",
                "shape_votes",
            ]
        ],
        "races",
    )
    for name, rows in [
        ("profiles", profiles),
        ("slices", details),
        ("scores", scores),
        ("grid", search),
    ]:
        save(pd.DataFrame(rows), name)
    results["hashes"] = {
        f.name: sha(f)
        for f in [
            Path(__file__),
            Path(ev.__file__),
            Path(evaluate45.__file__),
            OUT / "selection.json",
            *sorted(OUT.glob("*.csv")),
        ]
    }
    s.prev.write(OUT / "results.json", ev.clean(results))
    print(len(profiles), len(details), len(scores), len(search))


if __name__ == "__main__":
    main()
