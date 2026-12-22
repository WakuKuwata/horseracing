"""Score registered gates, decompose payouts, and tabulate descriptive pre/post splits."""

from pathlib import Path

import evaluate_trust as et
import numpy as np
import pandas as pd
import select_distance as s

OUT = s.OUT
ev = et.ev


def attach_post(z, y):
    post = pd.read_parquet(OUT / "postrace.parquet")
    assert (post[s.p.KEY].to_numpy() == z[s.p.KEY].to_numpy()).all()
    assert (post.meters.isna() == y.refund).all()
    assert (
        post.finish.eq(1).equals(y.win.astype(bool))
        or (post.finish.eq(1) == y.win).all()
    )
    t = pd.concat([z, y, post.drop(columns=s.p.KEY)], axis=1).copy()
    assert (t.distance.eq(t.meters) | t.refund).all()
    assert (t.track_code.eq(t.track) | t.refund).all()
    assert t.groupby("race_id").going_code.nunique().eq(1).all()
    for k in ["going_code", "turn", "inout"]:
        t[k] = t.groupby("race_id")[k].transform("max")
    t["going"] = (t.going_code // 10).map({1: "良", 2: "稍重", 3: "重", 4: "不良"})
    t["direction"] = t.turn.map({1: "右", 2: "左", 3: "直線"})
    t["early3"] = t.early.le(3) & t.early.notna()
    t["last3_actual"] = t.groupby("race_id")["last"].rank(method="min").le(3)
    t["distance_bucket"] = np.select([t.short, t.mid], ["short", "mid"], default="long")
    t["course"] = t.venue + t.surface + t.distance.astype(str)
    return t


def breakdown(u, days=None, w=None):
    out = et.sc.metrics(u, days, w)
    if len(u):
        out.update(
            d_pct=100 * u.d_p.mean(),
            avg_pct=100 * u["mean"].mean(),
            q_pct=100 * u.market.mean(),
            mean_paid_hit=u.loc[u.win, "paid"].mean(),
            paid_minus_quote=u.paid.mean() - out["quote_roi"],
            actual_front=100 * u.early3.mean(),
            actual_fast_finish=100 * u.last3_actual.mean(),
            avg_first3=u.first3.mean(),
            avg_last3=u.last3.mean(),
            fast_share=u.pressure.mean(),
            err_pp=100 * (u.win.mean() - u.d_p.mean()),
            market_err_pp=100 * (u.win.mean() - u.market.mean()),
            outside372=(~u.prior372).sum(),
            outside234=(~u.prior234 & ~u.D).sum(),
        )
    return out


def segments(t):
    def split(name, v):
        return name, v

    def bins(v, b, labels):
        return pd.cut(v, b, labels=labels).astype("string").fillna("不明")

    yield split("all", pd.Series("all", index=t.index))
    for key in [
        "surface",
        "venue",
        "class_name",
        "direction",
        "going",
        "distance",
        "course",
        "order",
        "model",
        "d_rank",
        "inout",
    ]:
        yield split(key, t[key])
    for key, f in {
        "field": t.large,
        "structure6": t.shape_votes.ge(6),
        "cv8": t.cv.le(0.08),
        "single_front": t["only"],
        "fast_finish": t.last3_actual,
        "early3": t.early3,
        "wet": t.going.ne("良"),
        "speed_top2": t.front_rank.le(2),
    }.items():
        yield split(key, f.map({True: "yes", False: "no"}))
    yield split("prior_pace", bins(t.first3, [-1, 1 / 3, 2 / 3, 2], ["前", "中", "後"]))
    yield split(
        "prior_late", bins(t.last3, [-1, 1 / 3, 2 / 3, 2], ["上位", "中位", "下位"])
    )
    yield split(
        "past_corner",
        bins(t.form_early_pos_frac_mean3, [-1, 1 / 3, 2 / 3, 2], ["前", "中", "後"]),
    )
    yield split(
        "change", bins(t.change_m, [-9999, -1, 0, 9999], ["短縮", "同距離", "延長"])
    )
    yield split(
        "surface_change", bins(t.form_last_same_surface, [-1, 0, 1], ["変更", "同じ"])
    )
    yield split(
        "pressure",
        pd.Series(
            np.select(
                [t.pressure.isna(), t.pace_high], ["不明", "多い"], default="少ない"
            ),
            index=t.index,
        ),
    )
    yield split(
        "pace_cross",
        pd.Series(
            np.select(
                [~t.known, t.fast & t.pace_high, t.fast, t.pace_high],
                ["不明", "先行・多", "先行・少", "その他・多"],
                default="その他・少",
            ),
            index=t.index,
        ),
    )
    yield split("frame_band", bins(t.frame, [0, 3, 6, 8], ["内", "中", "外"]))
    yield split(
        "rest_days", bins(t.rest, [-1, 21, 56, 9999], ["〜21", "22〜56", "57〜"])
    )
    yield split(
        "odds", bins(t.low, [0, 9.99, 19.99, 9999], ["10未満", "10〜20", "20以上"])
    )
    yield split("ev", bins(t.d_ev, [0, 1.5, 2, 9999], ["〜150", "150〜200", "200超"]))
    yield split("first_record", bins(t.early, [0, 3, 6, 99], ["1〜3", "4〜6", "7〜"]))
    yield split(
        "last_record", bins(t.final_corner, [0, 3, 6, 99], ["1〜3", "4〜6", "7〜"])
    )
    yield split("age_band", bins(t.age, [0, 2, 3, 5, 30], ["2", "3", "4〜5", "6〜"]))
    yield split(
        "experience",
        bins(t.form_surface_starts, [-1, 2, 6, 999], ["〜2", "3〜6", "7〜"]),
    )


def comparisons(g, days, w):
    a = g[g.short]
    b = g[~g.short]
    if not len(a) or not len(b):
        return {}

    def mean_series(u):
        x = (
            u.groupby("race_date")
            .agg(n=("paid", "size"), hits=("win", "sum"), paid=("paid", "sum"))
            .reindex(days, fill_value=0)
        )
        return (w @ x.to_numpy(dtype=float)).T

    diff = {}
    if w is not None:
        x, y = mean_series(a), mean_series(b)
        for i, key, scale in [(1, "hit", 100), (2, "roi", 1)]:
            vals = scale * (ev.ratios(x[i], x[0]) - ev.ratios(y[i], y[0]))
            diff[key + "_ci"] = ev.ci(vals)
    if a.win.any() and b.win.any():
        x = a.loc[a.win, "paid"].mean()
        y = b.loc[b.win, "paid"].mean()
        diff.update(
            total=a.paid.mean() - b.paid.mean(),
            frequency=(a.win.mean() - b.win.mean()) * (x + y) / 2,
            payout=(x - y) * (a.win.mean() + b.win.mean()) / 2,
        )
    return diff


def standardize(g):
    f = g.copy()
    f["rank_band"] = f.d_rank.le(3)
    f["odds_band"] = pd.cut(f.low, [0, 9.99, 19.99, 9999])
    f["ev_band"] = f.d_ev.gt(1.5)
    rows = []
    cols = ["surface", "rank_band", "odds_band", "ev_band"]
    for k in range(1, len(cols) + 1):
        by = (
            f.groupby(cols[:k] + ["short"], observed=True)
            .paid.agg(["size", "mean"])
            .unstack()
        )
        by = by.dropna()
        weight = by["size"].min(axis=1)
        if weight.sum():
            rows.append(
                dict(
                    controls=cols[:k],
                    matched_each=int(weight.sum()),
                    short_roi=np.average(by["mean"][True], weights=weight),
                    over_roi=np.average(by["mean"][False], weights=weight),
                )
            )
    return rows


def main():
    z, y = s.load()
    plan = s.eh.read(OUT / "selection.json")
    assert s.select(z, y) == plan
    flags = dict(
        D=z.D,
        prior234=z.prior234,
        prior372=z.prior372,
        model_short=z.model_pick & z.short,
        model_over=z.extension,
        market_short=z.market_pick & z.short,
        market_over=z.market_pick & ~z.short,
        mid=z.model_pick & z.mid,
        long=z.model_pick & z.long,
        dirt=z.extension & z.dirt,
        turf=z.extension & ~z.dirt,
    )
    for band in ["mid", "long"]:
        for surface, dirt in [("turf", ~z.dirt), ("dirt", z.dirt)]:
            flags[band + "_" + surface] = z.model_pick & z[band] & dirt
    for name, scope in [("short", z.short), ("over", ~z.short)]:
        for key, sel in [
            ("top", z.avg_rank.eq(1)),
            ("fav", z.market_rank.eq(1)),
            ("pick", z.model_pick),
        ]:
            flags["match_" + name + "_" + key] = (
                scope & sel & ~z.tie & z.wide_side.eq("model")
            )
        flags[name + "_nonfav"] = z.model_pick & scope & ~z.tie
        flags[name + "_broad"] = scope & z["add"]
        flags[name + "_all_top"] = scope & z.avg_rank.eq(1)
        flags[name + "_prior233"] = scope & z.prior233
    grid = list(s.grid(z))
    for fam, key, idx in grid:
        if plan["choices"][fam]["pick"] == key:
            flags["chosen_" + fam] = pd.Series(z.index.isin(idx), index=z.index)
    for key in ["chosen_prior", "chosen_strict", "chosen_relaxed", "dirt"]:
        if key in flags:
            f = flags[key]
            assert (
                not (f & (z.D | z.prior234 | z.short)).any()
                and z.loc[f, "race_id"].is_unique
            )
            flags["plus_" + key] = f | z.prior234
            flags["D_plus_" + key] = f | z.prior234 | z.D
    flags["D_prior234"] = z.D | z.prior234
    t = attach_post(z, y)
    scores, details, trial, daily = [], [], [], []
    diag = {}
    for src, panel in t.groupby("source"):
        panel = panel.assign(year=panel.race_date.str[:4].astype(int))
        diag[src] = {}
        for period, u in et.periods(panel):
            if u.empty or period == "forward":
                continue
            ident = dict(source=src, period=period)
            core = period in ("all", "early", "later")
            days = sorted(u.race_date.unique())
            w = ev.weights(len(days)) if core else None
            for key, flag in flags.items():
                g = u[flag.loc[u.index]]
                scores.append(dict(**ident, rule=key, **breakdown(g, days, w)))
                if period == "all":
                    d = (
                        g.groupby("race_date")
                        .agg(
                            n=("win", "size"), hits=("win", "sum"), paid=("paid", "sum")
                        )
                        .reindex(days, fill_value=0)
                    )
                    daily.append(
                        d.assign(
                            rule=key, source=src, net=d.paid - 100 * d.n
                        ).reset_index()
                    )
            if not core:
                continue
            model = u[u.model_pick]
            diag[src][period] = dict(
                decomposition=comparisons(model, days, w),
                standard=standardize(model) if src == "JRDB" else [],
            )
            for key, sub in [
                ("short", model[model.short]),
                ("over", model[~model.short]),
                ("dirt", model[model.extension & model.dirt]),
                ("turf", model[model.extension & ~model.dirt]),
            ]:
                if not len(sub):
                    continue
                for axis, values in segments(sub):
                    for label, g in sub.groupby(values, observed=True):
                        details.append(
                            dict(
                                **ident,
                                pool=key,
                                axis=axis,
                                segment=str(label),
                                **breakdown(g),
                            )
                        )
            for fam, key, idx in grid:
                b = u.loc[u.index.intersection(idx)]
                trial.append(
                    dict(
                        **ident,
                        family=fam,
                        rule=key,
                        selected=key == plan["choices"][fam]["pick"],
                        n=len(b),
                        hits=int(b.win.sum()),
                        net=int((b.paid - 100).sum()),
                        roi=b.paid.mean(),
                    )
                )
    df = pd.DataFrame(scores)
    jr = df.query("source=='JRDB' and period=='all'").set_index("rule")
    for k, n, net in [
        ("model_short", 95, 11740),
        ("model_over", 117, -2420),
        ("prior234", 234, 13160),
        ("D", 151, 18460),
    ]:
        assert (jr.loc[k, "n"], jr.loc[k, "net"]) == (n, net)
    subset = t.model_pick | t.market_pick | t.D
    for k, f in flags.items():
        if k.startswith("chosen_"):
            t[k] = f
            subset = subset | f
    for name, frame in dict(
        scores=df,
        slices=details,
        grid=trial,
        daily=pd.concat(daily),
        tickets=t.loc[subset],
    ).items():
        pd.DataFrame(frame).to_csv(
            OUT / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.9f",
        )
    s.eh.write(OUT / "diagnostics.json", ev.clean(diag))
    s.eh.write(
        OUT / "manifest.json",
        {
            str(f): s.eh.sha(f)
            for f in [
                Path(__file__),
                Path(et.__file__),
                Path(ev.__file__),
                OUT / "selection.json",
                OUT / "diagnostics.json",
                *OUT.glob("*.csv"),
            ]
        },
    )


if __name__ == "__main__":
    main()
