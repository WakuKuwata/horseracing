"""Skill and profitability comparisons; holdout results joined after choices."""

from pathlib import Path

import pandas as pd
import score_distance as sd
import screen_finish as sc

OUT, s = sc.OUT, sc.s


def skill(u, w, days):
    r = u.drop_duplicates("race_id")
    a = u[u.placed.eq(1)]
    row = dict(
        n=len(u),
        races=len(r),
        places=len(a),
        miss=r.missed.mean(),
        expected=r.miss_aux.mean(),
        d_expected=r.miss_d_p.mean(),
    )

    def losses(v, k, y, p, b):
        e = (v[y] - v[p]) ** 2
        ref = (v[y] - v[b]) ** 2
        row[k + "_base"] = ref.mean()
        row[k + "_score"] = e.mean()
        row[k + "_gain"] = (ref - e).mean()
        if w is not None:
            d = (
                (ref - e)
                .groupby(v.race_date)
                .agg(["sum", "size"])
                .reindex(days, fill_value=0)
            )
            lo, hi = sd.ev.ci(sd.ev.ratios(*(w @ d.to_numpy()).T)) or (None, None)
            row[k + "_lo"] = lo
            row[k + "_hi"] = hi

    losses(a, "conv", "win", "conv", "conv0")
    losses(u, "direct", "win", "direct", "simple")
    losses(u, "aux", "win", "aux", "d_p")
    losses(r, "miss", "missed", "miss_aux", "miss_d_p")
    losses(r, "base_miss", "missed", "miss_direct", "miss_simple")
    for k in ["press", "rally"]:
        losses(u, k, k + "_win", k + "_p", k + "_null")
        row[k + "_top"] = u.loc[u[k + "_best"], k + "_win"].mean()
    return row


def profile(a):
    return dict(
        n=len(a),
        races=a.race_id.nunique(),
        wins=int(a.win.sum()),
        places=int(a.placed.sum()),
        hit=a.win.mean(),
        D=a.d_p.mean(),
        aux=a.aux.mean(),
        conv=a.conv.mean(),
        actual_conv=a.win.sum() / a.placed.sum() if a.placed.sum() else None,
        front=int(a.press_win.sum()),
        late=int(a.rally_win.sum()),
        roi=a.paid.mean(),
        actual_miss=a.drop_duplicates("race_id").missed.mean(),
        miss=a.drop_duplicates("race_id").miss_aux.mean(),
        d_miss=a.drop_duplicates("race_id").miss_d_p.mean(),
        market=a.market.mean(),
        mean_price=a.low.mean(),
    )


def diagnostics(a):
    r = a.drop_duplicates("race_id")
    m = a[a.midrank]
    tops = a[a.top]
    for k, b in dict(
        vulnerable=r.vulnerable,
        weak_count=r.weak_count,
        repeat=r.repeat_count.ge(1),
        drop=r.opp_drop.le(-0.01),
        risk=r.miss_delta.ge(0.03),
        base_risk=r.miss_d_p.ge(0.35),
    ).items():
        for lev, x in r.groupby(b):
            u = a[a.race_id.isin(x.race_id) & a.midrank]
            yield dict(axis=k, segment=lev, **profile(u))
    for k, b in dict(
        quadrant=m.quadrant,
        rank=m.d_rank,
        conv_lift=m.positive,
        press=m.push_ratio.ge(0.5),
        stable=m.history_wins.ge(1),
        conv_band=pd.cut(m.conv, [-1, 0.25, 1 / 3, 0.4, 1]),
        press_signal=m.press_p.ge(0.04) & m.push_ratio.ge(0.5),
        rally_signal=m.rally_p.ge(0.04) & m.push_ratio.lt(0.5),
        direct_lift=m.gain_win.ge(0.005),
        relative=m.conv.ge(m.opp_convert),
        no_win=m.history_wins.eq(0) & m.repeated_minor.ge(2),
    ).items():
        for lev, x in m.groupby(b, observed=True):
            yield dict(axis=k, segment=lev, **profile(x))
    for k, b in dict(
        top_rank=tops.d_rank,
        top_repeat=tops.history_wins.eq(0) & tops.repeated_minor.ge(2),
        top_low=tops.conv.lt(1 / 3),
        top_drop=tops.edge.le(-0.02),
    ).items():
        for lev, x in tops.groupby(b):
            yield dict(axis=k, segment=lev, **profile(x))


def one(z, b):
    a = (
        z[b]
        .sort_values(
            ["rating", "d_rank", "horse_number"], ascending=[False, True, True]
        )
        .drop_duplicates("race_id")
    )
    return pd.Series(z.index.isin(a.index), index=z.index)


def policies(z, plan, flags):
    arms = {}
    own, opp = sc.gates(z)
    pools = sc.pools(z)
    for k, base in dict(
        over=z.free & z.midrank & ~z.short,
        short=z.free & z.midrank & z.short,
        all=z.free & z.midrank,
    ).items():
        for label, signal in dict(
            any=z.free, own=z.positive, field=z.vulnerable, both=z.main
        ).items():
            arms[k + ".primary." + label] = one(z, base & z.band & signal)
    picked = []
    for fam, info in plan["choices"].items():
        if not info["pick"]:
            continue
        pick = info["pick"]
        _, price, h, o = pick.split(".")
        base = pools[fam] & sc.prices(z)[price]
        b = pd.Series(z.index.isin(flags[pick]), index=z.index)
        assert b.equals(one(z, base & own[h] & opp[o]))
        arms[fam] = b
        picked.append(fam)
        for name, m in dict(price=z.free, own=own[h], field=opp[o]).items():
            arms[fam + "." + name] = one(z, base & m)
            arms[fam + ".same_" + name] = arms[fam + "." + name] & z.race_id.isin(
                z.loc[b, "race_id"]
            )
        for label, m in dict(
            turf=~z.dirt,
            dirt=z.dirt,
            mid=z.mid,
            long=z.long,
            display=z.band,
            lower=z.d_gap.gt(0),
        ).items():
            arms[fam + "." + label] = b & m
    for k, m in dict(all=z.free, over=~z.short, short=z.short).items():
        both = one(z, m & pd.concat([arms[f] for f in picked], axis=1).any(axis=1))
        arms["joint." + k] = both
        arms["joint." + k + ".reverse"] = z.index.isin(
            z[m & pd.concat([arms[f] for f in picked], axis=1).any(axis=1)]
            .sort_values(["rating", "d_rank", "horse_number"])
            .drop_duplicates("race_id")
            .index
        )
    for k, b in list(arms.items()):
        b = pd.Series(b, index=z.index)
        assert not (b & (~z.free | ~z.midrank)).any() and z.loc[b, "race_id"].is_unique
        arms[k] = b
    return arms


def main():
    z, y, prior, refs = sc.data()
    plan = s.eh.read(OUT / "selection.json")
    flags = sc.grid(z)
    assert sc.select(z, y, flags, refs) == plan
    masks = policies(z, plan, flags)
    seen = pd.read_csv(OUT / "exclusions.csv", dtype={"race_id": str})
    assert set(seen[seen.excluded].race_id).isdisjoint(z.loc[z.free, "race_id"])
    observed = pd.read_parquet(sc.r.q.OUT / "observed.parquet")
    assert (z[sc.t.f.key].to_numpy() == observed[sc.t.f.key].to_numpy()).all()
    t = pd.concat([z, y], axis=1).copy()
    assert (observed.finish.eq(1) == t.win).all() and t.groupby("race_id").win.sum().eq(
        1
    ).all()
    t["placed"] = observed.placed
    t["final_position"] = observed.final_corner
    t["missed"] = (
        (t.win & t.top).groupby(t.race_id).transform("sum").eq(0).astype(float)
    )
    t["press_win"] = (t.win & t.final_position.le(3)).astype(float)
    t["rally_win"] = (t.win & t.final_position.gt(3)).astype(float)
    assert (t.press_win + t.rally_win == t.win).all()
    # Location-agnostic reference shares are estimated from past years only.
    raw = sc.t.f.data()
    for year in range(2021, 2027):
        earlier = raw[raw.year.lt(year) & raw.finish.eq(1) & raw.year.ge(2017)]
        target = t.race_date.str[:4].eq(str(year))
        ratio = (
            earlier.final_corner.le(3)
            .groupby([earlier.track_code, earlier.distance.le(1400)])
            .mean()
        )
        t.loc[target, "press_share"] = ratio.reindex(
            pd.MultiIndex.from_arrays(
                [t.loc[target, "track_code"], t.loc[target, "short"]]
            )
        ).to_numpy()
    t["press_null"] = t.simple * t.press_share
    t["rally_null"] = t.simple * (1 - t.press_share)
    for k in ["press", "rally"]:
        t[k + "_best"] = (
            t.groupby("race_id")[k + "_p"].rank(ascending=False, method="first").eq(1)
        )
    t["year"] = t.race_date.str[:4].astype(int)
    scores, skills, diag, trials, daily = [], [], [], [], []
    for src, panel in t.groupby("source"):
        for period, u in sd.et.periods(panel):
            if u.empty or period == "forward":
                continue
            ident = dict(source=src, period=period)
            core = period in ("all", "early", "later")
            days = sorted(u.race_date.unique())
            w = sd.ev.weights(len(days)) if core else None
            if core:
                for k, a in dict(
                    full=u,
                    new=u[u.free],
                    over=u[u.free & ~u.short],
                    short=u[u.free & u.short],
                ).items():
                    if not len(a):
                        continue
                    skills.append(dict(**ident, pool=k, **skill(a, w, days)))
                    diag.extend(dict(**ident, pool=k, **rec) for rec in diagnostics(a))
                for name, idx in flags.items():
                    a = u.loc[u.index.intersection(idx)]
                    net = int(a.paid.sum() - len(a) * 100)
                    trials.append(
                        dict(
                            **ident,
                            rule=name,
                            n=len(a),
                            hits=int(a.win.sum()),
                            roi=a.paid.mean(),
                            net=net,
                            stress=net - int(a.paid.max() if len(a) else 0),
                        )
                    )
            for k, b in masks.items():
                if not core and "." in k and not k.startswith("joint"):
                    continue
                a = u[b.loc[u.index]]
                row = sd.et.sc.metrics(a, days, w)
                row.update(profile(a))
                scores.append(dict(**ident, rule=k, **row))
                if period == "all":
                    d = (
                        a.groupby("race_date")
                        .agg(
                            n=("win", "size"), hits=("win", "sum"), paid=("paid", "sum")
                        )
                        .reindex(days, fill_value=0)
                    )
                    daily.append(
                        d.assign(
                            source=src, rule=k, net=d.paid - 100 * d.n
                        ).reset_index()
                    )
    for name, frame in dict(
        scores=scores,
        diagnostics=diag,
        accuracy=skills,
        grid=trials,
        daily=pd.concat(daily),
    ).items():
        pd.DataFrame(frame).to_csv(
            OUT / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    export(t, masks)
    s.eh.write(
        OUT / "manifest.json",
        {
            str(k): s.eh.sha(k)
            for k in [
                Path(__file__),
                OUT / "selection.json",
                OUT / "pregame.csv.gz",
                *OUT.glob("*.csv"),
            ]
        },
    )


def export(t, masks):
    t["course"] = t.venue + t.surface + t.distance.astype(str)
    t["time"] = pd.to_timedelta(t.decision, unit="m").astype(str).str[7:15]
    cols = "source race_date race_id time course horse_id horse_number free d_rank market_rank low d_ev d_p history_runs history_wins history_places press_runs press_wins rally_runs rally_wins conv0 conv press_p rally_p direct aux miss_d_p miss_aux opp_drop weak_count quadrant".split()
    a = t[cols].copy()
    a.columns = "出典 日付 レースID 時刻 コース 馬ID 馬番 未購入 D順位 人気 単勝 D期待倍率 D勝率 履歴数 1着数 3着内数 最終先行数 押し切り数 最終後方数 差し切り数 基準勝ち切り率 勝ち切り率 押し切り勝率 差し切り勝率 履歴込み勝率 補助勝率 D上位敗戦確率 補助上位敗戦確率 上位勝ち切り変化 上位低評価数 分類".split()
    for k, v in masks.items():
        if "." not in k or k in ("joint.all", "all.primary.both"):
            a[k] = v
    a.to_csv(
        OUT / "pregame.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression={"method": "gzip", "mtime": 0},
    )
    a["上位3頭全敗"] = t.missed
    a["最終通過"] = t.final_position
    a["3着以内"] = t.placed
    a["的中"] = t.win
    a["払戻円"] = t.paid
    a[t.free & t.midrank].to_csv(OUT / "tickets.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
