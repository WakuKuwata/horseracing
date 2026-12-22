"""Paired skill tests and same-price ticket replay."""

from pathlib import Path

import numpy as np
import pandas as pd
import score_distance as sd
import select_resilience as q

s, OUT = q.s, q.OUT


def skill(u, days, w):
    r = u.drop_duplicates("race_id")
    row = dict(n=len(u), races=len(r), place=u.placed.mean(), pred=u.prob_mix.mean())

    def compare(k, b, c, dates):
        row[k + "_base"] = b.mean()
        row[k + "_full"] = c.mean()
        row[k + "_gain"] = (b - c).mean()
        if w is not None:
            x = (
                (b - c)
                .groupby(dates)
                .agg(["sum", "size"])
                .reindex(days, fill_value=0)
                .to_numpy()
            )
            lo, hi = sd.ev.ci(sd.ev.ratios(*(w @ x).T)) or (None, None)
            row[k + "_lo"] = lo
            row[k + "_hi"] = hi

    ps = q.tr.SCENES
    row["pace_hit"] = (r.predicted == r.true_pace).mean()
    row["pace_null_hit"] = (
        r.scenario.to_numpy()
        == np.argmax(r[["null_" + k for k in ps]].to_numpy(), axis=1)
    ).mean()
    compare(
        "pace",
        *[
            sum(
                (r[pre + k] - r.scenario.eq(i).astype(float)) ** 2
                for i, k in enumerate(ps)
            )
            for pre in ("null_", "p_")
        ],
        r.race_date,
    )
    compare(
        "mix",
        (u.placed - u.base_prob_mix) ** 2,
        (u.placed - u.prob_mix) ** 2,
        u.race_date,
    )
    for j, k in enumerate(["chase", "lead"]):
        a = u[u.observed_role.eq(j)]
        row[k + "_n"] = len(a)
        row[k + "_placed"] = a.placed.mean()
        row[k + "_mean"] = a[k].mean()
        compare(
            k, (a.placed - a["base_" + k]) ** 2, (a.placed - a[k]) ** 2, a.race_date
        )
        mult = u.pos if j else 1 - u.pos
        actual = u.placed * u.observed_role.eq(j)
        compare(
            k + "_joint",
            (actual - mult * u["base_" + k]) ** 2,
            (actual - mult * u[k]) ** 2,
            u.race_date,
        )
    return row


def measures(a):
    return dict(
        n=len(a),
        hits=int(a.win.sum()),
        placed=a.placed.mean(),
        actual=a.win.mean(),
        D=a.d_p.mean(),
        market=a.market.mean(),
        base=a.base_prob_mix.mean(),
        pred=a.prob_mix.mean(),
        delta=a.gain.mean(),
        roi=a.paid.mean(),
        late_turn=a.final_corner.gt(3).mean(),
    )


def profiles(u):
    for axis, g in [
        ("gain", pd.cut(u.gain, [-2, -0.01, 0.01, 2], labels=["down", "flat", "up"])),
        ("pref", u.preferred),
        (
            "edge",
            np.select(
                [u.tilt.ge(0.02), u.tilt.le(-0.02)], ["fast", "slow"], default="flat"
            ),
        ),
        ("past", pd.cut(u.all_n, [-1, 0, 2, 5, 8], labels=["0", "1-2", "3-5", "6-8"])),
    ]:
        for k, a in u.groupby(g, observed=True):
            yield dict(axis=axis, level=k, scene="all", **measures(a))
            if axis in ["edge", "pref"]:
                for j, b in a.groupby("true_pace"):
                    yield dict(axis=axis, level=k, scene=j, **measures(b))
    for j, k in enumerate(["chase", "lead"]):
        v = u[u.observed_role.eq(j)]
        for label, mask in [
            ("all", v.placed.notna()),
            ("boost", v[k] - v["base_" + k] >= 0.01),
            ("cut", v[k] - v["base_" + k] <= -0.01),
            ("proven", v[k + "_n"].ge(2) & v[k + "_top"].gt(0.3)),
            ("weak", v[k + "_n"].ge(2) & v[k + "_top"].le(0.3)),
        ]:
            b = v[mask]
            if len(b):
                for pace, sub in [("all", b), *b.groupby("true_pace")]:
                    yield dict(
                        axis=k,
                        level=label,
                        scene=pace,
                        conditional=sub[k].mean(),
                        conditional_base=sub["base_" + k].mean(),
                        **measures(sub),
                    )


def core(z, flags, plan):
    cases = dict(D=z.D, old27=z.old27, benchmark=z.prior)
    for family in q.families(z):
        for label in ["baseline", "role", "up", "robust"]:
            cases[family + "." + label] = z.index.isin(flags[family + ".all." + label])
        pick = plan["choices"][family]["pick"]
        if pick:
            cases[family + ".choice"] = z.index.isin(flags[pick])
    for k, b in list(cases.items()):
        if "." not in k:
            continue
        assert (
            not (z.prior & b).any()
            and not (z.short & b).any()
            and z.loc[b, "race_id"].is_unique
        )
        if k.endswith("choice"):
            cases[k + ".combined"] = z.prior | b
            cases[k + ".mid"] = z.mid & b
            cases[k + ".long"] = z.long & b
            cases[k + ".virgin"] = z.novel & b
        if k.startswith(("remain.", "value.")) or k.endswith("choice"):
            cases[k + ".newrace"] = ~z.prior_race & b
    return {k: pd.Series(v, index=z.index) for k, v in cases.items()}


def main():
    z, y = q.load()
    plan = s.eh.read(OUT / "selection.json")
    flags = q.grid(z)
    assert q.select(z, y, flags) == plan
    cases = core(z, flags, plan)
    v = pd.read_parquet(OUT / "observed.parquet").rename(
        columns={"role": "observed_role"}
    )
    assert (z[q.tr.f.key].to_numpy() == v[q.tr.f.key].to_numpy()).all()
    t = pd.concat([z, y, v.drop(columns=q.tr.f.key)], axis=1)
    assert t.columns.is_unique and t.finish.eq(1).eq(t.win).all()
    t["year"] = t.race_date.str[:4].astype(int)
    t["true_pace"] = np.array(q.tr.SCENES)[t.scenario.astype(int)]
    assert t.groupby("race_id").placed.sum().eq(3).all()
    scores, grid, diag, profiles_out, daily = [], [], [], [], []
    for src, part in t.groupby("source"):
        for period, u in sd.et.periods(part):
            if u.empty or period == "forward":
                continue
            ident = dict(source=src, period=period)
            mainperiod = period in ("all", "early", "later")
            days = sorted(u.race_date.unique())
            w = sd.ev.weights(len(days)) if mainperiod else None
            if mainperiod:
                for pool, a in [
                    ("all", u),
                    ("over", u[~u.short]),
                    ("short", u[u.short]),
                    ("turf", u[~u.short & ~u.dirt]),
                    ("dirt", u[~u.short & u.dirt]),
                ]:
                    if len(a):
                        diag.append(dict(**ident, pool=pool, **skill(a, days, w)))
                        profiles_out.extend(
                            dict(**ident, pool=pool, **rec) for rec in profiles(a)
                        )
                for name, idx in flags.items():
                    a = u.loc[idx.intersection(u.index)]
                    net = int(a.paid.sum() - 100 * len(a))
                    grid.append(
                        dict(
                            **ident,
                            rule=name,
                            n=len(a),
                            hits=int(a.win.sum()),
                            roi=a.paid.mean(),
                            net=net,
                            stress=net - int(a.paid.max() if len(a) else 0),
                            new=int((~a.prior_race).sum()),
                            novel=int(a.novel.sum()),
                        )
                    )
            for name, b in cases.items():
                a = u[b.loc[u.index]]
                scores.append(
                    dict(
                        **ident,
                        rule=name,
                        unbought=int((~a.prior_race).sum()),
                        novel=int(a.novel.sum()),
                        **sd.et.sc.metrics(a, days, w),
                    )
                )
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
                            source=src, rule=name, net=d.paid - 100 * d.n
                        ).reset_index()
                    )
    tables = dict(
        scores=pd.DataFrame(scores),
        grid=pd.DataFrame(grid),
        skill=pd.DataFrame(diag),
        profiles=pd.DataFrame(profiles_out),
        daily=pd.concat(daily),
    )
    for name, df in tables.items():
        df.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")
    export(t, cases)
    s.eh.write(
        OUT / "manifest.json",
        {
            str(k): s.eh.sha(k)
            for k in [
                Path(__file__),
                OUT / "selection.json",
                OUT / "pregame.csv.gz",
                OUT / "tickets.csv",
                *[OUT / (n + ".csv") for n in tables],
            ]
        },
    )


def export(t, cases):
    t["course"] = t.venue + t.surface + t.distance.astype(str)
    t["time"] = pd.to_timedelta(t.decision, unit="m").astype(str).str[7:15]
    cols = "source race_date race_id time course horse_number frame D old27 prior_race novel d_rank market_rank d_p low d_ev all_n lead_n chase_n fast_total_n normal_total_n slow_total_n pos lead chase p_fast p_normal p_slow prob_fast prob_normal prob_slow preferred predicted base_prob_mix prob_mix gain".split()
    a = t[cols].copy()
    a.columns = "出典 日付 レースID 判断時刻 コース 馬番 枠 D基準 ダート27 既購入レース 過去372もDも未購入 D順位 人気 D勝率 単勝 期待倍率 履歴数 先行数 後方数 速い履歴 標準履歴 遅い履歴 先行確率 先行時3着内率 後方時3着内率 速い確率 標準確率 遅い確率 速い時3着内率 標準時3着内率 遅い時3着内率 得意予測 ペース予測 基準3着内率 履歴込3着内率 上昇幅".split()
    chosen = t.prior.copy()
    for k, v in cases.items():
        if k.endswith("choice"):
            a[k] = v
            chosen |= v
    a.to_csv(
        OUT / "pregame.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression={"method": "gzip", "mtime": 0},
    )
    a["結果ペース"] = t.true_pace
    a["初回順位"] = t.early
    a["最終通過順位"] = t.final_corner
    a["確定着順"] = t.finish
    a["的中"] = t.win
    a["払戻円"] = t.paid
    a[chosen].to_csv(OUT / "tickets.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
