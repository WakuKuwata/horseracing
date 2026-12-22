"""Replay new candidates on frozen prediction and quote snapshots."""

import sys
import json
import numpy as np
import pandas as pd
from fit import HERE, KEY, OUT, sha, folder, GROUPS

sys.path.insert(0, str(HERE.parent / "odds-mid35-20261211"))
import study as m  # noqa: E402

s = m.s
s.ALPHA = 0.05 / 100


def write(df, name, path=HERE):
    m.write(df, name, path)


def data():
    fit = json.loads((HERE / "fit.json").read_text())
    assert sha(OUT / "pred.parquet") == fit["pred"]
    x = m.load()
    add = pd.read_parquet(
        folder("corner") / "pred.parquet",
        columns=KEY
        + [
            "p_reach",
            "p_convert",
            "p_behind",
            "p_total",
            "n_history",
            "convert_n",
            "convert_hits",
        ],
    )
    x = x.merge(add, on=KEY, how="left", validate="1:1").merge(
        pd.read_parquet(OUT / "pred.parquet"), on=KEY, how="left", validate="1:1"
    )
    assert x.reach.notna().sum() == 59600
    common = (
        x.eligible
        & x.mid
        & x.D_rank.eq(5)
        & (x[["D_ev", "A_ev", "mean_ev"]].max(axis=1) < 2)
        & (x.market_rank <= 5)
        & (x.p_reach >= 0.3)
    )
    x["weak"] = (x.top < 0.3) & (x.favsupport < 0.3)
    x["X074"] = common & x.weak
    x["X054"] = common
    before = pd.read_csv(
        m.HERE / "X054-X074.csv", dtype={"race_id": str, "horse_id": str}
    )
    assert (
        len(before)
        == x.X054.sum()
        == len(
            before.merge(
                x[x.X054], on=KEY + ["source", "paid", "X074", "low"], validate="1:1"
            )
        )
    )
    x["existing"] = x.base | x.X074
    assert x.loc[x.existing].race_id.is_unique
    assert x[x.existing].groupby("source").paid.agg(["size", "sum"]).to_dict(
        "index"
    ) == {"JRDB": {"size": 388, "sum": 66370}, "JRA": {"size": 16, "sum": 1630}}
    x["open_all"] = ~x.groupby("race_id").existing.transform("any") & x.reach.notna()
    x["free"] = x.open_all & x.skipped
    assert x[x.free].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 3046,
        "JRA": 101,
    }
    x["short"] = x.distance <= 1400
    x["valid"] = x[["D_ev", "A_ev", "mean_ev"]].max(axis=1) < 2
    x["joint"] = x.reach * x.convert
    x["total"] = x.joint + (1 - x.reach) * x.behind
    x["base_total"] = x.base_reach * x.base_convert + (1 - x.base_reach) * x.base_behind
    x["both"] = x.stay * x.finish_stay
    return x


def rules(x):
    mid = x.mid & x.D_rank.isin([4, 6, 7])
    short = x.short & x.D_rank.between(4, 7)
    parts = (
        [(f"mid{i}", mid & x.D_rank.eq(i)) for i in (4, 6, 7)]
        + [(f"short{i}", short & x.D_rank.eq(i)) for i in (4, 5, 6, 7)]
        + [("mid", mid), ("short", short), ("all", mid | short)]
    )
    common = (x.market_rank <= 5) & (x.reach >= 0.30)
    old = (x.market_rank <= 5) & (x.p_reach >= 0.30)
    ok = x.convert >= 0.20
    choices = [
        (old & x.weak, "p"),
        (common, "joint"),
        (common & x.weak, "joint"),
        (common & x.weak & ok, "joint"),
        (common & ok, "joint"),
        (common & (x.convert > x.base_convert), "joint"),
        ((x.market_rank <= 5) & (x.stay >= 0.25) & (x.finish_stay >= 0.20), "both"),
        ((x.market_rank <= x.D_rank) & (x.reach >= 0.30) & ok, "joint"),
        ((x.market_rank <= 7) & (x.reach >= 0.30) & (x.joint * x.low >= 1), "joint"),
        (common & (x.total * x.low >= 1), "joint"),
    ]
    order = {
        k: x.sort_values([k, "horse_number"], ascending=[False, True]).index
        for k in ("p", "joint", "both")
    }
    names = []
    sets = []
    for eligible in [x.free, x.open_all]:
        flags = {}
        for i, (scope, part) in enumerate(parts):
            for j, (cond, key) in enumerate(choices):
                k = f"H{10 * i + j + 1:03d}"
                ids = order[key]
                selected = ids[
                    (eligible & x.valid & part & cond)
                    .loc[ids]
                    .fillna(False)
                    .to_numpy(bool)
                ]
                flags[k] = x.index.isin(selected[~x.race_id.loc[selected].duplicated()])
                if not sets:
                    names.append(dict(rule=k, scope=scope, condition=j + 1))
        z = pd.DataFrame(flags)
        assert (
            not z.loc[~eligible].any().any()
            and z.groupby(x.race_id).sum().max().max() == 1
        )
        sets.append(z)
    return *sets, pd.DataFrame(names).set_index("rule")


def summary(x, z, wide, table):
    fixed, roll, selection = s.choose(x, z)
    write(selection, "selection.csv")
    f = z.assign(fixed=fixed, annual=roll)
    # The accounting helper expects the existing portfolio in A_high.
    t = x.assign(A_high=x.existing)
    jr = t[t.source.eq("JRDB")]
    official = t[t.source.eq("JRA")]
    cols = [
        "tickets",
        "hits",
        "roi",
        "profit",
        "zero_top1",
        "zero_top2",
        "combined_tickets",
        "combined_roi",
        "combined_profit",
        "combined_zero_top1",
    ]
    detail = []
    for name, y in [
        ("early", jr[jr.year < 2024]),
        ("late", jr[jr.year >= 2024]),
        ("all", jr),
        ("official", official),
        ("walk", jr[jr.year >= 2023]),
    ]:
        flags = f if name not in ("early", "all") else f.drop(columns="annual")
        a = s.groups(y, flags.loc[y.index], ci=name in ("all", "late"))
        detail.append(a.rename_axis("rule").reset_index().assign(period=name))
        table = table.join(
            a[
                cols
                + (
                    [k for k in a if k.endswith("_lo") or k.endswith("_hi")]
                    if name == "late"
                    else []
                )
            ].add_prefix(name + "_")
        )
    write(pd.concat(detail, ignore_index=True), "results.csv")
    table["train_pass"] = (table.early_tickets >= 50) & (table.early_zero_top1 > 100)
    table["late_pass"] = (
        (table.late_roi_adj_lo > 100)
        & (table.late_combined_adj_lo > 100)
        & (table.late_net_adj_lo > 0)
        & (table.late_zero_top1 > 100)
        & (table.late_combined_zero_top1 > 100)
    )
    table["pass_both"] = table.train_pass & table.late_pass
    assert table.train_pass.equals(
        selection[selection.year == 2024].set_index("rule").passed
    )
    for src, u in t.groupby("source"):
        table = table.join(
            s.metrics(u, wide.loc[u.index])[
                ["tickets", "hits", "roi", "profit"]
            ].add_prefix(src + "_wide_")
        )
    write(table.reset_index(), "candidates.csv")
    daily = (
        f.assign(existing=t.existing)
        .mul(t.paid - 100, axis=0)
        .groupby([t.source, t.race_date])
        .sum()
        .reset_index()
    )
    daily.loc[daily.race_date < "2023", "annual"] = np.nan
    write(daily, "daily-net.csv")
    yearly = []
    for (src, yr), u in t.groupby(["source", "year"]):
        h = f.loc[u.index]
        returns = h.mul(u.paid, axis=0)
        n = h.sum()
        a = pd.DataFrame(
            dict(
                tickets=n,
                hits=h.mul(u.win, axis=0).sum(),
                roi=returns.sum() / n,
                profit=returns.sum() - 100 * n,
                zero1=(returns.sum() - returns.max()) / n,
            )
        )
        if yr < 2023:
            a = a.drop(index="annual")
        yearly.append(a.rename_axis("rule").reset_index().assign(source=src, year=yr))
    write(pd.concat(yearly, ignore_index=True), "years.csv")
    coverage = []
    for (src, yr), u in t.groupby(["source", "year"]):
        coverage.append(
            dict(
                source=src,
                year=yr,
                races=u.race_id.nunique(),
                base=u.existing.sum(),
                wide=u[u.open_all].race_id.nunique(),
                free=u[u.free].race_id.nunique(),
                mid=u[u.free & u.mid].race_id.nunique(),
                short=u[u.free & u.short].race_id.nunique(),
            )
        )
    write(pd.DataFrame(coverage), "coverage.csv")
    for year in range(2023, 2027):
        altered = x.assign(
            paid=x.paid.mask(x.year.ge(year) | x.source.eq("JRA"), 99999)
        )
        assert (
            s.choose(altered, z)[1].loc[x.year.eq(year)].equals(roll[x.year.eq(year)])
        )
    return f, dict(
        selected=selection[selection.selected][["year", "rule"]].to_dict("records"),
        pass_train=table.index[table.train_pass].tolist(),
        pass_late=table.index[table.late_pass].tolist(),
        qualified=table.index[table.pass_both].tolist(),
        positive=int(table.all_roi.gt(100).sum()),
        unique=len(np.unique(z.to_numpy().T, axis=0)),
    )


def diagnosis(x, flags):
    x = m.outcomes(x)
    assert x.p_reach_x.equals(x.p_reach_y)
    x = x.rename(columns={"p_reach_x": "p_reach"}).drop(columns="p_reach_y")
    x["held"] = (
        ((x.s3 <= 3) & (x.s4 <= 3)).astype(float).where(x.s3.notna() & x.s4.notna())
    )
    x["front_win"] = x.win.where(x.front.eq(1))
    x["off_win"] = x.win.where(x.front.eq(0))
    x["held_win"] = x.win.where(x.held.eq(1))
    x["joint_win"] = x.win.astype(float).where(x.front.eq(1), 0).where(x.front.notna())
    x["both_win"] = x.win.astype(float).where(x.held.eq(1), 0).where(x.held.notna())
    x["D5pool"] = x.eligible & x.mid & x.D_rank.eq(5) & x.valid
    pool = x.D5pool
    scopes = dict(
        all=x.reach.notna(),
        broad=x.free & x.D_rank.between(4, 7),
        X074=x.X074,
        stronger=x.X054 & ~x.X074,
        less_front=pool & x.weak & x.market_rank.le(5) & x.p_reach.lt(0.3),
        unpopular=pool & x.weak & x.market_rank.gt(5) & x.p_reach.ge(0.3),
        x_all=x.X054,
        X_wins=x.X074 & x.win,
        X_miss=x.X074 & ~x.win,
        at4=x.X074 & x.front.eq(1),
        maintained=x.X074 & x.held.eq(1),
        advance=x.X074 & x.front.eq(1) & x.held.eq(0),
        x_short=x.free & x.short & x.D_rank.between(4, 7),
        x_mid=x.free & x.mid & x.D_rank.isin([4, 6, 7]),
        selected=flags.fixed,
    )
    for c in ["s4", "track_code", "class_name", "year", "market_rank"]:
        for k in x.loc[x.X074, c].dropna().unique():
            scopes[f"X_{c}_{k}"] = x.X074 & x[c].eq(k)
    for k in [
        "H091",
        "H092",
        "H093",
        "H094",
        "H095",
        "H096",
        "H097",
        "H098",
        "H099",
        "H100",
    ]:
        scopes[k] = flags[k]
    scores = []
    diag = []
    for src, a in x.groupby("source"):
        for label, mask in scopes.items():
            y = a.loc[mask.loc[a.index]]
            if y.empty:
                continue
            front = y[y.front.eq(1)]
            diag.append(
                dict(
                    source=src,
                    group=label,
                    n=len(y),
                    wins=y.win.sum(),
                    roi=y.paid.mean(),
                    d_expected=y.D_win.sum(),
                    support=y.support.sum(),
                    expected=y.total.sum(),
                    lead_actual=y.front.sum(),
                    lead_old=y.p_reach.sum(),
                    lead_new=y.reach.sum(),
                    joint=y.joint.sum(),
                    joint_old=(y.p_reach * y.p_convert).sum(),
                    front_wins=front.win.sum(),
                    expected_on_front=front.convert.sum(),
                    old_on_front=front.p_convert.sum(),
                    both=y.held.sum(),
                    both_wins=y.held_win.sum(),
                    both_expected=y.both.sum(),
                    n4=y.front.count(),
                    front_kick=front.kick.sum(),
                    front_kick_wins=front.loc[front.kick.eq(1), "win"].sum(),
                    top3=y.top3.sum(),
                    **{
                        c: y[c].mean()
                        for c in "top top3sum favsupport p_reach reach convert base_convert market_rank low D_win final cv field_size".split()
                    },
                )
            )
            if label.startswith("X_") and label not in ["X_wins", "X_miss"]:
                continue
            for target, models in dict(
                front=["base_reach", "p_reach", "reach"],
                front_win=["base_convert", "p_convert", "convert"]
                + ["drop_" + k for k in GROUPS if k != "base"],
                off_win=["base_behind", "p_behind", "behind"],
                held=["stay"],
                held_win=["finish_stay"],
                joint_win=["joint"],
                both_win=["both"],
                win=["D_win", "support", "base_total", "p_total", "total"],
            ).items():
                v = y.loc[y[target].notna()]
                if v.empty:
                    continue
                obs = v[target].to_numpy(float)
                for k in models:
                    p = v[k].to_numpy(float).clip(1e-9, 1 - 1e-9)
                    scores.append(
                        dict(
                            source=src,
                            group=label,
                            target=target,
                            model=k,
                            n=len(v),
                            positives=obs.sum(),
                            expected=p.sum(),
                            actual=obs.mean(),
                            forecast=p.mean(),
                            brier=np.mean((p - obs) ** 2),
                            logloss=-np.mean(
                                obs * np.log(p) + (1 - obs) * np.log1p(-p)
                            ),
                        )
                    )
    write(pd.DataFrame(scores), "metrics.csv")
    write(pd.DataFrame(diag), "profile.csv")
    cols = (
        m.KEY
        + "name class_name track_code distance D_rank D_win market_rank support D_ev A_ev mean_ev top favsupport p_reach reach base_convert p_convert convert joint stay finish_stay both behind total s3 s4 rank_end real_finish final win paid refund".split()
    )
    write(x.loc[x.X074, cols], "X074.csv")
    x[cols + ["existing", "free", "X074"]].join(flags).to_parquet(
        OUT / "audit.parquet", index=False
    )
    write(x[cols].join(flags).loc[flags.any(axis=1)], "tickets.csv", OUT)
    return x


def main():
    x = data()
    z, wide, table = rules(x)
    f, report = summary(x, z, wide, table)
    diagnosis(x, f)
    print(report, flush=True)
    report.update(
        production_changed=False,
        inputs={
            **s.prev.FILES,
            "protocol": sha(HERE / "protocol.md"),
            "study": sha(HERE / "score.py"),
            "previous": sha(m.HERE / "X054-X074.csv"),
            "fit": sha(HERE / "fit.json"),
            "corner": sha(folder("corner") / "pred.parquet"),
        },
    )
    (HERE / "checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
