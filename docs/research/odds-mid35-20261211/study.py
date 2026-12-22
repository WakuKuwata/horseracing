"""R009 explanatory audit and pre-race-only ticket selection. Run with live/.venv."""

from pathlib import Path
import sys
import json
import itertools
import pandas as pd
import numpy as np
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "odds-skip-20261211"
sys.path.insert(0, str(PREV))
import skip as s  # noqa: E402

ROOT = s.prev.ROOT
OUT = ROOT / "odds-mid35-20261211-v1"
KEY = s.prev.KEY
MODELS = "DEFGHAIJ"


def write(data, name, dest=HERE):
    data.to_csv(dest / name, index=False, float_format="%.7f")


def load():
    x = s.data()
    stored = pd.read_parquet(s.OUT / "audit.parquet")
    assert x[KEY].equals(stored[KEY])
    old = s.candidates(x)[0].R009
    assert old.equals(stored.R009)
    x["old"] = old
    x["base"] = x.A_high | old
    x["eligible"] = x.skipped & ~old.groupby(x.race_id).transform("any")
    assert not x.loc[x.eligible, "race_id"].isin(x.loc[x.base, "race_id"]).any()
    assert x[x.eligible].groupby("source").race_id.nunique().to_dict() == {
        "JRA": 109,
        "JRDB": 3207,
    }
    pred = x[[k + "_win" for k in MODELS]]
    ranks = x[[k + "_rank" for k in MODELS]]
    x["p"] = pred.mean(axis=1)
    x["cv"] = pred.std(ddof=0, axis=1) / x.p
    x["span"] = ranks.max(axis=1) - ranks.min(axis=1)
    x["mean_ev"] = x.p * x.low
    x["max_ev"] = pred.max(axis=1) * x.low
    x["support"] = (1 / x.low) / (1 / x.low).groupby(x.race_id).transform("sum")
    x["mid"] = x.distance.between(1600, 2000)
    x["rank35"] = x.D_rank.isin([3, 5])
    x["gap"] = x.market_rank - x.D_rank
    x["d3gap"] = (
        x.D_win.where(x.D_rank.le(3)).groupby(x.race_id).transform("min") - x.D_win
    )
    x["top"] = x.groupby("race_id").D_win.transform("max")
    x["top3sum"] = x.D_win.where(x.D_rank.le(3), 0).groupby(x.race_id).transform("sum")
    x["favsupport"] = x.groupby("race_id").support.transform("max")
    x["disagree"] = ~(x.D_rank.eq(1) & x.market_rank.eq(1)).groupby(
        x.race_id
    ).transform("any")
    return x


def masks(x):
    pre = x.eligible & x.mid & x.rank35
    below = (x.D_ev < 2) & (x.mean_ev < 2) & (x.A_ev < 2)
    pool = pre & below
    price = x.D_ev
    gap = x.gap >= 3
    order = x.sort_values(["p", "horse_number"], ascending=[False, True]).index

    def pick(m):
        ids = order[m.loc[order].fillna(False).to_numpy(bool)]
        return x.index.isin(ids[~x.race_id.loc[ids].duplicated()])

    labels = [("main", "D3・5 人気差3以上", "D倍率1以上")]
    flags = {"main": pick(pool & gap & (price >= 1))}
    family = [
        ("全体", pool),
        ("D3", x.D_rank == 3),
        ("D5", x.D_rank == 5),
        ("人気差3以上", gap),
        ("変動係数10%以下", x.cv <= 0.1),
        ("順位幅2以内", x.span <= 2),
        ("D3との差2pt以内", x.d3gap <= 0.02),
        ("首位不一致", x.disagree),
        ("先行混合がD以上", x.blend >= x.D_win),
        ("展開平均がD以上", x.pace >= x.D_win),
    ]
    limits = [
        ("制限なし", pool),
        ("1未満", price < 1),
        ("1以上", price >= 1),
        ("1〜1.2", price.between(1, 1.2, inclusive="left")),
        ("1.2以上", price >= 1.2),
        ("1.2〜1.5", price.between(1.2, 1.5, inclusive="left")),
        ("1.5以上", price >= 1.5),
        ("8案全て2未満", x.max_ev < 2),
        ("7番人気以内", x.market_rank <= 7),
        ("新馬・未勝利", x.class_name.isin(["新馬", "未勝利"])),
    ]
    for i, (a, m) in enumerate(family):
        for j, (b, n) in enumerate(limits):
            name = f"M{10 * i + j + 1:03d}"
            flags[name] = pick(pool & m & n)
            labels.append((name, a, b))
    check = gap & (price >= 1)
    ctl = {
        "no_floor": pick(pool & gap),
        "D_only": pick(pre & check & (price < 2)),
        "all8": pick(pre & check & (x.max_ev < 2)),
        "rank46": pick(x.eligible & x.mid & x.D_rank.isin([4, 6]) & below & check),
        "other_distance": pick(
            x.eligible & ~x.mid & x.distance.notna() & x.rank35 & below & check
        ),
    }
    z = pd.DataFrame(flags)
    assert z.main.equals(z.M033)
    assert not z.loc[~pool].any().any() and z.groupby(x.race_id).sum().max().max() == 1
    return (
        z,
        pd.DataFrame(ctl),
        pd.DataFrame(labels, columns=["rule", "family", "condition"]),
    )


def ledger(x, z, ctl, labels):
    fixed, rolling, choices = s.choose(x, z)
    write(choices, "selection.csv")
    f = pd.concat([z, ctl], axis=1).assign(fixed=fixed, rolling=rolling)
    assert not f.loc[~x.eligible].any().any()
    # The previous scoring helpers use A_high as their local baseline.
    t = x.assign(A_high=x.base)
    jr = t[t.source.eq("JRDB")]
    jra = t[t.source.eq("JRA")]

    def calc(q, names, ci=False):
        return s.groups(q, f.loc[q.index, names], ci)

    early = calc(jr[jr.year < 2024], z.columns)
    late = calc(jr[jr.year >= 2024], z.columns, True)
    table = labels.set_index("rule")
    for k, v in [
        ("early", early),
        ("late", late),
        ("all", calc(jr, z.columns)),
        ("official", calc(jra, z.columns)),
    ]:
        table = table.join(v.add_prefix(k + "_"))
    table["pass_train"] = (early.tickets >= 50) & (early.zero_top1 > 100)
    table["pass_late"] = (
        (late.roi_adj_lo > 100)
        & (late.combined_adj_lo > 100)
        & (late.net_adj_lo > 0)
        & (late.zero_top1 > 100)
        & (late.combined_zero_top1 > 100)
    )
    table["pass_both"] = table.pass_train & table.pass_late
    assert table.pass_train.equals(
        choices[choices.year.eq(2024)].set_index("rule").passed
    )
    write(table.reset_index(), "candidates.csv")
    results = []
    coverage = []
    for src, q in t.groupby("source"):
        periods = dict(
            all=q,
            early=q[q.year < 2024],
            late=q[q.year >= 2024],
            walk=q[q.year >= 2023],
        )
        for y, v in q.groupby("year"):
            periods[str(y)] = v
            if src == "JRDB":
                periods[f"without_{y}"] = q[q.year != y]
            coverage.append(
                dict(
                    source=src,
                    year=y,
                    races=v.race_id.nunique(),
                    base=v.base.sum(),
                    eligible=v[v.eligible].race_id.nunique(),
                    mid=v[v.eligible & v.mid].race_id.nunique(),
                )
            )
        for k, v in periods.items():
            if v.empty:
                continue
            cols = ["main", *ctl.columns, "fixed"]
            if k in ["late", "walk", "2023", "2024", "2025", "2026"]:
                cols.append("rolling")
            if k in ["all", "early", "late", "walk"] or k.isdigit():
                cols += list(z.columns[1:])
            a = calc(v, cols, src == "JRDB" and k in ["all", "late", "walk"])
            results.append(
                a.rename_axis("rule").reset_index().assign(source=src, period=k)
            )
    write(pd.DataFrame(coverage), "coverage.csv")
    write(pd.concat(results, ignore_index=True), "results.csv")
    daily = (
        f.assign(base=x.base)
        .mul(x.paid - 100, axis=0)
        .groupby([x.source, x.race_date])
        .sum()
        .reset_index()
    )
    daily.loc[daily.race_date.lt("2023"), "rolling"] = np.nan
    write(daily, "daily-net.csv")
    x[
        [
            "race_id",
            "horse_id",
            "horse_number",
            "source",
            "race_date",
            "decision",
            "low",
            "base",
            "old",
            "eligible",
            "A_win",
            "D_win",
            "D_rank",
            "market_rank",
            "p",
            "A_ev",
            "D_ev",
            "mean_ev",
            "paid",
            "win",
            "refund",
        ]
    ].join(f).to_parquet(OUT / "audit.parquet", index=False)
    changes = x.copy()
    for y in range(2023, 2027):
        changes["paid"] = x.paid.mask(x.year.ge(y) | x.source.eq("JRA"), 999999)
        assert s.choose(changes, z)[1][x.year == y].equals(rolling[x.year == y])
    return f, dict(
        selected=choices[choices.selected][["year", "rule"]].to_dict("records"),
        unique=int(np.unique(z.to_numpy().T, axis=0).shape[0]),
        pass_train=table.index[table.pass_train].tolist(),
        pass_late=table.index[table.pass_late].tolist(),
        qualified=table.index[table.pass_both].tolist(),
    )


def outcomes(x):
    names = [
        "track_code",
        "field_size",
        "p_reach",
        "p_start",
        "p_late_fastest",
        "name",
        "s3",
        "s4",
        "rank_end",
        "real_finish",
        "final",
        "quote",
        "prev_finish",
        "trip_change",
    ]
    info = pd.read_parquet(
        s.prev.file("swap", "settled.parquet"), columns=KEY + names + ["win", "paid"]
    )
    v = x.merge(info, on=KEY + ["win", "paid"], how="left", validate="1:1")
    assert (
        v[KEY].equals(x[KEY])
        and v.track_code.notna().sum() == 59600
        and v.loc[v.old, "name"].notna().all()
    )
    v["front"] = v.s4.le(3).astype(float).where(v.s4.notna())
    v["kick"] = v.rank_end.le(3).astype(float).where(v.rank_end.notna())
    v["price_change"] = v.final / v.low
    v["shorter"] = v.price_change.lt(1)
    v["debut"] = v.class_name.eq("新馬")
    v["turf"] = v.track_code.eq(1)
    v["fav_win"] = (v.market_rank.eq(1) & v.win).groupby(v.race_id).transform("any")
    v["dtop_win"] = (v.D_rank.eq(1) & v.win).groupby(v.race_id).transform("any")
    v["other_top3_win"] = (
        (v.D_rank.le(3) & v.win & ~v.old).groupby(v.race_id).transform("any")
    )
    return v


def probability(t):
    # Conditional on 7 winners, each subset has weight product(p/(1-p)).
    def poly(t, k):
        f = np.array([1.0])
        for p in t[k]:
            f = np.convolve(f, [1.0, p / (1 - p)])[:8]
        return np.pad(f, (0, 8 - len(f)))

    r = []
    for key in ["p", "D_win", "A_win", "support"]:
        total = poly(t, key)[7]
        ranks = sorted(t.D_rank.unique())
        polys = [poly(t[t.D_rank == j], key) for j in ranks]
        anypair = fixed = check = 0.0
        for wins in itertools.combinations_with_replacement(range(len(ranks)), 7):
            h = np.bincount(wins, minlength=len(ranks))
            mass = np.prod([a[b] for a, b in zip(polys, h)]) / total
            check += mass
            if sum(sorted(h)[-2:]) >= 6:
                anypair += mass
            if sum(c for j, c in zip(ranks, h) if j in [3, 5]) >= 6:
                fixed += mass
        assert np.isclose(check, 1)
        subset = t[t.mid & t.rank35]
        a, b = poly(subset, key), poly(t[~(t.mid & t.rank35)], key)
        r.append(
            dict(
                model=key,
                expected=t[key].sum(),
                expected_2022=t.loc[t.year.eq(2022), key].sum(),
                p_zero_2022=np.prod(1 - t.loc[t.year.eq(2022), key]),
                mid_seven=poly(t[t.mid], key)[7] / total,
                ranks35_six=fixed,
                any_pair_six=anypair,
                mid35_six=(a[7] + a[6] * b[1]) / total,
            )
        )
    write(pd.DataFrame(r), "chance.csv")


def analyze(x, flags):
    y = x[x.old & x.source.eq("JRDB")]
    assert (len(y), y.win.sum(), y.paid.sum(), y.mid.sum()) == (104, 7, 21470, 94)
    probability(y)
    groups = {}

    def add(label, q):
        if q.empty:
            return
        w = q[q.win]
        groups[label] = dict(
            n=len(q),
            hits=len(w),
            stake=100 * len(q),
            roi=q.paid.mean(),
            net=q.paid.sum() - 100 * len(q),
            quote_roi=q.quote.mean(),
            expected=q.p.sum(),
            expected_D=q.D_win.sum(),
            expected_market=q.support.sum(),
            no_win=np.prod(1 - q.p),
            top2=q.top2.sum(),
            top3=q.top3.sum(),
            runner_up=(q.real_finish == 2).sum(),
            median_finish=q.real_finish.median(),
            n4=q.s4.count(),
            in_front=q.front.sum(),
            strong_finish=q.kick.sum(),
            shortened=q.shorter.sum(),
            median_change=q.price_change.median(),
            **{
                k: q[k].mean()
                for k in [
                    "turf",
                    "debut",
                    "field_size",
                    "D_rank",
                    "A_rank",
                    "market_rank",
                    "D_win",
                    "A_win",
                    "p",
                    "support",
                    "low",
                    "final",
                    "D_ev",
                    "A_ev",
                    "mean_ev",
                    "gap",
                    "cv",
                    "span",
                    "d3gap",
                    "top",
                    "top3sum",
                    "favsupport",
                    "disagree",
                    "p_reach",
                    "p_start",
                    "p_late_fastest",
                    "pace",
                    "blend",
                    "dtop_win",
                    "fav_win",
                    "other_top3_win",
                ]
            },
        )

    add("all", y)
    for col in [
        "D_rank",
        "class_name",
        "distance",
        "year",
        "track_code",
        "mid",
        "rank35",
        "win",
        "shorter",
        "front",
        "kick",
        "disagree",
        "D_add",
    ]:
        for v, t in y.groupby(col):
            add(f"{col}_{v}", t)
    for label, t in [
        ("all", y),
        ("2022", y[y.year.eq(2022)]),
        ("23-25", y[y.year.between(2023, 2025)]),
    ]:
        add(label, t)
        for k, v in dict(
            mid35=t.mid & t.rank35,
            mid_other=t.mid & ~t.rank35,
            d3=t.D_rank.eq(3),
            d5=t.D_rank.eq(5),
            fav=t.top.ge(0.30),
            notfav=t.top.lt(0.30),
            young=t.class_name.isin(["新馬", "未勝利"]),
            other=~t.class_name.isin(["新馬", "未勝利"]),
            before=t.disagree,
            after=~t.disagree,
            front=t.front.eq(1),
            off=t.front.eq(0),
            kick=t.kick.eq(1),
            both=t.front.eq(1) | t.kick.eq(1),
            early=t.D_rank.le(3),
            late=t.D_rank.gt(3),
        ).items():
            add(label + "_" + k, t[v])
        same = x[x.race_id.isin(t.race_id) & ~x.old]
        for k, v in dict(
            D35=same.rank35,
            D46=same.D_rank.isin([4, 6]),
            D1=same.D_rank.eq(1),
            market1=same.market_rank.eq(1),
        ).items():
            add(label + "_sameRace_" + k, same[v])
    new = x[x.source.eq("JRDB") & x.eligible & x.mid & x.D_rank.isin([3, 4, 5, 6])]
    for r, v in new.groupby("D_rank"):
        add("outside_D" + str(r), v)
        add(
            "outside_D" + str(r) + "_under",
            v[
                (v[["A_ev", "D_ev", "mean_ev"]].max(axis=1) < 2)
                & (v.D_ev >= 1)
                & (v.gap >= 3)
            ],
        )
    write(pd.DataFrame(groups).T.rename_axis("slice").reset_index(), "breakdown.csv")
    cols = KEY + [
        "name",
        "distance",
        "class_name",
        "track_code",
        "D_rank",
        "A_rank",
        "market_rank",
        "p",
        "D_win",
        "A_win",
        "mean_ev",
        "D_ev",
        "A_ev",
        "gap",
        "support",
        "cv",
        "top",
        "p_reach",
        "blend",
        "s3",
        "s4",
        "rank_end",
        "real_finish",
        "final",
        "paid",
        "win",
        "refund",
    ]
    write(y[cols], "r009.csv")
    write(x[cols].join(flags).loc[flags.any(axis=1)], "added.csv", OUT)

    def fisher(a, b):
        return float(
            fisher_exact([[q.win.sum(), len(q) - q.win.sum()] for q in (a, b)]).pvalue
        )

    return dict(
        year_p=fisher(y[y.year.eq(2022)], y[y.year.between(2023, 2025)]),
        rank_p=fisher(y[y.rank35], y[~y.rank35]),
        distance_p=fisher(y[y.mid], y[~y.mid]),
    )


def main():
    OUT.mkdir(exist_ok=True)
    x = load()
    z, ctl, labels = masks(x)
    flags, report = ledger(x, z, ctl, labels)
    report.update(
        analyze(outcomes(x), flags),
        inputs={
            **s.prev.FILES,
            "protocol": s.digest(HERE / "protocol.md"),
            "code": s.digest(HERE / "study.py"),
            "skip": s.digest(PREV / "skip.py"),
            "prior_audit": s.digest(s.OUT / "audit.parquet"),
        },
        production_changed=False,
    )
    (HERE / "checks.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print({k: v for k, v in report.items() if k != "inputs"})


if __name__ == "__main__":
    main()
