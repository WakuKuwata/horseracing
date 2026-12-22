"""Fixed conservative tickets plus selections restricted to races A skipped."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "odds-integrated-20261211"
sys.path.insert(0, str(PREV))
import compare as prev  # noqa: E402

OUT = prev.ROOT / "odds-skip-20261211-v1"
NBOOT = 100000
ALPHA = 0.05 / 101


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data():
    x = prev.load()
    ref = json.loads((PREV / "checks.json").read_text())["files"]
    assert digest(PREV / "compare.py") == ref["compare.py"]
    assert all(ref[k] == v for k, v in prev.FILES.items())
    cols = prev.KEY + ["distance", "class_name"]
    d = pd.read_parquet(
        prev.ROOT / "odds-swap-20261211-v1/decision.parquet", columns=cols
    )
    x = x.merge(d, on=prev.KEY, how="left", validate="1:1")
    assert x.distance.notna().sum() == 59600
    x["skipped"] = ~x.groupby("race_id").A_current.transform("any")
    x["D_add"] = x.skipped & x.D_high
    x["rank_add"] = x.skipped & prev.rules(x)
    x["primary"] = x.D_add | x.rank_add
    old = pd.read_parquet(prev.OUT / "audit.parquet")
    assert x[prev.KEY].equals(old[prev.KEY])
    assert x.primary.equals(old.new_races) and x.A_high.equals(old.conservative)
    assert not (x.D_add & x.rank_add).any()
    assert x.loc[x.skipped].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 3311,
        "JRA": 114,
    }
    return x


def candidates(x):
    models = "DEFGHAIJ"
    pred = x[[k + "_win" for k in models]]
    ranks = x[[k + "_rank" for k in models]]
    p = pred.mean(axis=1)
    r = p.groupby(x.race_id).rank(method="min", ascending=False)
    m = x.market_rank
    o = x.low
    disagree = ~((r == 1) & (m == 1)).groupby(x.race_id).transform("any")
    compact = (
        p.groupby(x.race_id).transform("max")
        - p.where(r <= 5).groupby(x.race_id).transform("min")
        <= 0.15
    )
    outside = x.skipped & ~x.groupby("race_id").primary.transform("any")
    mid = x.D_rank.between(4, 7) & (m <= 7)
    families = [
        ("主案", x.primary),
        ("順位緩和", x.rank_add),
        ("D現行", x.D_current),
        ("8案いずれか現行", x[[k + "_current" for k in models]].any(axis=1)),
        ("平均5位と人気差3", (r <= 5) & (m - r >= 3) & (p * o > 1.2)),
        ("平均3位と人気差1", (r <= 3) & (m - r >= 1) & (p * o > 1.2)),
        ("首位不一致の平均1位", disagree & (r == 1) & (p * o >= 1)),
        ("平均4〜7位かつ人気7位以内", r.between(4, 7) & (m <= 7) & (p * o >= 1)),
        ("展開5予測", mid & (x.pace * o >= 1)),
        ("先行・上位敗戦・血統等", mid & ((x.blend + x.upside) * o / 2 >= 1)),
    ]
    filters = [
        ("制限なし", x.skipped),
        ("30倍以下", o <= 30),
        ("平均5%以上", p >= 0.05),
        ("変動係数10%以下", pred.std(axis=1, ddof=0) / p <= 0.10),
        ("順位幅2以内", ranks.max(axis=1) - ranks.min(axis=1) <= 2),
        ("上位5頭差15pt以内", compact),
        ("首位不一致", disagree),
        ("1400m以下", x.distance <= 1400),
        ("1400m超", x.distance > 1400),
        ("新馬・未勝利", x.class_name.isin(["新馬", "未勝利"])),
    ]
    order = (
        x.assign(avg=p)
        .sort_values(["avg", "horse_number"], ascending=[False, True])
        .index
    )
    masks = {}
    names = []
    for i, (family, match) in enumerate(families):
        for j, (cond, test) in enumerate(filters):
            k = f"R{i * 10 + j + 1:03d}"
            ok = (match & test & (x.skipped if i < 2 else outside)).fillna(False)
            ix = order[ok.loc[order].to_numpy(bool)]
            sel = ix[~x.race_id.loc[ix].duplicated()]
            masks[k] = x.index.isin(sel)
            names.append(
                dict(
                    rule=k,
                    family=family,
                    condition=cond,
                    area="主案内" if i < 2 else "主案外",
                )
            )
    z = pd.DataFrame(masks, index=x.index)
    assert (
        z.groupby(x.race_id).sum().max().max() == 1
        and not z.loc[~x.skipped].any().any()
    )
    assert not z.iloc[:, 20:].loc[~outside].any().any()
    return z, pd.DataFrame(names)


def select(train, flags, year):
    # Only prior JRDB settlement rows are passed to the selector.
    assert (train.year < year).all() and train.source.eq("JRDB").all()
    f = flags.loc[train.index]
    n = f.sum()
    paid = f.mul(train.paid, axis=0)
    a = pd.DataFrame(
        dict(
            year=year,
            tickets=n,
            roi=paid.sum() / n,
            zero1=(paid.sum() - paid.max()) / n,
        )
    )
    a["passed"] = (a.tickets >= 50) & (a.zero1 > 100)
    passed = a[a.passed].sort_values(
        ["zero1", "tickets"], ascending=False, kind="stable"
    )
    chosen = passed.index[0] if len(passed) else None
    a["selected"] = a.index == chosen
    return chosen, a.rename_axis("rule").reset_index()


def choose(x, z):
    selector = []
    rolling = pd.Series(False, index=x.index)
    fixed = rolling.copy()
    for y in range(2023, 2027):
        k, table = select(
            x.loc[x.source.eq("JRDB") & x.year.lt(y), ["source", "year", "paid"]], z, y
        )
        selector.append(table)
        if k:
            rolling |= z[k] & x.year.eq(y)
            if y == 2024:
                fixed = z[k].copy()
    return fixed, rolling, pd.concat(selector, ignore_index=True)


def metrics(t, z):
    rows = []
    for k, m in z.items():
        v = t.loc[m]
        zero2 = (v.paid.sum() - v.paid.nlargest(2).sum()) / len(v) if len(v) else np.nan
        rows.append(dict(rule=k, zero_top2=zero2, **prev.stats(t, m)))
    return pd.DataFrame(rows).set_index("rule")


def boot(t, z):
    # Resample the same entire racing dates for every candidate. No-ticket replicates
    # count as zero gain and cannot certify a positive edge.
    n = z.groupby(t.race_date).sum()
    pay = z.mul(t.paid, axis=0).groupby(t.race_date).sum()
    b = t.A_high.groupby(t.race_date).sum()
    bp = (t.A_high * t.paid).groupby(t.race_date).sum()
    assert n.index.equals(b.index) and n.index.equals(bp.index)
    mat = np.column_stack([b, bp, n, pay]).astype(float)
    rng = np.random.default_rng(1211)
    sim = np.empty((NBOOT, mat.shape[1]))
    for i in range(0, NBOOT, 2000):
        w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=2000)
        sim[i : i + 2000] = w @ mat
    nb, pb = sim[:, :1], sim[:, 1:2]
    ns, ps = np.split(sim[:, 2:], 2, axis=1)
    out = {}

    def bounds(name, a):
        out[name + "_lo"], out[name + "_hi"], out[name + "_adj_lo"] = np.quantile(
            a, [0.025, 0.975, ALPHA], axis=0
        )

    total = (ps + pb) / np.maximum(1, ns + nb)
    bounds("roi", ps / np.maximum(1, ns))
    bounds("combined", total)
    bounds("net", ps - ns * 100)
    bounds("diff", total - pb / np.maximum(1, nb))
    out["no_bets"] = (ns == 0).mean(axis=0)
    a = pd.DataFrame(out, index=z.columns)
    a.loc[n.sum().eq(0), ["roi_lo", "roi_hi", "roi_adj_lo"]] = np.nan
    return a


def groups(t, flags, ci=False):
    plus = flags.add(t.A_high, axis=0).astype(bool)
    assert not flags.loc[t.A_high].any().any()
    a = metrics(t, flags)
    b = metrics(t, plus)
    assert a.tickets.add(t.A_high.sum()).equals(b.tickets)
    assert (
        (a.profit + t.loc[t.A_high, "paid"].sum() - 100 * t.A_high.sum())
        .eq(b.profit)
        .all()
    )
    res = a.join(b.add_prefix("combined_"))
    if ci:
        res = res.join(boot(t, flags))
    return res


def main():
    OUT.mkdir(exist_ok=True)
    x = data()
    z, names = candidates(x)
    fixed, rolling, picks = choose(x, z)
    flags = pd.DataFrame(
        dict(
            base=False,
            primary=x.primary,
            D=x.D_add,
            rank=x.rank_add,
            fixed=fixed,
            rolling=rolling,
        )
    )
    flags = pd.concat([flags, z], axis=1)
    assert not flags.loc[~x.skipped].any().any()

    def write(df, name, path=HERE):
        df.to_csv(path / name, index=False, float_format="%.6f")

    write(picks, "selection.csv")
    changes = []
    coverage = []
    for src, t in x.groupby("source"):
        for year, u in t.groupby("year"):
            coverage.append(
                dict(
                    source=src,
                    year=year,
                    races=u.race_id.nunique(),
                    skipped=u.loc[u.skipped, "race_id"].nunique(),
                    days=u.race_date.nunique(),
                )
            )
        tests = {
            "all": t,
            "late": t[t.year >= 2024],
            "early": t[t.year < 2024],
            "walk": t[t.year >= 2023],
        }
        for y, u in t.groupby("year"):
            tests[str(y)] = u
            if src == "JRDB":
                tests["without_" + str(y)] = t[t.year != y]
        for period, u in tests.items():
            if u.empty:
                continue
            ci = src == "JRDB" and period in ("all", "late", "walk")
            active = flags.loc[u.index]
            if period not in ("late", "walk", "2023", "2024", "2025", "2026"):
                active = active.drop(columns="rolling")
            if period != "late":
                active = active.drop(columns=z.columns.difference(["R001", "R009"]))
            a = groups(u, active, ci=ci)
            changes.append(a.assign(source=src, period=period).reset_index())
    write(pd.DataFrame(coverage), "coverage.csv")
    r = pd.concat(changes, ignore_index=True)
    write(
        r.loc[~r.rule.str.startswith("R") | r.rule.isin(["R001", "R009"])],
        "results.csv",
    )
    # The full-period and pre-period figures of all rules are descriptive only.
    dev = x[x.source.eq("JRDB") & x.year.lt(2024)]
    allj = x[x.source.eq("JRDB")]
    official = x[x.source.eq("JRA")]
    idx = flags[["primary", *z.columns]]

    def score(t):
        return metrics(t, idx.loc[t.index])[
            ["tickets", "hits", "roi", "profit", "zero_top1", "zero_top2"]
        ]

    early = score(dev)
    grid = (
        early.add_prefix("early_")
        .join(score(allj).add_prefix("all_"))
        .join(score(official).add_prefix("official_"))
    )
    hold = r[(r.source == "JRDB") & (r.period == "late")].set_index("rule")
    grid = grid.join(hold.drop(columns=["period", "source"]).add_prefix("late_"))
    grid["train_pass"] = (grid.early_tickets >= 50) & (grid.early_zero_top1 > 100)
    grid["late_pass"] = (
        (grid.late_roi_adj_lo > 100)
        & (grid.late_combined_adj_lo > 100)
        & (grid.late_net_adj_lo > 0)
        & (grid.late_zero_top1 > 100)
        & (grid.late_combined_zero_top1 > 100)
    )
    grid["qualified"] = grid.train_pass & grid.late_pass
    write(
        grid.rename_axis("rule").reset_index().merge(names, on="rule", how="left"),
        "candidates.csv",
    )
    daily = []
    for src, t in x.groupby("source"):
        f = flags.loc[t.index, ["primary", "fixed", "rolling", "R001", "R009"]].assign(
            base=t.A_high
        )
        d = f.mul(t.paid - 100, axis=0).groupby(t.race_date).sum()
        d["combined"] = d.base + d.primary
        d.loc[d.index < "2023", "rolling"] = np.nan
        daily.append(d.reset_index().assign(source=src))
    write(pd.concat(daily), "daily-net.csv")
    tickets = x[
        prev.KEY
        + [
            "A_rank",
            "D_rank",
            "distance",
            "class_name",
            "A_win",
            "D_win",
            "market_rank",
            "A_high",
            "skipped",
            "paid",
            "refund",
            "win",
        ]
    ].join(flags.drop(columns="base"))
    tickets.to_parquet(OUT / "audit.parquet", index=False)
    show = tickets.loc[
        tickets.A_high | tickets.primary | tickets.fixed | tickets["rolling"]
    ].copy()
    write(
        show.loc[
            :, ~show.columns.str.startswith("R") | show.columns.isin(["R001", "R009"])
        ],
        "tickets.csv",
        OUT,
    )
    # Check invariance to replacing every payout in the evaluation period.
    a = x.copy()
    a.loc[(a.year >= 2024) | a.source.eq("JRA"), "paid"] = 999999
    assert choose(a, z)[0].equals(fixed)
    assert not (x.primary & x.A_high).any()
    assert x.loc[x.primary & x.source.eq("JRDB"), "paid"].sum() == 24450
    assert z.R001.sum() == x[x.primary].race_id.nunique()
    assert grid.loc[z.columns, "train_pass"].equals(
        picks[picks.year.eq(2024)].set_index("rule").passed
    )
    for y in range(2023, 2027):
        changed = x.copy()
        changed.loc[(x.year >= y) | x.source.eq("JRA"), "paid"] = 0
        assert choose(changed, z)[1].loc[x.year.eq(y)].equals(rolling.loc[x.year.eq(y)])
    counts = dict(
        trained=int(grid.train_pass.sum()),
        passed=int(grid.qualified.sum()),
        positive=int((grid.all_roi > 100).sum()),
        both=int(((grid.early_roi > 100) & (grid.late_roi > 100)).sum()),
    )
    report = dict(
        seed=1211,
        draws=NBOOT,
        lower_tail=ALPHA,
        main_plus_100=counts,
        distinct_100=int(np.unique(z.to_numpy().T, axis=0).shape[0]),
        selected=picks[picks.selected][["year", "rule"]].to_dict("records"),
        qualified=grid[grid.qualified].index.tolist(),
        production_changed=False,
        inputs={
            **prev.FILES,
            "compare.py": digest(PREV / "compare.py"),
            "protocol.md": digest(HERE / "protocol.md"),
            "skip.py": digest(HERE / "skip.py"),
            "prior_audit": digest(prev.OUT / "audit.parquet"),
        },
    )
    (HERE / "checks.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(counts, report["selected"], report["qualified"])


if __name__ == "__main__":
    main()
