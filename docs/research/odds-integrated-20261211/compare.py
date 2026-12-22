"""Run from repo root with live/.venv/bin/python. No live input writes."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "artifacts/jrdb-morning-dataset"
OUT = ROOT / "odds-integrated-20261211-v1"
KEY = ["race_id", "horse_id", "horse_number", "source", "decision", "low", "race_date"]
FILES = {}
GATES = []


def stamp(path):
    FILES[path.name if path.parent == HERE else str(path.relative_to(ROOT))] = (
        hashlib.sha256(path.read_bytes()).hexdigest()
    )
    return path


def file(d, f):
    return stamp(ROOT / f"odds-{d}-20261211-v1" / f)


def load():
    x = (
        pd.read_parquet(file("offset", "scored.parquet"))
        .sort_values(["race_date", "decision", "race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert len(x) == 60205 and x.race_id.nunique() == 4066
    assert x.race_date.between("2021-12-12", "2026-12-11").all()
    assert (
        x.groupby("race_id")[["source", "decision", "race_date"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert (
        x.slot.eq("t15").all() and not x.duplicated(["race_id", "horse_number"]).any()
    )
    assert np.allclose(x.p_win, x.A_win) and not (x.win & x.refund).any()
    assert (x.paid.gt(0) == (x.win | x.refund)).all()
    x["year"] = x.race_date.str[:4].astype(int)
    x["d_p"] = x.D_win
    for d, cols, expected in [
        (
            "swap",
            ["adaptive", "sim", "new_total", "p_late_total", "p_run_total"],
            59600,
        ),
        ("upside", ["joint", "enhanced"], 47510),
        ("break", ["blend"], 59600),
    ]:
        y = pd.read_parquet(file(d, "decision.parquet"), columns=KEY + ["d_p"] + cols)
        assert len(y) == expected and y[cols].notna().all().all()
        x = x.merge(y, on=KEY + ["d_p"], how="left", validate="1:1")
        assert x[cols].notna().sum().eq(expected).all()
    x["pace"] = x[["adaptive", "sim", "new_total", "p_late_total", "p_run_total"]].mean(
        axis=1, skipna=False
    )
    x["upside"] = x[["joint", "enhanced"]].mean(axis=1, skipna=False)
    assert x[x.pace.isna()].race_id.nunique() == 36
    return x


def rules(x):
    g = x.groupby("race_id")
    mr = g.low.rank(method="min")
    assert mr.equals(x.market_rank.astype(float))
    current = []
    relaxed = []
    ev = []
    for model in "DEFGHAIJ":
        p = x[model + "_win"]
        r = g[model + "_win"].rank(method="min", ascending=False)
        ok = (r <= 3) & (mr - r >= 3)
        e = p * x.low
        ev.append(e)
        current.append(ok & (e > 1.2))
        relaxed.append((r <= 5) & (mr - r >= 3) & (e > 2))
        assert (current[-1] == x[model + "_current"]).all() and (
            (ok & (e > 2)) == x[model + "_high"]
        ).all()
    rank = (
        (~np.any(current, axis=0)) & np.any(relaxed, axis=0) & (np.mean(ev, axis=0) > 2)
    )
    assert rank[x.source.eq("JRDB")].sum() == 173
    return pd.Series(rank, index=x.index)


def make(x, rank, year, strict):
    train = x.source.eq("JRDB") & x.year.lt(year)
    pick = x.A_current.copy()
    parts = {}
    for k in ["D", "rank", "pace", "upside", "blend"]:
        if k in ("D", "rank"):
            m = (x.D_high if k == "D" else rank) & ~pick
        else:
            eligible = (
                ~x.race_id.isin(x.loc[pick, "race_id"])
                & x.D_rank.between(4, 7)
                & x.market_rank.le(7)
                & (x[k] * x.low >= 1)
            )
            indices = (
                x.loc[eligible]
                .sort_values([k, "horse_number"], ascending=[False, True])
                .drop_duplicates("race_id")
                .index
            )
            m = pd.Series(x.index.isin(indices), index=x.index)
        a = x.loc[train & m, "paid"]
        passed = len(a) >= 50 and a.sum() - a.max() > 100 * len(a)
        use = bool(passed or (not strict and k in ("D", "rank")))
        GATES.append(
            dict(
                year=year,
                strict=strict,
                leg=k,
                n=len(a),
                roi=a.mean(),
                zero_max=(a.sum() - a.max()) / len(a) if len(a) else np.nan,
                passed=bool(passed),
                used=use,
            )
        )
        if use:
            pick = pick | m
            parts[k] = m
    return pick, parts


def archive(x):
    # Descriptive only. The historical choices may be informed by the entire period.
    old = pd.read_parquet(file("swap", "old.parquet"), columns=KEY + ["paid"])
    assert len(old.merge(x, on=KEY + ["paid"], validate="1:1")) == 2721
    selected = [old]
    for d, f in [("upset", "combined"), ("upside", "union"), ("break", "combo")]:
        a = pd.read_csv(file(d, f + "-ja.csv"), dtype=str).rename(
            columns={
                "日付": "race_date",
                "レースID": "race_id",
                "馬ID": "horse_id",
                "馬番": "horse_number",
                "出所": "source",
                "オッズ出所": "source",
                "時点単勝": "low",
                "払戻円": "paid",
            }
        )
        a = a.astype({"horse_number": int, "low": float, "paid": int})
        b = a.merge(
            x, on=[c for c in KEY if c != "decision"] + ["paid"], validate="1:1"
        )
        assert len(a) == len(b)
        delta = (
            pd.to_timedelta(b["判断時刻JST"]).dt.total_seconds() - b.decision * 60
        ).abs()
        assert (delta < 1.01).all(), delta.max()
        selected.append(b[KEY + ["paid"]])
    a = pd.concat(selected, ignore_index=True)
    assert not a.race_id.duplicated().any() and len(a) == 3652
    return x.merge(
        a[KEY].assign(legacy=True), on=KEY, how="left", validate="1:1"
    ).legacy.eq(True)


def build(x):
    rank = rules(x)
    expanded, parts = make(x, rank, 2024, False)
    strict, _ = make(x, rank, 2024, True)
    a = x.A_current
    roll = a.copy()
    for y in range(2023, 2027):
        use, _ = make(x, rank, y, True)
        roll.loc[x.year.eq(y)] = use[x.year.eq(y)]
    old = archive(x)
    z = dict(
        current=a,
        conservative=x.A_high,
        expanded=expanded,
        added=expanded & ~a,
        new_races=expanded & ~x.race_id.isin(x.loc[a, "race_id"]),
        same_races=expanded & ~a & x.race_id.isin(x.loc[a, "race_id"]),
        new_only=a | (expanded & ~x.race_id.isin(x.loc[a, "race_id"])),
        removed=a & ~x.A_high,
        D120=x.D_current,
        D200=x.D_high,
        strict=strict,
        strict_added=strict & ~a,
        rolling=roll,
        rolling_added=roll & ~a,
        archive=old,
        archive_with_current=old | a,
        archive_added=old & ~a,
    )
    z.update({"extra_" + k: m for k, m in parts.items()})
    assert (expanded | a).equals(expanded) and not (x.A_high & ~a).any()
    assert sum(int(m.sum()) for m in parts.values()) == int((expanded & ~a).sum())
    return pd.DataFrame(z, dtype=bool)


def stats(t, m):
    v = t[m].copy()
    v["net"] = v.paid - 100
    days = v.groupby("race_date").net.sum().reindex(t.race_date.unique(), fill_value=0)
    cash = np.r_[0, days.cumsum().to_numpy()]
    # Count races with no wins, ignoring races with only refunded stakes.
    hits = v.loc[~v.refund].groupby("race_id", sort=False).win.any()
    streak = (~hits).groupby(hits.cumsum()).sum().max() if len(hits) else 0
    n = len(v)

    def safe(a, b):
        return a / b if b else np.nan

    return dict(
        universe=t.race_id.nunique(),
        days=len(days),
        races=v.race_id.nunique(),
        tickets=n,
        hits=int(v.win.sum()),
        refunds=int(v.refund.sum()),
        hit_pct=safe(v.win.sum() * 100, n),
        paid=int(v.paid.sum()),
        profit=int(days.sum()),
        roi=v.paid.mean(),
        red_days=int((days < 0).sum()),
        bet_days=v.race_date.nunique(),
        day_sd=days.std(ddof=0),
        worst_day=days.min(),
        day_drawdown=(np.maximum.accumulate(cash) - cash).max(),
        losing_races=streak,
        zero_top1=safe(v.paid.sum() - v.paid.nlargest(1).sum(), n),
        zero_top3=safe(v.paid.sum() - v.paid.nlargest(3).sum(), n),
        zero_best_day=safe(v.paid.sum() - v.groupby("race_date").paid.sum().max(), n),
    )


def interval(t, z):
    n = z.groupby(t.race_date).sum()
    paid = z.mul(t.paid, axis=0).groupby(t.race_date).sum()
    rng = np.random.default_rng(1211)
    weights = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=10000).astype(
        float
    )
    count = weights @ n.to_numpy()
    returns = weights @ paid.to_numpy()
    roi = returns / np.where(count == 0, np.nan, count)
    pnl = returns - count * 100

    def bounds(row, label, sample):
        if np.isfinite(sample).any():
            row[label + "_lo"], row[label + "_hi"] = np.nanquantile(
                sample, [0.025, 0.975]
            )

    out = {}
    for i, k in enumerate(n.columns):
        a = {}
        bounds(a, "roi", roi[:, i])
        bounds(a, "delta", roi[:, i] - roi[:, 0])
        bounds(a, "profit_delta", pnl[:, i] - pnl[:, 0])
        out[k] = a
    return out


def collect(x, z):
    results = []
    for src, t in x.groupby("source"):
        tests = {
            "all": t,
            "early": t[t.year < 2024],
            "late": t[t.year >= 2024],
            "walk": t[t.year >= 2023],
        }
        for year, u in t.groupby("year"):
            tests[str(year)] = u
            if src == "JRDB":
                tests["without_" + str(year)] = t[t.year != year]
        for scope, u in tests.items():
            if u.empty:
                continue
            flags = z.loc[u.index]
            ci = (
                interval(u, flags)
                if src == "JRDB" and scope in ("all", "early", "late", "walk")
                else {}
            )
            base = stats(u, flags.current)
            for k, m in flags.items():
                if (
                    k.startswith("rolling")
                    and scope != "walk"
                    and (
                        scope in ("early", "all", "2021", "2022")
                        or scope.startswith("without")
                    )
                ):
                    continue
                row = stats(u, m)
                results.append(
                    dict(
                        source=src,
                        period=scope,
                        rule=k,
                        **row,
                        delta=row["roi"] - base["roi"],
                        profit_delta=row["profit"] - base["profit"],
                        **ci.get(k, {}),
                    )
                )
    return pd.DataFrame(results)


def main():
    OUT.mkdir(exist_ok=True)
    stamp(HERE / "compare.py")
    stamp(HERE / "protocol.md")
    x = load()
    z = build(x)
    r = collect(x, z)

    def write(df, path):
        df.to_csv(path, index=False, float_format="%.5f")

    write(pd.DataFrame(GATES).drop_duplicates(), HERE / "selection.csv")
    write(r, HERE / "results.csv")
    write(
        x.groupby(["source", "year"])
        .agg(
            races=("race_id", "nunique"),
            days=("race_date", "nunique"),
            runners=("race_id", "size"),
        )
        .reset_index(),
        HERE / "coverage.csv",
    )
    daily = []
    for src, t in x.groupby("source"):
        f = z.loc[t.index]
        n = f.groupby(t.race_date).sum()
        yen = f.mul(t.paid, axis=0).groupby(t.race_date).sum()
        daily.append((yen - 100 * n).reset_index().assign(source=src))
    write(pd.concat(daily), HERE / "daily-net.csv")
    audit = pd.concat(
        [
            x[
                KEY
                + [
                    "market_rank",
                    "A_win",
                    "A_rank",
                    "D_win",
                    "D_rank",
                    "paid",
                    "refund",
                    "win",
                ]
            ],
            z,
        ],
        axis=1,
    )
    audit.to_parquet(OUT / "audit.parquet", index=False)
    write(audit.loc[z.expanded | z["rolling"]], OUT / "tickets.csv")
    # Spot-check previously published reference values before recording a decision.
    all_r = r[r.period.eq("all")].set_index(["source", "rule"])
    for src, rule, count, hits, paid in [
        ("JRDB", "current", 663, 60, 65580),
        ("JRA", "current", 18, 3, 3440),
        ("JRDB", "D200", 151, 20, 33560),
        ("JRDB", "archive", 3533, 491, 464150),
        ("JRA", "archive", 119, 14, 13010),
    ]:
        assert tuple(all_r.loc[(src, rule), ["tickets", "hits", "paid"]]) == (
            count,
            hits,
            paid,
        )
    late = r[r.period.eq("late") & r.source.eq("JRDB")].set_index("rule")
    gates = {}
    for k in ("conservative", "expanded"):
        a = late.loc[k]
        checks = dict(
            roi=a.roi_lo > 100,
            roi_delta=a.delta_lo > 0,
            net_delta=a.profit_delta_lo > 0,
            top1=a.zero_top1 > 100,
        )
        if k == "expanded":
            checks.update(
                volume=a.tickets > late.loc["current", "tickets"],
                extra=late.loc["added", "roi_lo"] > 100,
                extra_top1=late.loc["added", "zero_top1"] > 100,
            )
        gates[k] = {n: bool(u) for n, u in checks.items()}
    report = dict(
        gates=gates,
        passed=[k for k, c in gates.items() if all(c.values())],
        production_changed=False,
        files=FILES,
    )
    (HERE / "checks.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(gates)


if __name__ == "__main__":
    main()
