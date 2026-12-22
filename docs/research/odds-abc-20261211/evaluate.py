"""Same-field evaluation. Amounts are JPY, ROI is percent, differences are percentage points."""

import hashlib
import json
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("artifacts/jrdb-morning-dataset/odds-abc-20261211-v1")
K = ["race_date", "race_id"]
arms = "ABC"
policies = ["current", "mid", "high", "extreme"]


def ratios(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def ci(values):
    return (
        np.nanquantile(values, [0.025, 0.975]).tolist()
        if np.isfinite(values).mean() > 0.98
        else None
    )


def weights(n):
    return (
        np.random.default_rng(1211)
        .multinomial(n, np.full(n, 1 / n), 10000)
        .astype(float)
        if n >= 20
        else None
    )


def metrics(t, arms=arms):
    dates = t.race_date
    days = np.sort(dates.unique())
    w = weights(len(days))
    summary = {}
    draws = {}
    for a in arms:
        p = t[a + "_win"].to_numpy()
        y = t.win.to_numpy(dtype=bool)
        rank = t.groupby(K)[a + "_win"].rank(method="first", ascending=False)
        data = pd.DataFrame(
            dict(
                race_date=dates,
                nll=-np.log(p) * y,
                win_brier=(p - y) ** 2,
                top2_brier=(t[a + "_top2"] - t.top2.astype(float)) ** 2,
                top3_brier=(t[a + "_top3"] - t.top3.astype(float)) ** 2,
                first=(rank.eq(1) & y).astype(float),
                count=1,
                races=y.astype(float),
            )
        )
        daily = data.groupby("race_date").sum()
        assert daily.races.sum() == t.race_id.nunique()

        def calc(z):
            nll, b1, b2, b3, first, n, r = z.T
            return np.column_stack([nll / r, b1 / n, b2 / n, b3 / n, 100 * first / r])

        keys = ["nll", "win_brier", "top2_brier", "top3_brier", "top1_accuracy_pct"]
        summary[a] = dict(zip(keys, calc(daily.sum().to_numpy()[None, :])[0]))
        if w is not None:
            draws[a] = calc(w @ daily.to_numpy(dtype=float))
    if draws:
        for b, a in combinations(arms, 2):
            summary[a + "-" + b] = {
                key: ci(v) for key, v in zip(keys, (draws[a] - draws[b]).T)
            }
    return dict(
        races=t.race_id.nunique(),
        rows=len(t),
        days=len(days),
        void=int(t.void.sum()),
        metrics=summary,
    )


def flags(x, arms=arms):
    g = x.groupby(K)
    x["market_rank"] = g.low.rank(method="min")
    x["market"] = (1 / x.low) / (1 / x.low).groupby([x.race_date, x.race_id]).transform(
        "sum"
    )
    for a in [*arms, "original"]:
        col = a + "_win" if a != "original" else "p_win"
        r = x.groupby(K)[col].rank(method="min", ascending=False)
        gap = x.market_rank - r
        ev = np.array(
            [
                float(Decimal(str(v)) * Decimal(str(o)))
                for v, o in zip(x[col], x.low, strict=True)
            ]
        )
        selected = (ev > 1.2) & (r <= 3) & (gap >= 3)
        x[a + "_rank"] = r
        x[a + "_gap"] = gap
        x[a + "_ev"] = ev
        x[a + "_current"] = selected
        x[a + "_mid"] = selected & (ev > 1.5) & (ev <= 2)
        x[a + "_high"] = selected & (ev > 2)
        x[a + "_extreme"] = selected & (ev > 2) & (gap >= 5)
    for pol in policies:
        assert np.array_equal(x["original_" + pol], x["A_" + pol])


def tickets(t, arms=arms):
    if not len(t):
        return dict(n=0, races=0, hits=0, roi=None, net=0, refunds=0)
    daily = (t.paid - 100).groupby(t.race_date).sum()
    return dict(
        n=len(t),
        races=t.race_id.nunique(),
        hits=int(t.win.sum()),
        refunds=int(t.refund.sum()),
        hit_pct=100 * t.win.mean(),
        roi=t.paid.mean(),
        stake=100 * len(t),
        paid=t.paid.sum(),
        net=t.paid.sum() - 100 * len(t),
        bet_days=len(daily),
        loss_days=(daily < 0).sum(),
        day_sd=daily.std(),
        max_payout=t.paid.max(),
        stress_without_best_payout=(t.paid.sum() - t.paid.max()) / len(t),
        mean_odds=t.low.mean(),
        market_expected_wins=t.market.sum(),
        quote_roi=100 * (t.low * t.win.astype(float) + t.refund.astype(float)).mean(),
        forecast_wins={a: t[a + "_win"].sum() for a in arms},
        fixed_brier={
            a: ((t[a + "_win"] - t.win.astype(float)) ** 2).mean() for a in arms
        },
    )


def bets(x, intervals, arms=arms):
    results = {}
    day_index = np.sort(x.race_date.unique())
    w = weights(len(day_index)) if intervals else None
    for pol in policies:
        panel = {}
        draws = {}
        for a in arms:
            mask = x[a + "_" + pol]
            t = x[mask]
            stats = tickets(t, arms)
            daily = (
                t.groupby("race_date")
                .paid.agg(["sum", "size"])
                .reindex(day_index, fill_value=0)
            )
            stats["daily_net_sd_all_days"] = (daily["sum"] - 100 * daily["size"]).std()
            if w is not None:
                paid, n = (w @ daily.to_numpy(dtype=float)).T
                draws[a] = np.column_stack([ratios(paid, n), paid - 100 * n])
                stats["roi_ci"] = ci(draws[a][:, 0])
            panel[a] = stats
        if draws:
            for b, a in combinations(arms, 2):
                delta = draws[a] - draws[b]
                panel[a + "-" + b] = dict(
                    roi_delta_ci=ci(delta[:, 0]), net_delta_ci=ci(delta[:, 1])
                )
        if intervals:
            for a in arms[1:]:
                base = x["A_" + pol]
                new = x[a + "_" + pol]
                panel[a + "_vs_A"] = {
                    name: tickets(x[m], arms)
                    for name, m in [
                        ("added", new & ~base),
                        ("kept", new & base),
                        ("removed", base & ~new),
                    ]
                }
            cross = x[[a + "_" + pol for a in arms]].to_numpy()
            num = cross @ (1 << np.arange(len(arms) - 1, -1, -1))
            panel["patterns"] = {
                format(i, f"0{len(arms)}b"): tickets(x[num == i], arms)
                for i in range(1, 1 << len(arms))
            }
        results[pol] = panel
    return results


def subsets(x):
    yield "all", x
    yield "early", x[x.race_date < "2024"]
    yield "later", x[x.race_date >= "2024"]
    yield from x.groupby(x.race_date.str[:4])


def clean(v):
    if isinstance(v, dict):
        return {k: clean(m) for k, m in v.items()}
    if isinstance(v, (tuple, list)):
        return [clean(m) for m in v]
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float):
        return round(v, 9) if np.isfinite(v) else None
    return v


def main():
    x = pd.read_parquet(D / "common.parquet")
    full = pd.read_parquet(D / "all.parquet")
    flags(x)
    x.to_parquet(D / "scored.parquet", index=False)
    r = {}
    for key, panel in [("broad", full), *x.groupby("source")]:
        r[key] = {}
        for label, block in subsets(panel):
            if not len(block):
                continue
            data = metrics(block)
            if key != "broad":
                data["bets"] = bets(block, label in ("all", "early", "later"))
            r[key][label] = data
    assert r["JRDB"]["all"]["bets"]["current"]["A"]["n"] == 663
    assert r["JRDB"]["all"]["bets"]["high"]["A"]["paid"] == 27410
    assert r["JRA"]["all"]["bets"]["current"]["A"]["n"] == 18
    r["hashes"] = {
        str(p.relative_to(D)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(D.rglob("*"))
        if p.is_file()
        and p.name not in {"results.json", "sensitivity.json"}
        and not p.name.endswith(".md")
    }
    (D / "results.json").write_text(
        json.dumps(clean(r), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
