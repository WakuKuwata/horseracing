"""Ticket movement, paired date uncertainty, effect of controlling purchase counts."""

from pathlib import Path

import evaluate as ev
import numpy as np
import pandas as pd
from fit_grid import GRID, OUT, abc, read, write
from replay_grid import ARMS


def volume(early, later):
    matched = {}
    for pol, threshold in [("current", 1.2), ("high", 2.0), ("extreme", 2.0)]:
        count = int(early["A_" + pol].sum())
        panel = {}
        for a in GRID:

            def elig(t):
                return t[a + "_rank"].le(3) & t[a + "_gap"].ge(
                    5 if pol == "extreme" else 3
                )

            v = early.loc[elig(early), a + "_ev"].nlargest(count + 1).to_numpy()
            cutoff = threshold if a == "A" else (v[count - 1] + v[count]) / 2
            assert (elig(early) & early[a + "_ev"].gt(cutoff)).sum() == count
            mask = elig(later) & later[a + "_ev"].gt(cutoff)
            panel[a] = dict(
                cutoff=cutoff, early_n=count, late=ev.tickets(later[mask], ARMS)
            )
        matched[pol] = panel
    return matched


def movement(t):
    def tickets(mask):
        return ev.tickets(t[mask], ARMS)

    days = sorted(t.race_date.unique())
    w = ev.weights(len(days))

    def summarize(mask):
        daily = (
            t[mask]
            .groupby("race_date")
            .paid.agg(["sum", "size"])
            .reindex(days, fill_value=0)
        )
        return dict(
            **tickets(mask),
            roi_ci=ev.ci(ev.ratios(*(w @ daily.to_numpy(dtype=float)).T)),
        )

    stats = {}
    for pol in ev.policies:
        masks = t[[a + "_" + pol for a in GRID]]
        votes = masks.sum(axis=1)
        stats[pol] = {
            "agreement": {str(i): tickets(votes == i) for i in range(1, len(GRID) + 1)},
            "any": summarize(votes > 0),
            "any_outside_A_current": summarize((votes > 0) & ~t.A_current),
            "any_plus_A_current": summarize((votes > 0) | t.A_current),
            "any_outside_D_same_condition": summarize((votes > 0) & ~t["D_" + pol]),
        }
        for a in GRID:
            flag = t[a + "_" + pol]
            panel = dict(
                mean_display=t.loc[flag, a + "_ev"].mean() * 100,
                outside_current=tickets(flag & ~t.A_current),
                plus_current=tickets(flag | t.A_current),
                unique=tickets(flag & (votes == 1)),
                gap5_no_ev=tickets((t[a + "_rank"] <= 3) & (t[a + "_gap"] >= 5)),
                gap3_or_4=tickets(flag & (t[a + "_gap"] < 5)),
            )
            for b in ("A", "D"):
                ref = t[b + "_" + pol]
                panel["vs_" + b] = dict(
                    kept=tickets(flag & ref),
                    added=tickets(flag & ~ref),
                    removed=tickets(ref & ~flag),
                )
            stats[pol][a] = panel
    return stats


def simultaneous(t, results):
    # Shared date draws, standardized max absolute deviation over all 7x4 comparisons vs A.
    dates = sorted(t.race_date.unique())
    w = ev.weights(len(dates))
    deltas = {}
    for pol in ev.policies:
        draws = {}
        means = {}
        for a in ARMS:
            u = t[t[a + "_" + pol]]
            daily = (
                u.groupby("race_date")
                .paid.agg(["sum", "size"])
                .reindex(dates, fill_value=0)
            )
            paid, n = (w @ daily.to_numpy(dtype=float)).T
            assert n.min() > 0
            draws[a] = paid / n
            means[a] = u.paid.mean()
            if a != "A":
                diff = draws[a] - draws["A"]
                assert ev.clean(ev.ci(diff)) == results[pol][a + "-A"]["roi_delta_ci"]
                deltas[pol + "_" + a] = (means[a] - means["A"], diff)
    center = np.array([c for c, _ in deltas.values()])
    draws = np.column_stack([d for _, d in deltas.values()])
    se = draws.std(axis=0, ddof=1)
    critical = np.quantile(np.max(np.abs((draws - center) / se), axis=1), 0.95)
    return {
        name: [c - critical * e, c + critical * e]
        for name, c, e in zip(deltas, center, se, strict=True)
    }


def save_csv(results):
    rows = []
    for src in ["JRDB", "JRA"]:
        for period, data in results[src].items():
            for pol, summary in data["bets"].items():
                for arm, c in GRID.items():
                    v = summary[arm]
                    rows.append(
                        dict(
                            source=src,
                            period=period,
                            policy=pol,
                            arm=arm,
                            coefficient=c,
                            eligible_races=data["races"],
                            nll=data["metrics"][arm]["nll"],
                            **{
                                k: v.get(k)
                                for k in (
                                    "races",
                                    "n",
                                    "hits",
                                    "refunds",
                                    "hit_pct",
                                    "roi",
                                    "net",
                                    "stake",
                                    "paid",
                                    "bet_days",
                                    "loss_days",
                                    "daily_net_sd_all_days",
                                    "stress_without_best_payout",
                                )
                            },
                            forecast_wins=v.get("forecast_wins", {}).get(arm),
                            roi_lower=v.get("roi_ci", [None, None])[0]
                            if v.get("roi_ci")
                            else None,
                            roi_upper=v.get("roi_ci", [None, None])[1]
                            if v.get("roi_ci")
                            else None,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    results = read(OUT / "results.json")
    for f, h in results["hashes"].items():
        assert abc.sha(OUT / f) == h, f
    x = pd.read_parquet(OUT / "scored.parquet").query("source=='JRDB'")
    early, later = x[x.race_date < "2024"], x[x.race_date >= "2024"]
    checks = {
        k: movement(t) for k, t in [("all", x), ("early", early), ("later", later)]
    }
    checks["matched"] = volume(early, later)
    checks["family_ci"] = simultaneous(x, results["JRDB"]["all"]["bets"])
    save_csv(results)
    checks["sha"] = abc.sha(Path(__file__))
    checks["results_sha"] = abc.sha(OUT / "results.json")
    checks["csv_sha"] = abc.sha(OUT / "comparison.csv")
    write(OUT / "sensitivity.json", ev.clean(checks))
