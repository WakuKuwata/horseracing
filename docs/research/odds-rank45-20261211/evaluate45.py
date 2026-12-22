"""Score incremental tickets only. Aggregate D unions separately."""

from pathlib import Path

import evaluate as ev
import pandas as pd
import select45 as s


def extra(z, m, chosen):
    a = m[chosen["D120"]]
    b = m["D120.topcv35"]
    gate = m["D120.all"]
    # Post-hoc checks are not included in the selection library.
    extra = {
        "no_proximity": gate & (z.avg_width <= 0.15) & (z.cv <= 0.1),
        "no_balance": gate & z.avg_distance.between(0, 0.02) & (z.cv <= 0.1),
        "no_stability": gate & z.avg_distance.between(0, 0.02) & (z.avg_width <= 0.15),
        "previous_D_rank45": z.old173 & z.d_rank.isin([4, 5]),
        "previous": z.old173,
        "previous_D45": z.old173 & z.base45,
        "previous_not_D45": z.old173 & ~z.base45,
        "D200_common": m["D200.all"] & z.old173,
        "D200_added": m["D200.all"] & ~z.old173,
        "D200_removed": ~m["D200.all"] & z.old173,
        "union": a | b,
        "b_only": b & ~a,
        "a_only": a & ~b,
        "a_under200": a & (z.d_ev <= 2),
        "a_over200": a & (z.d_ev > 2),
        "b_under200": b & (z.d_ev <= 2),
        "b_over200": b & (z.d_ev > 2),
    }
    for k, v in [("a", a), ("b", b), ("D200", m["D200.all"]), ("D120", gate)]:
        for rank in [4, 5]:
            extra[k + "_rank" + str(rank)] = v & (z.d_rank == rank)
        extra[k + "_new"] = v & ~z.D_race
    for dist in [1, 1.5, 2, 2.5, 3]:
        extra["near" + str(dist)] = (
            gate
            & z.avg_distance.between(0, dist / 100)
            & (z.avg_width <= 0.15)
            & (z.cv <= 0.1)
        )
    for spread in [10, 12.5, 15, 17.5, 20]:
        extra["compact" + str(spread)] = (
            gate
            & z.avg_distance.between(0, 0.02)
            & (z.avg_width <= spread / 100)
            & (z.cv <= 0.1)
        )
    for cv in [6, 8, 10, 12, 15]:
        extra["cv" + str(cv)] = (
            gate
            & z.avg_distance.between(0, 0.02)
            & (z.avg_width <= 0.15)
            & (z.cv <= cv / 100)
        )
    for cv in [25, 30, 35, 40, 45]:
        extra["race_cv" + str(cv)] = gate & (z.d_top_cv <= cv / 100)
    for floor in [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2]:
        extra["floor" + str(floor)] = (
            z.base45
            & (z.d_ev > floor)
            & z.avg_distance.between(0, 0.02)
            & (z.avg_width <= 0.15)
            & (z.cv <= 0.1)
        )
    return {"post." + k: v for k, v in extra.items()}


def calc(u, days=None, w=None):
    n = len(u)
    if not n:
        return dict(
            n=0, races=0, new_races=0, hits=0, net=0, roi=None, paid=0, refunds=0
        )
    paid = int(u.paid.sum())
    daily = u.groupby("race_date").paid.agg(["sum", "size"])
    net = daily["sum"] - 100 * daily["size"]
    result = dict(
        n=n,
        races=u.race_id.nunique(),
        new_races=u.loc[~u.D_race, "race_id"].nunique(),
        hits=int(u.win.sum()),
        refunds=int(u.refund.sum()),
        hit_pct=100 * u.win.mean(),
        net=paid - 100 * n,
        roi=paid / n,
        paid=paid,
        bet_days=len(net),
        loss_days=(net < 0).sum(),
        max_paid=u.paid.max(),
        roi_zero_best=(paid - u.paid.max()) / n,
        net_no_best_day=net.sum() - net.max(),
        mean_wins=u["mean"].sum(),
        D_wins=u.d_p.sum(),
        quote_roi=100 * (u.low * u.win + u.refund).mean(),
        mean_odds=u.low.mean(),
        mean_cv=u.cv.mean(),
    )
    if days is not None:
        result["sd_daily_net"] = net.reindex(days, fill_value=0).std()
    if w is not None:
        pay, size = (w @ daily.reindex(days, fill_value=0).to_numpy(dtype=float)).T
        result["roi_ci"] = ev.ci(ev.ratios(pay, size))
        result["net_ci"] = ev.ci(pay - 100 * size)
    return result


def main():
    design = s.read(s.OUT / "selection.json")
    assert design["script"] == s.sha(Path(s.__file__)) and design["source"] == s.sha(
        s.SRC
    )
    z, y = s.features()
    early, chosen = s.select(z, y)
    assert early == design["early"] and chosen == design["selected"]
    m = dict(s.masks(z))
    focus = set(chosen.values()) | {
        "D200.all",
        "M200.all",
        "D120.all",
        "D120.balance40",
        "D120.topcv35",
        "M200.width20",
        "D200.width20",
        "post.union",
        "post.a_new",
        "post.b_new",
        "post.previous",
    }
    m.update(extra(z, m, chosen))
    assert all(not (z.D & mask).any() for mask in m.values())
    frame = pd.concat([z, y], axis=1)
    results = {}
    rows = []
    for source, t in frame.groupby("source"):
        results[source] = {}
        for label, panel in ev.subsets(t):
            if not len(panel):
                continue
            days = sorted(panel.race_date.unique())
            w = ev.weights(len(days)) if label in ("all", "early", "later") else None
            base = panel[panel.D]
            summary = {"D": calc(base, days, w)}
            for name, flag in m.items():
                u = panel[flag.loc[panel.index]]
                v = calc(u, days, w if name in focus else None)
                if name in focus:
                    total = calc(pd.concat([base, u]), days, w)
                    assert total["net"] == v["net"] + summary["D"]["net"]
                    assert total["races"] == v["new_races"] + summary["D"]["races"]
                    v["with_D"] = total
                    v["only_new"] = calc(u[~u.D_race], days)
                summary[name] = v
            results[source][label] = summary
            for name, d in summary.items():
                rows.append(
                    dict(
                        source=source,
                        period=label,
                        rule=name,
                        selected=name in chosen.values(),
                        **{
                            k: v
                            for k, v in d.items()
                            if k not in ("with_D", "only_new", "roi_ci", "net_ci")
                        },
                    )
                )
    jr = results["JRDB"]["all"]
    assert (jr["D"]["n"], jr["D"]["net"]) == (151, 18460)
    assert (jr["post.previous"]["n"], jr["post.previous"]["net"]) == (173, 3260)
    assert (jr["D200.all"]["n"], jr["D200.all"]["net"]) == (152, -2670)
    pd.DataFrame(rows).to_csv(
        s.OUT / "comparison.csv", index=False, float_format="%.8f"
    )
    for name in sorted(focus):
        frame[name] = m[name]
    tickets = frame[frame.D | m["D120.all"] | m["M200.all"] | z.old173]
    tickets.sort_values(["source", "race_date", "race_id", "horse_number"]).to_csv(
        s.OUT / "candidates.csv", index=False, float_format="%.10f"
    )
    results["evidence"] = {
        f.name: s.sha(f)
        for f in [
            Path(__file__),
            Path(ev.__file__),
            s.OUT / "selection.json",
            s.OUT / "comparison.csv",
            s.OUT / "candidates.csv",
        ]
    }
    s.write(s.OUT / "results.json", ev.clean(results))
    print(len(rows), len(tickets))


if __name__ == "__main__":
    main()
