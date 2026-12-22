"""Evaluate frozen choices, stability diagnostics and labelled post hoc sensitivity."""

import json
from pathlib import Path

import evaluate as ev
import pandas as pd
import rules
from rules import ARMS, OUT, SPLIT, library, prepare, sha


def summary(t):
    n = len(t)
    if not n:
        return dict(n=0, hits=0, races=0, net=0, roi=None)
    paid = t.paid.sum()
    days = t.groupby("race_date").paid.agg(["size", "sum"])
    daily = days["sum"] - 100 * days["size"]
    d = dict(
        n=n,
        races=t.race_id.nunique(),
        new_races=t.loc[~t.D_race, "race_id"].nunique(),
        hits=int(t.win.sum()),
        refunds=int(t.refund.sum()),
        rate=100 * t.win.mean(),
        roi=paid / n,
        net=paid - 100 * n,
        paid=paid,
        bet_days=len(days),
        loss_days=(daily < 0).sum(),
        best=t.paid.max(),
        stress=(paid - t.paid.max()) / n,
        worst_day=daily.min(),
        without_best_day_net=daily.sum() - daily.max(),
        forecast=t["mean"].sum(),
        market_wins=t.market.sum(),
        quote_roi=100 * (t.low * t.win + t.refund).mean(),
        top2_pct=100 * t.top2.mean(),
        top3_pct=100 * t.top3.mean(),
    )
    for key in [
        "mean",
        "sd",
        "cv",
        "spread",
        "rank_span",
        "rank_sd",
        "rank_votes",
        "top_votes",
        "gap_mean",
        "ev_votes",
        "ev_mean",
        "low",
        "market_rank",
        "tilt",
        "d_ev",
    ]:
        d[key] = t[key].mean()
    return d


def evaluate_group(t, masks, focus):
    days = sorted(t.race_date.unique())
    w = ev.weights(len(days))

    def assess(u):
        data = summary(u)
        if len(u) and w is not None:
            daily = (
                u.groupby("race_date")
                .paid.agg(["sum", "size"])
                .reindex(days, fill_value=0)
            )
            paid, n = (w @ daily.to_numpy(dtype=float)).T
            data["roi_ci"] = ev.ci(ev.ratios(paid, n))
            data["net_ci"] = ev.ci(paid - 100 * n)
        return data

    records = {}
    for name, mask in masks.items():
        active = mask.loc[t.index]
        if name in focus:
            d = assess(t[active])
            if name in focus["adds"]:
                assert not (t.D & active).any()
                d["combined"] = assess(t[active | t.D])
                d["new_only"] = summary(t[active & ~t.D_race])
                assert d["combined"]["net"] == d["net"] + summary(t[t.D])["net"]
        else:
            d = summary(t[active])
        records[name] = d
    return records


def main():
    design = json.loads((OUT / "selection.json").read_text())
    assert sha(Path(rules.__file__)) == design["rules_sha"]
    z, y = prepare()
    masks = dict(library(z))
    primary = design["selected"]
    assert set(masks) == {d["name"] for d in design["early"]}
    for d in design["early"]:
        t = y[masks[d["name"]] & (z.source == "JRDB") & (z.race_date < SPLIT)]
        assert (len(t), t.win.sum(), t.paid.sum() - len(t) * 100) == (
            d["n"],
            d["hits"],
            d["net"],
        )
    strict = z.pool.eq("strict")
    high = z.high_votes > 0
    extras = {}
    for threshold in [10, 12.5, 14, 14.5, 15, 15.2, 15.5, 16, 17.5, 20]:
        extras[f"post.mean_ge_{threshold}"] = strict & (z["mean"] >= threshold / 100)
    for odds in [13, 14, 16, 17]:
        extras[f"post.odds_le_{odds}"] = strict & (z.low <= odds)
    for threshold in [180, 190, 195, 205, 210, 220]:
        extras[f"post.rank_ev_gt_{threshold}"] = z.pool.eq("rank") & (
            z.ev_mean > threshold / 100
        )
    masks.update(extras)
    masks.update(
        D=z.D,
        union=high,
        strict_5plus=strict & (z.high_votes >= 5),
        strict_large=strict & (z.low > 15),
        stable=z.high_votes.eq(8),
        single=z.high_votes.eq(1),
        selected_union=pd.concat([masks[k] for k in primary], axis=1).any(axis=1),
    )
    for a in ARMS:
        masks["only_" + a] = z.which.eq(a)
    for i in range(1, 9):
        for tag, flag in [("any", high), ("baseline", z.D), ("extra", strict)]:
            masks[f"{tag}_{i}"] = flag & (z.high_votes == i)
    for tag, flag in [("any", high), ("baseline", z.D), ("extra", strict)]:
        for name, gate in [
            ("cv_low", z.cv <= 0.08),
            ("cv_high", z.cv > 0.08),
            ("same_rank", z.rank_span == 0),
            ("rank_moved", z.rank_span > 0),
            ("weak_only", z.upper_votes == 0),
            ("strong_only", z.low_votes == 0),
            ("both_sides", (z.low_votes > 0) & (z.upper_votes > 0)),
        ]:
            masks[tag + "." + name] = flag & gate
    # Frontier and extra thresholds are exploratory, not used to change primary choices.
    adds = set(
        primary
        + ["strict.all", "rank.gap_mean_ge5", "gap.sd_le_1pp", "selected_union"]
        + list(extras)
    )
    focus = dict.fromkeys(adds | {"D", "union", "stable", "single"})
    focus["adds"] = adds
    data = pd.concat([z, y], axis=1)
    result = {}
    for source, t in data.groupby("source"):
        result[source] = {}
        for label, row in ev.subsets(t):
            if len(row):
                result[source][label] = evaluate_group(
                    row,
                    masks,
                    focus if label in ("all", "early", "later") else {"adds": set()},
                )
    table = result["JRDB"]["all"]
    for k, n, h, net in [
        ("D", 151, 20, 18460),
        ("strict.all", 169, 7, -10340),
        ("union", 320, 27, 8120),
    ]:
        assert (table[k]["n"], table[k]["hits"], table[k]["net"]) == (n, h, net)
    rows = []
    for source, periods in result.items():
        for label, groups in periods.items():
            for name, d in groups.items():
                rows.append(
                    dict(
                        source=source,
                        period=label,
                        rule=name,
                        primary=name in primary,
                        **{
                            k: v
                            for k, v in d.items()
                            if k not in ("combined", "new_only", "roi_ci", "net_ci")
                        },
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "comparisons.csv", index=False, float_format="%.9f")
    for name in primary + ["post.mean_ge_15", "rank.gap_mean_ge5", "gap.sd_le_1pp"]:
        data[name] = masks[name]
    # Include the underlying probabilities, ranks and flags for a horse-level audit.
    raw = pd.read_parquet(rules.SRC / "scored.parquet")
    keys = ["race_date", "race_id", "horse_id", "horse_number"]
    assert raw[keys].equals(data[keys])
    cols = [a + "_" + k for a in ARMS for k in ("win", "rank", "ev", "high")]
    data = pd.concat([data, raw[cols]], axis=1)
    data.to_parquet(OUT / "horses.parquet", index=False)
    data.loc[
        high | data[primary + ["rank.gap_mean_ge5", "gap.sd_le_1pp"]].any(axis=1)
    ].sort_values(["source", "race_date", "race_id", "horse_number"]).to_csv(
        OUT / "candidates.csv", index=False, float_format="%.9f"
    )
    result["evidence"] = {
        f.name: sha(f)
        for f in [
            Path(__file__),
            Path(ev.__file__),
            OUT / "selection.json",
            OUT / "candidates.csv",
            OUT / "horses.parquet",
            OUT / "comparisons.csv",
        ]
    }
    (OUT / "results.json").write_text(
        json.dumps(ev.clean(result), allow_nan=False, indent=2)
    )
    print("Primary rules", primary, "Rows", len(rows))


if __name__ == "__main__":
    main()
