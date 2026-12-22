"""Score frozen top-three extensions separately and in union with D."""

from pathlib import Path

import evaluate as ev
import evaluate45 as prior
import pandas as pd
import select_top3 as s

TARGET = "mid.combo.next2_top3close_rank1"
CHECK = "near_market.fixed.all_mid"


def diagnostics(z, m, choices):
    mid = m["mid.fixed.all"]
    low = m["low.fixed.all"]
    near = m["near_market.fixed.all"]
    wide = mid | near
    m.update(
        {
            "post.all_mid": wide,
            "post.all_mid_agree": wide & z.mid_count.eq(8),
            "post.all_mid_next2": wide
            & z.d_next.ge(0.02)
            & z.avg_three_width.le(0.08)
            & z.rank_span.le(1),
            "post.no_next": mid & z.avg_three_width.le(0.08) & z.rank_span.le(1),
            "post.no_compact": mid & z.d_next.ge(0.02) & z.rank_span.le(1),
            "post.no_stable": mid & z.d_next.ge(0.02) & z.avg_three_width.le(0.08),
            "post.low_no_margin": low & z.d_top_cv.gt(0.35) & z.cv.le(0.1),
            "post.low_no_spread": low & z.avg_fourth.ge(0.02) & z.cv.le(0.1),
            "post.low_no_stable": low & z.avg_fourth.ge(0.02) & z.d_top_cv.gt(0.35),
            "post.low_rule_on_mid": mid
            & z.avg_fourth.ge(0.02)
            & z.d_top_cv.gt(0.35)
            & z.cv.le(0.1),
            "post.chosen_nonoverlap": m[choices["mid"]] | m[choices["low"]],
            "post.transfer45_A": z.base45
            & z.d_ev.gt(1.5)
            & z.d_ev.le(2)
            & z.avg_distance.between(0, 0.02)
            & z.avg_width.le(0.15)
            & z.cv.le(0.10),
            "post.transfer45_B": z.base45
            & z.d_ev.gt(1.5)
            & z.d_ev.le(2)
            & z.d_top_cv.le(0.35),
        }
    )
    for v in [1, 1.5, 2, 2.5, 3]:
        m[f"post.next{v}"] = (
            mid
            & (z.d_next >= v / 100)
            & (z.avg_three_width <= 0.08)
            & (z.rank_span <= 1)
        )
        m[f"post.low_clear{v}"] = (
            low & (z.avg_fourth >= v / 100) & (z.d_top_cv > 0.35) & (z.cv <= 0.10)
        )
    for v in [5, 6, 7, 8, 9, 10, 12]:
        m[f"post.width{v}"] = (
            mid
            & (z.d_next >= 0.02)
            & (z.avg_three_width <= v / 100)
            & (z.rank_span <= 1)
        )
    for v in [0.25, 0.3, 0.35, 0.4, 0.45]:
        m[f"post.low_spread{v}"] = (
            low & (z.avg_fourth >= 0.02) & (z.d_top_cv > v) & (z.cv <= 0.10)
        )
    for v in [0, 1, 2, 3]:
        m[f"post.span{v}"] = (
            mid & (z.d_next >= 0.02) & (z.avg_three_width <= 0.08) & (z.rank_span <= v)
        )
    for key in [TARGET, CHECK, *choices.values()]:
        for rank in [1, 2, 3]:
            m[f"post.{key}.rank{rank}"] = m[key] & (z.d_rank == rank)


def main():
    z, y = s.features()
    design = s.prev.read(s.OUT / "selection.json")
    assert s.prev.sha(s.prev.SRC) == design["source_sha"]
    assert s.prev.sha(Path(s.prev.__file__)) == design["features_sha"]
    assert s.prev.sha(Path(s.__file__)) == design["code_sha"]
    early, choices = s.select(z, y)
    assert design["early"] == early and design["choices"] == choices
    m = dict(s.library(z))
    diagnostics(z, m, choices)
    assert not any((v & z.D).any() for v in m.values())
    focus = {
        TARGET,
        "post.next3",
        "post.span0",
        CHECK,
        *choices.values(),
        "post.all_mid",
        "post.chosen_nonoverlap",
        "post.all_mid_next2",
        "post.all_mid_agree",
        "near_market.combo.close_next_spread_cv10",
        "mid.fixed.transfer35",
        "mid.fixed.transfer108",
        "mid.fixed.transfer_union",
        "mid.fixed.all",
        "low.fixed.all",
        "near_market.fixed.all",
    }
    frame = pd.concat([z, y], axis=1)
    raw = pd.read_parquet(s.prev.SRC, columns=["market"])
    frame["market"] = raw.market
    result = {}
    rows = []

    def score(u, days, w=None):
        stats = prior.calc(u, days, w)
        stats["market_wins"] = u.market.sum()
        if len(u):
            stats["display"] = 100 * u.d_ev.mean()
            stats["net_without_2025"] = (
                u.loc[~u.race_date.str.startswith("2025"), "paid"] - 100
            ).sum()
        return stats

    for src, t in frame.groupby("source"):
        result[src] = {}
        for period, g in ev.subsets(t):
            if not len(g):
                continue
            days = sorted(g.race_date.unique())
            w = ev.weights(len(days)) if period in ("all", "early", "later") else None
            base = g[g.D]
            summary = {"D": score(base, days, w)}
            for name, mask in m.items():
                u = g[mask.loc[g.index]]
                d = score(u, days, w if name in focus else None)
                if name in focus:
                    total = score(pd.concat([base, u]), days, w)
                    assert total["net"] == summary["D"]["net"] + d["net"]
                    assert total["races"] == summary["D"]["races"] + d["new_races"]
                    d["with_D"] = total
                    d["only_new"] = score(u[~u.D_race], days)
                summary[name] = d
            result[src][period] = summary
            for key, d in summary.items():
                rows.append(
                    dict(
                        source=src,
                        period=period,
                        rule=key,
                        selected=key in choices.values(),
                        **{
                            k: v
                            for k, v in d.items()
                            if k not in ("with_D", "only_new", "roi_ci", "net_ci")
                        },
                        roi_lower=(d.get("roi_ci") or [None, None])[0],
                        roi_upper=(d.get("roi_ci") or [None, None])[1],
                    )
                )
    j = result["JRDB"]["all"]
    assert (j["D"]["n"], j["D"]["net"]) == (151, 18460)
    assert (j["mid.fixed.all"]["n"], j["mid.fixed.all"]["net"]) == (281, -9930)
    assert (j["post.transfer45_A"]["n"], j["post.transfer45_B"]["n"]) == (16, 45)
    for k in sorted(focus):
        frame[k] = m[k]
    frame[frame.D | m["post.all_mid"] | m["low.fixed.all"]].sort_values(
        ["source", "race_date", "race_id", "horse_number"]
    ).to_csv(s.OUT / "candidates.csv", index=False, float_format="%.10f")
    pd.DataFrame(rows).to_csv(
        s.OUT / "comparison.csv", index=False, float_format="%.9f"
    )
    result["hashes"] = {
        f.name: s.prev.sha(f)
        for f in [
            Path(__file__),
            Path(ev.__file__),
            Path(prior.__file__),
            s.OUT / "selection.json",
            s.OUT / "candidates.csv",
            s.OUT / "comparison.csv",
        ]
    }
    s.prev.write(s.OUT / "results.json", ev.clean(result))
    print(len(rows), len(m), choices)


if __name__ == "__main__":
    main()
