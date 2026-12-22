"""Settlement and matched reference strategies after fixing the selection."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import KEY, OLD, OUT, check, s, save
from adapt_select import hypotheses
from crowd_results import periods
from rider_score import summary


def load():
    check(OUT / "selection.json")
    check(OLD / "settlement.json")
    z = pd.read_parquet(OUT / "decision.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert flags.equals(pd.DataFrame(dict(hypotheses(z))))
    y = pd.read_parquet(
        OLD / "settled.parquet",
        columns=KEY
        + [
            "source",
            "low",
            "decision",
            "d_rank",
            "d_p",
            "dtop",
            "fav",
            "win",
            "paid",
            "refund",
            "placed",
            "final",
            "qfinal",
            "quote",
            "early",
            "final_corner",
        ],
    )
    h = pd.read_parquet(
        OUT / "panel.parquet",
        columns=KEY
        + "tempo clock_delta pct setback duelled duel_keep duel_win late_start back_top back_win won retained slow".split(),
        filters=[("evaluate", "=", True)],
    )
    x = z.merge(
        y, on=KEY + ["source", "low", "decision", "d_rank", "d_p"], validate="1:1"
    ).merge(h, on=KEY, validate="1:1")
    assert x[KEY].equals(z[KEY]) and x.groupby("race_id").win.sum().eq(1).all()
    for src, name, n, hits, pay in [
        ("JRDB", "785", 785, 216, 106440),
        ("JRA", "official", 23, 6, 2470),
    ]:
        u = x[x.original & x.source.eq(src)]
        a = pd.read_csv(
            OLD / (name + "-ja.csv"), dtype={"レースID": str, "馬ID": str}
        ).set_index("レースID")
        if src == "JRA":
            assert a.index.is_unique
        assert (
            len(a) == n
            and u.race_id.is_unique
            and (len(u), u.win.sum(), u.paid.sum()) == (n, hits, pay)
        )
        b = a.loc[u.race_id]
        assert (
            np.array_equal(b.馬ID, u.horse_id)
            and np.array_equal(b.払戻円, u.paid)
            and np.allclose(b.単勝, u.low)
        )

        # Mixed 6/9 digit fractions are parsed in different units by pandas' array parser.
        def seconds(clock):
            h, m, second = clock.split(":")
            return 3600 * int(h) + 60 * int(m) + float(second)

        assert np.array_equal(b.日付, u.race_date)
        assert np.allclose(
            b.判断時刻JST.map(seconds),
            u.decision * 60,
            rtol=0,
            atol=0.00001,
        )
    return x, flags, s.eh.read(OUT / "selection.json")


def stats(g, interval=False):
    if not len(g):
        return dict(n=0, hits=0, net=0)
    assert g.race_id.is_unique
    a = summary(g, interval)
    a.update(
        top3=g.placed.sum(),
        rank=g.d_rank.mean(),
        quote=g.quote.mean(),
        odds=g.low.mean(),
        final=g.final.mean(),
        down=g.final.lt(g.low).sum(),
        market=g.market.mean(),
        estimate=g.adaptive.mean(),
        d=g.d_p.mean(),
        price=g.consensus_ev.mean(),
        worst=(g.paid - 100).groupby(g.race_date).sum().min(),
        reserve=g.new_duel_keep.mean(),
        duel=g.new_duel_win.mean(),
        back=g.new_back_win.mean(),
        floor=g.adj_floor.mean(),
        ratio=g.floor_ratio.mean(),
    )
    return a


def main():
    x, r, t = load()
    sel = [v[0] for v in t["choices"].values() if v]
    print("preselected", sel)
    jr = x.source.eq("JRDB")
    scores = []
    for name, m in r.items():
        u = x[m & jr]
        for period, b in periods(u):
            scores.append(
                dict(
                    rule=name,
                    period=period,
                    source="JRDB",
                    **stats(b, name in sel and len(b) > 0),
                )
            )
        scores.append(dict(rule=name, period="all", source="JRA", **stats(x[m & ~jr])))
    g = pd.DataFrame(scores)
    dev = pd.read_csv(OUT / "development.csv").set_index("rule")
    for col in ["n", "hits", "net"]:
        assert g.query("period=='early'").set_index("rule")[col].eq(dev[col]).all()
    g.to_csv(OUT / "grid.csv", index=False)
    print(
        g[g.rule.isin(sel + [t["primary"]])][
            ["rule", "source", "period", "n", "hits", "roi", "net", "zero", "lo", "hi"]
        ]
        .round(2)
        .to_string(index=False)
    )
    x.to_parquet(OUT / "settled.parquet", index=False)
    save(
        "result",
        [
            Path(__file__),
            OUT / "selection.json",
            OLD / "settlement.json",
            OLD / "785-ja.csv",
            OLD / "official-ja.csv",
            OUT / "grid.csv",
            OUT / "settled.parquet",
        ],
    )


if __name__ == "__main__":
    main()
