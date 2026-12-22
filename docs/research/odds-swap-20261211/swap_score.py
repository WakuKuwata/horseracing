"""Settlement, source-separated replay, and matched horse comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from home_raw import KEY, check
from rider_score import ci, summary
from swap_select import OUT, PREV, grid, save, signals


def load():
    check(OUT / "selection.json")
    x = pd.read_parquet(OUT / "decision.parquet")
    flags = pd.read_parquet(OUT / "flags.parquet")
    assert flags.equals(pd.DataFrame(dict(grid(x))))
    z = pd.read_parquet(PREV / "settled.parquet")
    cols = KEY + ["source", "decision", "low", "d_rank", "d_p"]
    assert x[cols].equals(z[cols])
    x = x.join(z[[k for k in z if k not in x]])
    orig = pd.concat(
        [pd.read_parquet(PREV / "old.parquet"), x[x.old100]],
        ignore_index=True,
    )
    assert orig.race_id.is_unique and x.excluded.equals(x.race_id.isin(orig.race_id))
    for src, n, h, p in [("JRDB", 2630, 407, 348760), ("JRA", 91, 11, 9670)]:
        t = orig[orig.source.eq(src)]
        assert (len(t), t.win.sum(), t.paid.sum()) == (n, h, p)

        def secs(v):
            a, b, c = v.split(":")
            return int(a) * 3600 + int(b) * 60 + float(c)

        ledger = pd.read_csv(
            PREV
            / ("maiden-reference-ja.csv" if src == "JRDB" else "maiden-JRA-ja.csv"),
            dtype={"馬ID": str, "レースID": str},
        )
        u = t.set_index("race_id").loc[ledger.レースID]
        for k, c in [
            ("horse_id", "馬ID"),
            ("paid", "払戻円"),
            ("low", "時点単勝"),
            ("race_date", "日付"),
        ]:
            assert np.array_equal(u[k], ledger[c])
        assert np.allclose(
            u.decision * 60, ledger.判断時刻JST.map(secs), rtol=0, atol=1e-5
        )
    assert x.groupby("race_id").win.sum().eq(1).all()
    assert np.allclose(x.quote, np.where(x.refund, 100, x.win * x.low * 100))
    assert not flags.loc[x.excluded].any().any()
    return x, flags, orig


def metrics(v, interval=True):
    assert v.race_id.is_unique
    if not len(v):
        return dict(n=0, hits=0, net=0)
    w = v[v.win]
    p = v["mean"]
    avg_o = v.consensus_ev.sum() / p.sum()
    return dict(
        **summary(v, interval),
        rank=v.d_rank.mean(),
        pred=p.mean(),
        model_wins=p.sum(),
        D_wins=v.d_p.sum(),
        market_wins=v.market.sum(),
        market_rank=v.market_rank.mean(),
        ev=v.consensus_ev.mean() * 100,
        price=v.low.mean(),
        expected_hit_odds=avg_o,
        hit_odds=w.low.mean(),
        payout=w.paid.mean(),
        at_quote=v.quote.mean(),
        by_rate=100 * (v.win.mean() - p.mean()) * avg_o,
        by_winners=v.quote.mean() - 100 * v.win.mean() * avg_o,
        by_price=v.paid.mean() - v.quote.mean(),
        zero3=(v.paid.sum() - v.paid.nlargest(3).sum()) / len(v),
        front=v.joint.sum(),
        rear=v.behind_win.sum(),
        specific=v.specific.sum(),
        top3=v.placed.sum(),
        top2end=v.rank_end.le(2).sum(),
        end1=v.fastest.sum(),
    )


def compare(v, b):
    if not len(v):
        return {}
    y = b.set_index("race_id").loc[v.race_id]
    assert y.index.is_unique and np.array_equal(v.decision, y.decision)
    same = v.horse_id.to_numpy() == y.horse_id.to_numpy()
    diff = v.paid - y.paid.to_numpy()
    low, high = ci(v, diff)
    return dict(
        ref_hits=y.win.sum(),
        ref_roi=y.paid.mean(),
        ref_net=(y.paid - 100).sum(),
        same=same.sum(),
        delta=diff.mean(),
        lower=low,
        upper=high,
    )


def main():
    x, r, orig = load()
    x.to_parquet(OUT / "settled.parquet", index=False)
    orig.to_parquet(OUT / "old.parquet", index=False)
    sig = signals(x)
    assert sig["exact"].equals(x.signal & x.upper)
    rows = []
    for rule, flag in r.items():
        ref = x[sig[rule.split(".")[0]]]
        for src in ["JRDB", "JRA"]:
            g = x[flag & x.source.eq(src)]
            for per, v in periods(g):
                if src == "JRA" and per != "all":
                    continue
                rows.append(
                    dict(
                        rule=rule,
                        source=src,
                        period=per,
                        **metrics(v),
                        **compare(v, ref),
                    )
                )
    q = pd.DataFrame(rows)
    q.to_csv(OUT / "grid.csv", index=False)
    print(
        q.query("source=='JRDB' & period=='all' & roi>100")
        .sort_values("net", ascending=False)[
            ["rule", "n", "hits", "roi", "net", "zero", "ref_roi"]
        ]
        .round(2)
        .to_string(index=False)
    )
    save(
        "result",
        [
            Path(__file__),
            OUT / "selection.json",
            OUT / "grid.csv",
            OUT / "settled.parquet",
            OUT / "old.parquet",
        ],
    )


if __name__ == "__main__":
    main()
