"""Frozen model vs same-price runner comparisons. Only early results select rules."""

from pathlib import Path

import numpy as np
import pandas as pd
import select_cross as c

s = c.s
OUT = c.OUT.with_name("odds-horse-20261211-v2")
ORDER = ["same", "reverse", "only_first", "only_second", "neither", "tie"]
PLAN = [
    "Hold D, eight forecasts, price clock and prior233 fixed. Model pair uses mean forecasts.",
    "Exclude tied market leaders from order-only comparisons. Keep separate tie bucket.",
    "Fixed contrasts in 76: same vs reverse, intact vs changed, winner of model-market swaps, "
    "candidate gap, pair probability displacement and stability. Score prior59 and prior17 too.",
    "Choose one per family on early JRDB, min 15 tickets and 2 wins. Max net after zeroing largest payout, "
    "then net, n and definition order. Skip unless stressed net positive.",
    "Focus 76; new model-two and new rest exclude prior233 and D. For new tests allow D1-5, gap >=1, EV>1. "
    "Also preserve strict new-only arm for all shapes with gap>=3 and EV>1.2.",
    "2024+ temporal comparison, whole period and annual. Day bootstrap. Separate official.",
]


def load():
    z, y = c.load()
    raw = pd.read_parquet(s.prev.SRC)
    assert z.race_id.equals(raw.race_id) and z.horse_number.equals(raw.horse_number)
    assert z.market_rank.equals(z.groupby("race_id").low.rank(method="min"))
    ranks = raw[[k + "_rank" for k in s.ARMS]].to_numpy()
    z["pair_votes"] = (ranks <= 2).sum(axis=1)
    z["pmin"] = raw.pmin
    z["pmax"] = raw.pmax
    z["diff"] = z["mean"] - z.market
    z["avg_gap"] = z.market_rank - z.avg_rank
    z["two"] = z["shape"].eq(2)
    z["tie"] = z.q1.eq(z.q2) | z.q2.eq(z.q3)
    z["prior59"] = z.focus & z.ms.ne(2)
    z["prior217"] = z.prior166 | z.prior59
    z["prior17"] = z.prior59 & z.shape_votes.lt(6)
    m = z.avg_rank.le(2)
    q = z.market_rank.le(2)
    z["role"] = np.select(
        [m & q, m, q], ["both", "model_only", "market_only"], default="other"
    )
    z["pair_agree"] = (
        pd.DataFrame((ranks <= 2) & m.to_numpy()[:, None], index=z.index)
        .groupby(z.race_id)
        .transform("sum")
        .eq(2)
        .sum(axis=1)
    )
    for pos in (1, 2):
        u = z[z.avg_rank.eq(pos)].set_index("race_id")
        assert u.index.is_unique and len(u) == 4066
        z[f"pop{pos}"] = z.race_id.map(u.market_rank)
        z[f"market_on_{pos}"] = z.race_id.map(u.market)
    a, b = z.pop1, z.pop2
    z["order"] = np.select(
        [z.tie, (a == 1) & (b == 2), (a == 2) & (b == 1), a <= 2, b <= 2],
        ["tie", "same", "reverse", "only_first", "only_second"],
        default="neither",
    )
    assert z.order.eq("tie").equals(z.tie)
    assert z.order.isin(["same", "reverse"]).equals(~z.tie & z.overlap2.eq(2))
    assert z.order.eq("same").equals(~z.tie & a.eq(1) & b.eq(2))
    assert z.order.eq("reverse").equals(~z.tie & a.eq(2) & b.eq(1))
    assert z.order.eq("only_first").equals(~z.tie & a.le(2) & b.gt(2))
    assert z.order.eq("only_second").equals(~z.tie & b.le(2) & a.gt(2))
    assert z.order.eq("neither").equals(~z.tie & z.overlap2.eq(0))
    z["model_lead"] = z.avg1 - z.avg2
    z["market_lead"] = z.market_on_1 - z.market_on_2
    z["swing"] = z.model_lead - z.market_lead
    z["pair_diff"] = z.avg1 + z.avg2 - z.market_on_1 - z.market_on_2
    z["new_pool"] = z.d_rank.le(5) & z.d_gap.ge(1) & z.d_ev.gt(1) & ~z.D & ~z.prior233
    assert (z.fresh & ~z.new_pool).sum() == 0
    return z, y


def signals(z):
    return {
        "any": z.d_rank.gt(0),
        "intact": z.order.isin(["same", "reverse"]),
        "reversed": z.order.eq("reverse"),
        "changed": ~z.tie & z.overlap2.lt(2),
        "different_first": ~z.tie & z.pop1.ne(1),
        "same_first": ~z.tie & z.pop1.eq(1),
        "close": z.model_lead.le(0.04),
        "swing": z.swing.abs().ge(0.10),
        "pair_over": z.pair_diff.ge(0.05),
        "gap5": z["diff"].ge(0.05),
        "gap_small": z["diff"].lt(0.05),
        "all_above": z.pmin.gt(z.market),
        "rank_stable": z.rank_span.le(1),
        "cv_high": z.cv.gt(0.08),
        "cv_low": z.cv.le(0.08),
        "pair_split": z.pair_agree.lt(6),
        "pair_solid": z.pair_agree.ge(6),
        "shape_split": z.shape_votes.lt(6),
        "outside": z.avg_rank.gt(2),
        "model_only": z.role.eq("model_only") & ~z.tie,
    }


def grid(z):
    sig = signals(z)
    top = z.d_rank.le(3)
    positions = {"top": top, "third": z.d_rank.eq(3), "back": ~top}
    focus = {
        f"{p}.{k}": z.focus & b & f
        for p, b in {"top": top, "third": z.d_rank.eq(3)}.items()
        for k, f in sig.items()
    }
    result = {"focus": focus}
    for family, pool in {
        "new_two": z.new_pool & z.two,
        "new_other": z.new_pool & ~z.two,
        "strict": z.fresh,
    }.items():
        prices = {"base": z.d_ev.gt(1)}
        if family != "strict":
            prices["over120"] = z.d_ev.gt(1.2)
        result[family] = {
            f"{p}.{e}.{k}": pool & b & price & f
            for p, b in positions.items()
            for e, price in prices.items()
            for k, f in sig.items()
        }
    return result


def select(z, y):
    early = z.source.eq("JRDB") & z.race_date.lt(s.SPLIT)
    stats, choices = {}, {}
    for family, masks in grid(z).items():
        stats[family] = rows = {}
        for key, m in masks.items():
            t = y[m & early]
            net = int(t.paid.sum() - 100 * len(t))
            rows[key] = dict(
                n=len(t),
                hits=int(t.win.sum()),
                net=net,
                stress=net - (int(t.paid.max()) if len(t) else 0),
            )
        allowed = [k for k, d in rows.items() if d["n"] >= 15 and d["hits"] >= 2]
        best = max(
            allowed,
            key=lambda k: tuple(rows[k][x] for x in ("stress", "net", "n")),
            default=None,
        )
        choices[family] = dict(
            best=best, pick=best if best and rows[best]["stress"] > 0 else None
        )
    return dict(
        plan=PLAN,
        split=s.SPLIT,
        choices=choices,
        early=stats,
        hashes={
            str(p): c.a.sha(p)
            for p in [
                s.prev.SRC,
                Path(__file__),
                *[
                    Path(m.__file__)
                    for m in (s, s.top, s.prev, c, c.a, c.a.evaluate45, c.a.ev)
                ],
            ]
        },
    )


if __name__ == "__main__":
    plan = select(*load())
    OUT.mkdir(exist_ok=False)
    s.prev.write(OUT / "selection.json", plan)
    for key, d in plan["choices"].items():
        print(key, d, plan["early"][key].get(d["best"]))
