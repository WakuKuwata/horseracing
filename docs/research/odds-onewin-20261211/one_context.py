"""Decompose actual first choices, finish conversion, and exposure of former opponents."""

from pathlib import Path

import pandas as pd
from one_audit import selections
from one_history import OUT, check, save


def main():
    check(OUT / "export.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    m, _ = selections(x)
    rows = []
    others = ~x.skip & x.history_ok & x.mid & x.d_rank.between(6, 7)
    for k, mask in [
        ("other_mid", others),
        ("unselected", others & x.verified & x.delta.gt(0)),
        *[(name, m[name]) for name in ["old104", "matched", "wide", "union"]],
    ]:
        b = x[mask & x.source.eq("JRDB")]
        for tag, sel in dict(
            all=b.age.gt(0),
            placed=b.placed.eq(1),
            front=b.early.le(3),
            notfront=b.early.gt(3),
            atbend=b.final_corner.le(3),
            afterbend=b.final_corner.gt(3),
            exposed=b.broke & b.win_observed.ge(8),
            oppwin=b.verified & b.win_observed.ge(8),
            oppfail=b.broke & b.win_winners.eq(0) & b.win_observed.ge(8),
            two=b.verified & b.delta.gt(0),
            rival=b.l_observed.ge(4) & b.strong,
            no_rival=b.l_observed.ge(4) & b.l_winners.eq(0),
            eased=b.weaker & b.l_hard.eq(1),
            credit_eased=b.l_credit.eq(1) & b.weaker,
        ).items():
            g = b[sel]
            if not len(g):
                continue
            field = x[x.race_id.isin(g.race_id)]
            top = field[field.d_rank.le(3)]
            fav = field[field.d_rank.eq(1)]
            rows.append(
                dict(
                    rule=k,
                    segment=tag,
                    n=len(g),
                    races=g.race_id.nunique(),
                    wins=g.win.sum(),
                    top3=g.placed.sum(),
                    roi=g.paid.mean(),
                    net=g.paid.sum() - len(g) * 100,
                    d1_wins=fav.win.sum(),
                    d1_est=fav.d_p.sum(),
                    d3_wins=top.win.sum(),
                    d3_est=top.d_p.sum(),
                    d=g.d_p.sum(),
                    market=g.market.sum(),
                    full=g.full.sum(),
                )
            )
    dest = OUT / "context.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    save("context", [Path(__file__), OUT / "export.json", dest])


if __name__ == "__main__":
    main()
