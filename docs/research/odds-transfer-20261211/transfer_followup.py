"""Post-hoc stress test for a price band with a disagreement on the favorite."""

from pathlib import Path

import pandas as pd
from transfer_fit import OUT, check, save
from transfer_score import load, stats
from transfer_select import pick


def main():
    check(OUT / "audit.json")
    z, _ = load()
    z["adjusted"] = z.low * (z.d_p + z.change)
    g = (
        (~z.isfav)
        & z.role_runs.gt(0)
        & z.d_ev.between(0.5, 1)
        & z.risk.ge(0.15)
        & z.f_d_rank.gt(1)
    )
    m = g & z.delta.ge(0.005)
    rows = []
    files = []
    ix = pick(z, m, "adjusted")
    flags = z.index.isin(ix)
    same = z.race_id.isin(z.loc[ix, "race_id"])
    tickets = z.loc[ix].sort_values("race_date")
    for tag, i in dict(
        adjusted=ix,
        original=pick(z, m, "d_ev"),
        normal=pick(z, m, "normal"),
        no_gain=pick(z, g, "d_ev"),
        same_D=pick(z, g & same, "d_ev"),
        market=pick(z, same & ~z.isfav, "market"),
        conditional=pick(z, m, "conditional"),
        adverse=z.index[flags & z.event],
        other=z.index[flags & z.f_state.eq(3)],
        favwin=z.index[flags & z.f_state.eq(0)],
        low=z.index[flags & z.d_rank.ge(8)],
    ).items():
        a = z.loc[i]
        for source, v in a.groupby("source"):
            for pool, b in dict(full=v, old=v[~v.fresh], fresh=v[v.fresh]).items():
                for per, t in dict(
                    all=b, early=b[b.year.le(2023)], later=b[b.year.ge(2024)]
                ).items():
                    if len(t):
                        rows.append(
                            dict(
                                source=source,
                                rule=tag,
                                pool=pool,
                                period=per,
                                zero2=(t.paid.sum() - t.paid.nlargest(2).sum())
                                / len(t),
                                **stats(t, tag == "adjusted"),
                            )
                        )
    d = pd.DataFrame(rows)
    for k, v in dict(posthoc=d, examples=tickets).items():
        p = OUT / (k + ".csv")
        v.to_csv(p, index=False)
        files.append(p)
    print(
        d.query(
            'source=="JRDB" and pool=="old" and (period=="all" or rule=="adjusted")'
        )["rule period n hits roi net events event_hits zero zero2 lo hi".split()]
        .round(2)
        .to_string(index=False)
    )
    save("followup", [Path(__file__), OUT / "audit.json", *files])


if __name__ == "__main__":
    main()
