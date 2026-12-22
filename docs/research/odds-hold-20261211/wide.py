"""Sensitivity analysis excluding the 388 races and allowing other A picks."""

import pandas as pd
import score as h

x = h.data()
_, f, _ = h.rules(x)
z = f[["H016", "H084", "H094"]].copy()
z["pair"] = z.H016 | z.H084
assert not x.loc[z.pair, "race_id"].duplicated().any()
assert not set(x.loc[z.any(axis=1), "race_id"]) & set(x.loc[x.existing, "race_id"])
cols = h.m.KEY + [
    "existing",
    "market_rank",
    "D_rank",
    "reach",
    "convert",
    "base_convert",
    "paid",
    "win",
]
h.write(x[cols].join(z).loc[z.any(axis=1)], "wide-extra.csv")
rows = []
for src, t in x.assign(A_high=x.existing).groupby("source"):
    for k, q in [
        ("all", t),
        ("early", t[t.year < 2024]),
        ("late", t[t.year >= 2024]),
    ] + [(str(y), v) for y, v in t.groupby("year")]:
        if not len(q):
            continue
        a = h.s.groups(q, z.loc[q.index], ci=src == "JRDB" and k in ["all", "late"])
        rows.append(a.rename_axis("rule").reset_index().assign(source=src, period=k))
h.write(pd.concat(rows, ignore_index=True), "wide-results.csv")
