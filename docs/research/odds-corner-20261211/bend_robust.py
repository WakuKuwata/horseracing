"""Descriptive adjustments and sensitivity when no pre-3rd-turn checkpoint is expected."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from adapt_select import pick
from bend_analysis import masks
from bend_raw import OUT, check, save
from bend_score import stats


def matched(v, flag, y):
    v = v[y.notna()]
    codes = pd.MultiIndex.from_arrays(
        [
            v.d_rank,
            np.searchsorted([0.025, 0.04, 0.06, 0.09, 0.13], v.market, side="right"),
        ]
    )
    groups = pd.factorize(codes)[0]
    days = pd.factorize(v.race_date)[0]
    a = np.zeros((days.max() + 1, groups.max() + 1, 2, 2))
    ix = (days, groups, flag.loc[v.index].to_numpy(int))
    np.add.at(a[:, :, :, 0], ix, 1)
    np.add.at(a[:, :, :, 1], ix, y.loc[v.index].to_numpy(float))

    def calculate(t):
        n = t[:, :, :, 0]
        denom = np.maximum(n.sum(axis=2), 1)
        w = (n[:, :, 0] * n[:, :, 1] / denom).sum(axis=1)
        return (t[:, :, :, 1] * n[:, :, ::-1] / denom[:, :, None]).sum(axis=1) / w[
            :, None
        ]

    other, high = calculate(a.sum(axis=0, keepdims=True))[0]
    rng = np.random.default_rng(1211)
    draws = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=5000)
    vals = calculate((draws @ a.reshape(len(a), -1)).reshape(-1, *a.shape[1:]))
    lo, hi = np.quantile(vals[:, 1] - vals[:, 0], [0.025, 0.975])
    return dict(n=len(v), high=high, other=other, delta=high - other, lo=lo, hi=hi)


def main():
    check(OUT / "export.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    v = x[x.source.eq("JRDB") & x.target]
    rows = []
    for per, g in periods(v):
        for tag, flag, label in [
            ("traveled", g.reach.eq(1), g.win.where(g.reach.notna())),
            ("pred_reach", g.p_reach.ge(0.3), g.reach),
            ("pred_convert", g.p_convert.ge(0.15), g.convert),
            ("pred_joint", g.p_joint.ge(0.06), g.joint),
            ("pred_joint_win", g.p_joint.ge(0.06), g.win),
            ("advance", g.p_middle.ge(0.25), g.middle),
            ("bend", g.p_sweep.ge(0.2), g.sweep),
        ]:
            rows.append(dict(period=per, stat=tag, **matched(g, flag, label)))
    m = masks(x)
    valid = (
        x.target
        & x.reach_n.gt(0)
        & x.d_rank.ge(6)
        & x.track_code.eq(2)
        & x.r_joint.le(5)
    )
    rows2 = []
    for key, mid in dict(
        full=x.layout.eq(1111),
        defined=x.layout.ne(11),
        experience=x.layout.ne(11) & x.middle_n.gt(0),
    ).items():
        b = pick(x, valid & ((mid & x.r_middle.le(5)) | x.r_sweep.le(5)), "p_joint")
        ab = m["A"] | (b & ~x.race_id.isin(x.loc[m["A"], "race_id"]))
        abc = ab | (m["C"] & ~x.race_id.isin(x.loc[ab, "race_id"]))
        for k, mark in dict(B=b, ABC=abc).items():
            for per, g in periods(x[mark & x.source.eq("JRDB")]):
                rows2.append(dict(layout=key, rule=k, period=per, **stats(g)))
    pd.DataFrame(rows).to_csv(OUT / "matched.csv", index=False)
    pd.DataFrame(rows2).to_csv(OUT / "layout.csv", index=False)
    save(
        "robust",
        [Path(__file__), OUT / "export.json", OUT / "matched.csv", OUT / "layout.csv"],
    )


if __name__ == "__main__":
    main()
