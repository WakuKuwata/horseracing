"""Exploratory diagnostics only. Contrast the actual tickets with relaxing each gate."""

from pathlib import Path

import evaluate_resilience as e
import numpy as np
import pandas as pd

s, q, OUT = e.s, e.q, e.OUT


def main():
    assert all(
        s.eh.sha(Path(k)) == v for k, v in s.eh.read(OUT / "manifest.json").items()
    )
    z, y = q.load()
    flags = q.grid(z)
    idx = flags["fresh.all.align"]
    b = z.index.isin(idx)
    assert (z.loc[b, "novel"] & ~z.loc[b, "prior_race"] & ~z.loc[b, "short"]).all()
    assert (
        not z.loc[b, "race_id"].isin(z.loc[z.D | z.prior372 | z.old27, "race_id"]).any()
    )
    assert z.loc[b, "race_id"].is_unique
    j = z.source.eq("JRDB")
    assert ((b & j).sum(), y.loc[b & j, "win"].sum(), y.loc[b & j, "paid"].sum()) == (
        157,
        18,
        19310,
    )
    mat = z[["prob_" + k for k in q.tr.SCENES]].to_numpy()
    gap = np.sort(mat, axis=1)[:, 2] - np.sort(mat, axis=1)[:, 1]
    no_signal = z.index.isin(flags["fresh.all.baseline"])
    no_match = z.index.isin(flags["fresh.all.up"])
    m = z.preferred.eq(z.predicted)

    def choose(cond):
        v = (
            z[q.families(z)["fresh"] & cond]
            .sort_values(
                ["prob_mix", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .drop_duplicates("race_id")
        )
        return z.index.isin(v.index)

    high = z.d_rank.gt(3)
    masks = dict(
        main=b,
        top3=b & ~high,
        back=b & high,
        turf=b & ~z.dirt,
        dirt=b & z.dirt,
        back_turf=b & high & ~z.dirt,
        back_dirt=b & high & z.dirt,
        early_est=b & z.ahead,
        late_est=b & ~z.ahead,
        past_lead=b & z.lead_n.ge(2),
        past_chase=b & z.chase_n.ge(2),
        support=b
        & (
            np.select(
                [z.preferred.eq(k) for k in q.tr.SCENES],
                [z[k + "_total_n"] for k in q.tr.SCENES],
            )
            > 0
        ),
        narrow=b & (gap < 0.001),
        gap01=b & (gap >= 0.001),
        gap05=b & (gap >= 0.005),
        gap1=b & (gap >= 0.01),
        tie=b & (gap == 0),
        no_signal=no_signal,
        no_match=no_match,
        match_only=choose(z.experienced & m),
        up_mismatch=choose(z.experienced & ~m & z.gain.ge(0.01)),
        back_no_signal=no_signal & high,
        back_no_match=no_match & high,
        high_only=choose(high & z.experienced & m & z.gain.ge(0.01)),
        below150=b & z.d_ev.le(1.5),
        midEV=b & z.d_ev.gt(1.5) & z.d_ev.le(2),
        above200=b & z.d_ev.gt(2),
        prior234=z.prior234,
        combined=z.prior | z.prior234 | b,
        same_base=no_signal & z.race_id.isin(z.loc[b, "race_id"]),
        same_up=no_match & z.race_id.isin(z.loc[b, "race_id"]),
    )
    assert masks["same_base"].sum() == b.sum() == masks["same_up"].sum()
    v = pd.read_parquet(OUT / "observed.parquet")
    t = pd.concat([z, y], axis=1)
    t["placed"] = v.placed
    t["real"] = np.array(q.tr.SCENES)[v.scenario.astype(int)]
    t["year"] = z.race_date.str[:4].astype(int)
    t["margin"] = gap
    masks["pace_correct"] = b & t.real.eq(z.predicted)
    masks["pace_incorrect"] = b & t.real.ne(z.predicted)
    rows = []
    for src, panel in t.groupby("source"):
        for period, u in e.sd.et.periods(panel):
            if period == "forward" or u.empty:
                continue
            days = sorted(u.race_date.unique())
            w = (
                e.sd.ev.weights(len(days))
                if period in ("all", "early", "later")
                else None
            )
            for k, mask in masks.items():
                a = u.loc[u.index.intersection(z.index[mask])]
                rows.append(
                    dict(
                        source=src,
                        period=period,
                        rule=k,
                        matched=int(b[a.index].sum()),
                        actual_top3=int(a.placed.sum()),
                        base=a.base_prob_mix.mean(),
                        pred=a.prob_mix.mean(),
                        pace_gap=a.margin.median(),
                        **e.sd.et.sc.metrics(a, days, w),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "checks.csv", index=False, encoding="utf-8-sig")
    s.eh.write(
        OUT / "audit.json",
        {
            str(k): s.eh.sha(k)
            for k in [Path(__file__), OUT / "manifest.json", OUT / "checks.csv"]
        },
    )


if __name__ == "__main__":
    main()
