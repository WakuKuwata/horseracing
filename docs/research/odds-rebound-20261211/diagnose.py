"""Check overlap and separate 3rd-or-better frequency from conversion to wins."""

from pathlib import Path

import numpy as np
import pandas as pd
import score_rebound as e

r, s, OUT = e.r, e.s, e.OUT


def main():
    assert all(s.eh.sha(Path(k)) == v for k, v in s.eh.read(OUT / "audit.json").items())
    z, y = r.load()
    post = pd.read_parquet(r.q.OUT / "observed.parquet")
    assert (post[r.p.f.key].to_numpy() == z[r.p.f.key].to_numpy()).all()
    t = pd.concat([z, y], axis=1)
    t["placed"] = post.placed
    t["true_scene"] = np.array(r.q.tr.SCENES)[post.scenario.astype(int)]
    t["year"] = t.race_date.str[:4].astype(int)
    m = e.fields(z)
    m["excluded"] = z.old157 & ~z.target
    m["same_price"] = m["core"] & z.d_gap.ge(1) & z.experienced
    m["partial"] = m["same_price"] & z.pace_aligned
    m["past_bad_now_better"] = z.target & z.reversal
    m["past_bad_now_better_fresh"] = m["core"] & z.reversal
    m["gap_control"] = m["core"] & z.d3gap.le(0.02)
    masks = r.grid(z)
    for k in (
        "core.dirt.near_hidden",
        "six.dirt.closer",
        "fair.dirt.proven",
        "short.all.proven",
    ):
        m[k] = pd.Series(z.index.isin(masks[k]), index=z.index)
    rows = []
    for source, panel in t.groupby("source"):
        for period, u in e.sd.et.periods(panel):
            if period not in ("all", "early", "later") or not len(u):
                continue
            for k, mask in m.items():
                a = u.loc[mask.loc[u.index]]
                if not len(a):
                    continue
                rows.append(
                    dict(
                        source=source,
                        period=period,
                        rule=k,
                        places=int(a.placed.sum()),
                        place_rate=a.placed.mean(),
                        true_hit=int((a.true_scene == a.predicted).sum()),
                        **e.summaries(a),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "diagnosis.csv", index=False, encoding="utf-8-sig")
    # Independent pre-race reconstruction of the strict 28-ticket rule.
    lead = (
        z.d_rank.isin([4, 5])
        & (z.d_p * z.low > 1)
        & (z.d_p * z.low <= 1.5)
        & (z.distance > 1400)
        & z.dirt
    )
    ids = z.loc[z.D | z.old27 | z.prior372 | z.old157, "race_id"]
    gap = z.race_id.map(z[z.d_rank.eq(3)].set_index("race_id").d_p) - z.d_p
    alt = (z.prev_finish >= 4) & (
        (z.beaten <= 0.5)
        | (z.prev_split_rank <= 3)
        | ((z.prev_final_corner - z.prev_finish) >= 3)
    )
    v = (
        z[lead & ~z.race_id.isin(ids) & (gap <= 0.02) & alt]
        .sort_values(
            ["prob_mix", "d_rank", "horse_number"], ascending=[False, True, True]
        )
        .drop_duplicates("race_id")
    )
    assert set(v.index) == set(masks["core.dirt.near_hidden"])
    assert len(v) == 28 and y.loc[v.index, "paid"].sum() == 3570
    assert z.loc[z.target, "prev_valid"].all()
    s.eh.write(
        OUT / "delivery.json",
        {
            str(k): s.eh.sha(k)
            for k in [Path(__file__), OUT / "audit.json", OUT / "diagnosis.csv"]
        },
    )


if __name__ == "__main__":
    main()
