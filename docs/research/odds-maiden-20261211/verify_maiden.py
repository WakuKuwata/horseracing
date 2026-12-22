"""Pair descriptive controls using pre-race covariates and audit the ticket ledgers."""

from pathlib import Path

import numpy as np
import pandas as pd
from margins import OUT, check, save, sc
from scipy.optimize import linear_sum_assignment


def main():
    for name in ["inputs", "learn", "selection", "evaluated", "report"]:
        check(OUT / (name + ".json"))
    t = pd.read_parquet(OUT / "replay.parquet")
    a = t[t.source.eq("JRDB")]
    x = a[a.old52]
    y = a[a.old_control]
    assert len(x) == 52 and len(y) == 100

    def gap(key):
        return abs(x[key].to_numpy(float)[:, None] - y[key].to_numpy(float))

    cost = (
        gap("d_p") / 0.02
        + abs(np.log(x.low.to_numpy()[:, None] / y.low.to_numpy()[None, :])) / 0.25
        + gap("distance") / 200
        + gap("year") / 2
    )
    cost += 10000 * (gap("dirt") + gap("d_rank"))
    left, right = linear_sum_assignment(cost)
    assert cost[left, right].max() < 10000
    cols = "race_id race_date horse_id horse_number distance d_rank surface low d_p pos enhanced gap idm_step weaken next_runs next_win was_front early final_corner placed win paid".split()
    pairs = pd.concat(
        [
            x.iloc[left][cols].reset_index(drop=True).add_prefix("selected_"),
            y.iloc[right][cols].reset_index(drop=True).add_prefix("control_"),
        ],
        axis=1,
    )
    pairs.to_csv(OUT / "matched.csv", index=False)
    for u in [x, y.iloc[right], y, a[a.old_long]]:
        print(
            len(u),
            u.win.sum(),
            u.paid.mean(),
            u.d_p.mean(),
            u.low.mean(),
            u.enhanced.mean(),
            u.pos.mean(),
            u.early.le(3).sum(),
            (u.was_front.eq(0) & u.early.le(3)).sum(),
            u.placed.sum(),
            u.top_loss.sum(),
        )
    forecast = pd.read_parquet(OUT / "forecast.parquet")
    assert (
        forecast.known.isna() | forecast.known.le(pd.to_datetime(forecast.race_date))
    ).all()
    assert (
        forecast.latest.isna() | forecast.latest.le(pd.to_datetime(forecast.race_date))
    ).all()
    assert np.allclose(forecast.groupby("race_id").enhanced.sum(), 1)
    assert (x.prev_id == x.prev_race_id).all() and np.allclose(x.beaten, x.gap)
    old = pd.read_csv(sc.OUT / "details.csv", dtype={"レースID": str})
    log = pd.read_csv(OUT / "exclusions.csv", dtype={"race_id": str})
    assert not set(old.レースID) & set(log[log.eligible].race_id)
    s = pd.read_csv(OUT / "posthoc.csv")
    c = pd.read_csv(OUT / "comparison.csv", dtype={"race_id": str})
    for src in ["JRDB", "JRA"]:
        u = t[t.source.eq(src)]
        # Independent ticket reconstruction from dated facts.
        valid = (
            u.race_id.isin(log.loc[log.eligible, "race_id"])
            & u.distance.gt(1400)
            & u.d_rank.between(4, 7)
            & u.prev_distance.gt(u.distance)
            & (u.next_win.ge(1) | (u.before_top - u.today_top).ge(2))
        )
        v = (
            u[valid]
            .assign(score=u.enhanced * u.low)
            .sort_values(
                ["score", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .drop_duplicates("race_id")
        )
        for key, b in dict(
            new_all=v, new_turf_low=v[v.prev_track_code.eq(1) & (v.d_p * v.low).lt(0.8)]
        ).items():
            r = c[c.source.eq(src) & c[key]]
            assert set(zip(b.race_id, b.horse_number)) == set(
                zip(r.race_id, r.horse_number)
            )
            for period, df in dict(
                all=r, early=r[r.race_date.lt("2024")], later=r[r.race_date.ge("2024")]
            ).items():
                if df.empty:
                    continue
                row = s[s.source.eq(src) & s.period.eq(period) & s.rule.eq(key)].iloc[0]
                assert (
                    len(df) == row.n
                    and row.hits == df.win.sum()
                    and np.isclose(row.roi, df.paid.mean())
                    and row.net == df.paid.sum() - 100 * len(df)
                )
                assert df.race_id.is_unique
                print(src, key, period, len(df), row.hits, round(row.roi, 2))
    save("verified.json", [Path(__file__), OUT / "report.json", OUT / "matched.csv"])


if __name__ == "__main__":
    main()
