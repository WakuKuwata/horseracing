"""Audit held heads, day sensitivity, and exact market arithmetic for the added mix."""

import numpy as np
import pandas as pd
from . import hurdle_third_scores as score
from .hurdle_sustain_robustness import leave_one_out

s, OUT, KEYS = score.s, score.OUT, score.KEYS


def run():
    _, prices, frozen = score.prepare()
    records = pd.read_csv(OUT / "blend.csv").set_index(["lock", "period"])
    checks = []
    for name in score.h.inp.LOCKS:
        original = pd.read_parquet(OUT / (name + ".parquet"))
        blend = pd.read_parquet(OUT / (name + "_blend.parquet"))
        pd.testing.assert_frame_equal(
            blend.drop(columns="new_place"),
            original.drop(columns="new_place"),
            check_exact=True,
        )
        left, right = [
            pd.read_parquet(OUT / (name + "_" + key + ".parquet"))
            for key in ["third_fast", "brier_opponents"]
        ]
        np.testing.assert_array_equal(
            blend.new_place, (left.new_place + right.new_place) / 2
        )
        _, market = s.rs.cohorts_for(blend, prices, frozen, True)
        a = market.merge(
            original[s.n.K + ["new_place"]], on=s.n.K, validate="one_to_one"
        )
        a["control_corrected_place"] = a.new_place
        for key in ["win", "top2"]:
            a["control_corrected_" + key] = a["candidate_corrected_" + key]
        comparison = blend.assign(
            base_win=original.new_win,
            base_top2=original.new_top2,
            base_place=original.new_place,
        )
        for period, g in score.prior.periods(comparison):
            q = a[a.race_id.isin(g.race_id)]
            loss = (g.new_place - g.place) ** 2 - (g.base_place - g.place) ** 2
            delta = loss.mean()
            market_delta = 0.0
            for label in ["model_higher", "model_lower"]:
                v = q[q.market_group.eq(label)]
                market_delta += (
                    100
                    / 6
                    * (
                        abs((v.candidate_corrected_place - v.place).mean())
                        - abs((v.new_place - v.place).mean())
                    )
                )
            np.testing.assert_allclose(
                [delta, market_delta],
                records.loc[
                    (name, period), ["vs_lock_place", "vs_lock_market_pp"]
                ].to_numpy(float),
                atol=1e-12,
                rtol=0,
            )
            if period not in score.PERIODS:
                continue
            excluded = leave_one_out(g, q)
            checks.append(
                dict(
                    lock=name,
                    period=period,
                    races=len(excluded),
                    place_better=int((excluded.place < 0).sum()),
                    market_better=int((excluded.market_pp < 0).sum()),
                    both_better=int(
                        ((excluded.place < 0) & (excluded.market_pp < 0)).sum()
                    ),
                    worst_place=excluded.place.max(),
                    worst_market_pp=excluded.market_pp.max(),
                )
            )
    score.save("sensitivity", checks)
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    run()
