"""Evaluate sensitivity of the agreement rule and compare the fixed populations."""

import pandas as pd
import numpy as np
from . import hurdle_sustain_scores as score

s, model, OUT = score.s, score.model, score.OUT


def leave_one_out(z, market):
    # Each column is a recalculation with all runners of one race excluded.
    ids = pd.Index(z.race_id.unique(), name="race_id")
    out = pd.DataFrame(index=ids)
    out["race_date"] = z.drop_duplicates("race_id").set_index("race_id").race_date
    for k in s.n.EVENTS:
        if k == "win":
            d = np.where(z.win, np.log(z.base_win / z.new_win), 0.0)
            den = z.win.astype(int)
        else:
            d = (z["new_" + k] - z[k]) ** 2 - (z["base_" + k] - z[k]) ** 2
            den = pd.Series(1, index=z.index)
        numer = pd.Series(d, index=z.index).groupby(z.race_id).sum()
        out[k] = (numer.sum() - numer) / (den.sum() - den.groupby(z.race_id).sum())
    out["market_pp"] = 0.0
    for label in ["model_higher", "model_lower"]:
        g = market[market.market_group.eq(label)]
        count = g.groupby("race_id").size().reindex(ids, fill_value=0)
        for k in s.n.EVENTS:
            for arm, factor in [("control", -1), ("candidate", 1)]:
                residual = g[arm + "_corrected_" + k] - g[k]
                total = residual.groupby(g.race_id).sum().reindex(ids, fill_value=0)
                out["market_pp"] += (
                    factor * 100 / 6 * ((total.sum() - total) / (len(g) - count)).abs()
                )
    return out.reset_index()


def run():
    _, prices, frozen = s.load()
    card = model.panel().query("race_date>='2018'").reset_index(drop=True)
    ref = pd.read_parquet(OUT / "fixed.parquet")
    low = model.m.prev.eligible(card, "lower") & card.op.eq(0)
    fast = low & card.speed_recent.gt(0)
    change = ref.new_place.gt(ref.base_place + 1e-12)
    both = card.joint.gt(0)
    groups = dict(
        unconfirmed_up=fast & change & ~both,
        confirmed_up=fast & change & both,
        unconfirmed=fast & ~both,
        confirmed=fast & both,
        maiden=card.op.eq(0),
        promotion=card.promoted.eq(1),
    )
    rows = []
    stress = []
    for name in [
        "fixed",
        "agreement",
        "sustain",
        "growth",
        "fixed_stop",
        "agreement_stop",
    ]:
        z = pd.read_parquet(OUT / (name + ".parquet"))
        _, market = s.rs.cohorts_for(z, prices, frozen, True)
        for period, a in score.periods(z):
            if period not in [
                "2022-25",
                "all",
                "2018-21",
                "2026",
                "main",
                "through_h1",
            ]:
                continue
            for group, mask in groups.items():
                part = a[mask.loc[a.index]]
                rows.append(
                    dict(
                        model=name,
                        period=period,
                        group=group,
                        rows=len(part),
                        actual=part.place.sum(),
                        base=part.base_place.sum(),
                        new=part.new_place.sum(),
                        brier=(
                            (part.new_place - part.place) ** 2
                            - (part.base_place - part.place) ** 2
                        ).mean(),
                    )
                )
            if period == "2022-25":
                g = market[market.race_id.isin(a.race_id)]
                loss = leave_one_out(a, g)
                for row in loss.iloc[::60].itertuples():
                    check = s.measures(
                        a[a.race_id.ne(row.race_id)], g[g.race_id.ne(row.race_id)]
                    )
                    np.testing.assert_allclose(
                        [getattr(row, k) for k in score.KEYS],
                        [check[k] for k in score.KEYS],
                        rtol=0,
                        atol=1e-12,
                    )
                stress.append(
                    dict(
                        model=name,
                        omissions=len(loss),
                        place_pass=int(loss.place.lt(0).sum()),
                        all_pass=int(loss[score.KEYS].lt(0).all(axis=1).sum()),
                        place_min=loss.place.min(),
                        place_max=loss.place.max(),
                    )
                )
    score.save("subgroups", rows)
    score.save("sensitivity", stress)
    print(pd.DataFrame(stress).to_string(index=False))


if __name__ == "__main__":
    run()
