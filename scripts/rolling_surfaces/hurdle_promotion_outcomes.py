"""Explain the paid-place loss by observed finish, strictly after prediction."""

import numpy as np
import pandas as pd
from . import hurdle_promotion_scores as sc


def run():
    out, c = sc.OUT, sc.c
    audit = c.sealed(c.read(out / "audit.json"), "audit_sha")
    assert audit["files"]["intersection"] == c.file_sha(out / "intersection.parquet")
    z = (
        pd.read_parquet(out / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    s = pd.read_parquet(out / "intersection.parquet")
    pd.testing.assert_frame_equal(z[sc.n.K], s[sc.n.K])
    delta = s.new_top2 - z.lock_top2
    mask = sc.model.groups(z)
    q = mask["promo"] & mask["mid"]
    a = z[sc.n.K].assign(
        selected=q,
        change=delta,
        finish=np.select(
            [z.top2.eq(1), z.place.eq(1)], ["top2", "paid_third"], default="outside"
        ),
        top2=delta * (s.new_top2 + z.lock_top2 - 2 * z.top2.astype(float)),
        place=delta * (s.new_place + z.lock_place - 2 * z.place.astype(float)),
    )
    parts = []
    metrics = (
        pd.read_csv(out / "sensitivity.csv")
        .query("model=='intersection' and control=='fifth'")
        .set_index("period")
    )
    for period, rows in sc.prev.old.prior.periods(a):
        if period not in metrics.index:
            continue
        active = rows[rows.change.abs().gt(1e-12)]
        grouped = (
            active.groupby(["selected", "finish"])
            .agg(
                rows=("change", "size"),
                predicted_change=("change", "sum"),
                top2_sum=("top2", "sum"),
                place_sum=("place", "sum"),
            )
            .reset_index()
        )
        for k in ["top2", "place"]:
            grouped[k + "_contribution"] = grouped[k + "_sum"] / len(rows)
            np.testing.assert_allclose(
                grouped[k + "_contribution"].sum(),
                metrics.loc[period, k],
                rtol=0,
                atol=1e-12,
            )
        parts.append(
            grouped.assign(period=period, affected_races=active.race_id.nunique())
        )
    sc.save("outcomes", pd.concat(parts, ignore_index=True))


if __name__ == "__main__":
    run()
