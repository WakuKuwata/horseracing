"""Paired day uncertainty, race sensitivity, and observed finish attribution."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_podium_scores as sc
from .hurdle_sustain_robustness import leave_one_out

OUT, n, s, c = sc.OUT, sc.n, sc.s, sc.c
SHORTLIST = [
    "move_near_100",
    "promo_form_third_rank",
    "late_promo_separate_rank",
    "transition_near",
    "opponents_independent_binary",
]


def decompose(name, period, a, selected):
    dt = a.new_top2 - a.base_top2
    dp = a.new_place - a.base_place
    z = a[["race_id"]].assign(
        target=selected[a.index],
        move2=dt,
        move3=dp - dt,
        finish=np.select(
            [a.top2.eq(1), a.place.eq(1)], ["top2", "paid_third"], default="outside"
        ),
        top2=dt * (a.new_top2 + a.base_top2 - 2 * a.top2.astype(float)),
        place=dp * (a.new_place + a.base_place - 2 * a.place.astype(float)),
    )
    z = z[(dt.abs() > 1e-12) | (dp.abs() > 1e-12)]
    group = (
        z.groupby(["target", "finish"])
        .agg(
            rows=("race_id", "size"),
            move2=("move2", "sum"),
            move3=("move3", "sum"),
            top2_sum=("top2", "sum"),
            place_sum=("place", "sum"),
        )
        .reset_index()
    )
    return group.assign(
        period=period,
        model=name,
        all_rows=len(a),
        top2_contribution=group.top2_sum / len(a),
        place_contribution=group.place_sum / len(a),
    )


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = sc.load()
    audit = c.sealed(c.read(OUT / "scores.json"), "evaluation_sha")
    assert audit["training"] == proof["report_sha"] and audit["code"] == c.file_sha(
        sc.__file__
    )
    assert all(
        c.file_sha(OUT / (k + ".csv")) == sha for k, sha in audit["files"].items()
    )
    scores = pd.read_csv(OUT / "metrics.csv").set_index(["model", "period"])
    ref = pd.read_parquet(OUT / "anchor.parquet")
    card = (
        pd.read_parquet(OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(card[n.K], ref[n.K])
    selected = sc.model.inp.active(card)["target"]
    _, market = s.rs.cohorts_for(ref, prices, frozen, True)
    draws, rows, groups = {}, [], []
    for name in SHORTLIST:
        z = pd.read_parquet(OUT / (name + ".parquet"))
        _, m = s.rs.cohorts_for(z, prices, frozen, True)
        pd.testing.assert_frame_equal(
            m[n.K + ["market_group"]], market[n.K + ["market_group"]]
        )
        alt = z.copy()
        alt[sc.model.inp.BASE] = ref[sc.b.NEW].to_numpy()
        paired = m.copy()
        for k in n.EVENTS:
            paired["control_corrected_" + k] = market["candidate_corrected_" + k]
        if name == "move_near_100":
            _, _, large = sc.model.layout(card)
            mask = selected & large
            np.testing.assert_allclose(
                (z.new_place - ref.new_place)[mask],
                card["drop"][mask],
                atol=1e-14,
                rtol=0,
            )
        for period, a in sc.history.prior.periods(z):
            if period not in sc.PERIODS:
                continue
            src = scores.loc[(name, period)]
            g = m[m.race_id.isin(a.race_id)]
            if period not in draws:
                draws[period] = sc.history.samples(a, g)
            for control, v, w in [
                ("incumbent", a, g),
                ("anchor", alt.loc[a.index], paired.loc[g.index]),
            ]:
                delta = s.measures(v, w)
                prefix = "" if control == "incumbent" else "delta_"
                np.testing.assert_allclose(
                    [delta[k] for k in sc.KEYS],
                    [src[prefix + k] for k in sc.KEYS],
                    atol=1e-12,
                    rtol=0,
                )
                drop = leave_one_out(v, w)
                keys = (
                    sc.KEYS
                    if control == "incumbent"
                    else sc.KEYS[2 if src.held else 1 :]
                )
                affected = v.loc[
                    (v.new_top2 - v.base_top2).abs().gt(1e-12)
                    | (v.new_place - v.base_place).abs().gt(1e-12),
                    "race_id",
                ].unique()
                affected_mask = drop.race_id.isin(affected)
                passed = drop[keys].lt(-1e-12).all(axis=1)
                rows.append(
                    dict(
                        model=name,
                        period=period,
                        control=control,
                        **delta,
                        **sc.history.intervals(v, w, draws[period]),
                        loo_pass=int(passed.sum()),
                        affected=len(affected),
                        affected_pass=int(passed[affected_mask].sum()),
                        **{"loo_" + k: int(drop[k].lt(-1e-12).sum()) for k in keys},
                    )
                )
                if control == "anchor":
                    part = decompose(name, period, v, selected)
                    np.testing.assert_allclose(
                        [part.top2_contribution.sum(), part.place_contribution.sum()],
                        [delta["top2"], delta["place"]],
                        atol=1e-12,
                        rtol=0,
                    )
                    groups.append(part)
    files = dict(
        sensitivity=sc.save("sensitivity", rows),
        outcomes=sc.save("outcomes", pd.concat(groups, ignore_index=True)),
    )
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                evaluation=audit["evaluation_sha"],
                files=files,
            ),
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    run()
