"""Decomposition, clock contexts, and a post hoc equal-weight comparison."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_third_scores as score

s, c, n, OUT, KEYS = score.s, score.c, score.n, score.OUT, score.KEYS


def contexts(card, ref):
    active = card.jump_starts.eq(2)
    eligible = active & card.groupby("race_id").race_id.transform("size").ge(8)
    fast = eligible & card.speed_recent.gt(0)
    mid = card.band.eq(1)
    selected = (
        active
        & (card.op.eq(0) | card.promoted.eq(1))
        & mid
        & ref.new_place.gt(ref.base_place + 1e-12)
    )
    groups = dict(
        all=active,
        eligible=eligible,
        middle_up=selected,
        rivals=~active,
        fast=fast,
        fast_fade=fast & card.kick_last.lt(0),
        fast_no_fade=fast & card.kick_last.ge(0),
        fast_confirmed=fast & card.joint.gt(0),
        fast_unconfirmed=fast & ~card.joint.gt(0),
        fast_tougher=fast & card.change_idm.gt(0),
        fast_easier=fast & card.change_idm.le(0),
        fast_moved=fast & card.move.eq(1),
        fast_same=fast & card.move.eq(0),
        fast_same_trip=fast & card.trip_shift.eq(0),
        fast_new_trip=fast & card.trip_shift.ne(0),
        fast_longer=fast & card.trip_shift.gt(0),
        fast_shorter=fast & card.trip_shift.lt(0),
    )
    for j in range(3):
        groups["band" + str(j)] = eligible & card.band.eq(j)
        groups["fast_band" + str(j)] = fast & card.band.eq(j)
    return pd.DataFrame(groups)


def decompose(a):
    p = a.base_top2
    q = a.base_place - p
    dp = a.new_top2 - p
    dq = a.new_place - a.new_top2 - q
    residual = a.base_place - a.place
    by_two = dp * (2 * residual + dp + dq)
    by_three = dq * (2 * residual + dp + dq)
    np.testing.assert_allclose(
        by_two + by_three, (a.new_place - a.place) ** 2 - residual**2, atol=1e-13
    )
    return dict(
        rows=len(a),
        races=a.race_id.nunique(),
        actual_top2=a.top2.sum(),
        pred_top2=a.new_top2.sum(),
        actual_third=a.place.sum() - a.top2.sum(),
        pred_third=(a.new_place - a.new_top2).sum(),
        actual_place=a.place.sum(),
        pred_place=a.new_place.sum(),
        brier_top2_component=by_two.mean(),
        brier_third_component=by_three.mean(),
        place_brier_delta=(by_two + by_three).mean(),
    )


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = score.prepare()
    panel = (
        pd.read_parquet(OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    scores = c.sealed(c.read(OUT / "scores.json"), "evaluation_sha")
    assert scores["training"] == proof["report_sha"] and scores["files"][
        "metrics"
    ] == c.file_sha(OUT / "metrics.csv")
    d = pd.read_csv(OUT / "metrics.csv")
    slices = []
    details = []
    aggregate = []
    for lock in score.h.inp.LOCKS:
        datasets = {
            k: pd.read_parquet(OUT / (lock + k + ".parquet"))
            for k in ["", "_third_fast", "_brier_opponents"]
        }
        ref = datasets[""]
        groups = contexts(panel, ref)
        combined = ref.copy()
        combined["new_place"] = 0.5 * (
            datasets["_third_fast"].new_place + datasets["_brier_opponents"].new_place
        )
        datasets["_blend"] = combined
        combined.to_parquet(OUT / (lock + "_blend.parquet"), index=False)
        _, y = s.rs.cohorts_for(combined, prices, frozen, True)
        _, old = s.rs.cohorts_for(ref, prices, frozen, True)
        gcols = ["candidate_corrected_" + k for k in n.EVENTS]
        marked = y.copy()
        marked[["control_corrected_" + k for k in n.EVENTS]] = old[gcols].to_numpy()
        for period, a in score.prior.periods(combined):
            market = y[y.race_id.isin(a.race_id)]
            control = ref.loc[a.index]
            alt = a.copy()
            alt[["base_" + k for k in n.EVENTS]] = control[
                ["new_" + k for k in n.EVENTS]
            ].to_numpy()
            comp = marked.loc[market.index]
            delta = s.measures(alt, comp)
            risk = s.measures(a, market)
            assert delta["win"] == delta["top2"] == 0
            row = dict(
                model=lock + "_blend",
                lock=lock,
                period=period,
                **risk,
                **{"vs_lock_" + k: delta[k] for k in KEYS},
            )
            if period in score.PERIODS:
                draws = score.samples(a, market)
                row.update(score.intervals(a, market, draws))
                row.update(
                    {
                        "vs_lock_" + k: v
                        for k, v in score.intervals(alt, comp, draws).items()
                    }
                )
                for name, frame in datasets.items():
                    subset = frame.loc[a.index]
                    for label in ["field", *groups.columns]:
                        part = (
                            subset
                            if label == "field"
                            else subset.loc[groups.loc[a.index, label]]
                        )
                        if len(part):
                            slices.append(
                                dict(
                                    model=lock + name,
                                    period=period,
                                    group=label,
                                    **decompose(part),
                                )
                            )
                for tag in ["model_higher", "model_lower"]:
                    part = market[market.market_group.eq(tag)]
                    details.append(
                        dict(
                            lock=lock,
                            period=period,
                            group=tag,
                            rows=len(part),
                            actual=part.place.mean(),
                            incumbent=part.control_corrected_place.mean(),
                            prior=old.loc[
                                part.index, "candidate_corrected_place"
                            ].mean(),
                            new=part.candidate_corrected_place.mean(),
                        )
                    )
            aggregate.append(row)
    data = pd.concat([d, pd.DataFrame(aggregate)], ignore_index=True)
    data["incumbent_pass"] = data[KEYS].lt(-1e-12).all(axis=1)
    data["lock_pass"] = (
        data[["vs_lock_place", "vs_lock_market_pp"]].lt(-1e-12).all(axis=1)
    )
    tests = []
    for name, g in data.groupby("model"):
        a = g.set_index("period")
        res = dict(
            model=name,
            exploratory=name.endswith("_blend"),
            passes_incumbent=a.loc[list(s.SCOPES), "incumbent_pass"].all(),
            passes_lock=a.loc[list(s.SCOPES), "lock_pass"].all(),
        )
        for key in ["incumbent_pass", "lock_pass"]:
            res.update({k + "_" + key: a.at[k, key] for k in score.PERIODS})
        res["eligible"] = res["passes_incumbent"] and res["passes_lock"]
        tests.append(res)
    hashes = {
        key: score.save(key, a)
        for key, a in dict(
            slices=slices, blend=aggregate, blend_market=details, verdict=tests
        ).items()
    }
    c.write(
        OUT / "diagnosis.json",
        c.seal(
            dict(
                code=c.file_sha(__file__), scores=scores["evaluation_sha"], files=hashes
            ),
            "diagnosis_sha",
        ),
    )
    print(
        data[data.model.str.endswith("blend") & data.period.isin(score.PERIODS)][
            ["model", "period", *KEYS, "vs_lock_place", "vs_lock_market_pp"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
