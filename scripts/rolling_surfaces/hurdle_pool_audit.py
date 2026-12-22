"""Paired uncertainty on leading designs; hold the rank algorithm fixed in a scope check."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_pool_scores as sc
from .hurdle_sustain_robustness import leave_one_out

m, OUT, n, s, c = sc.model, sc.OUT, sc.n, sc.s, sc.c
CHECK = [
    "ranking_full_50",
    "ranking_full_25",
    "combo_all_full_50",
    "young_shared_core_100",
    "adapt_all_shared_core_50",
    "all_multi_core_50",
    "all_shared_class_25",
]


def restricted(z, proof):
    # Post hoc diagnostic: keep ranking, features and field loss, allow only experienced-twice
    # runners to learn a score from their own comparisons; all other offsets stay fixed.
    results = {}
    params = {}
    for day, start, end, learn, test in m.inp.old.folds(z):
        i, j, offset, _ = m.pairs(learn)
        two = m.populations(learn)["two"]
        keep = two[i] | two[j]
        ids = learn.race_id.to_numpy()[i[keep]]
        _, inverse, count = np.unique(ids, return_inverse=True, return_counts=True)
        w = 1 / count[inverse] / len(count)
        spec = proof["folds"][day]["fits"]["full"]["scales"]["two"]
        x = np.zeros((len(learn), len(spec["features"]) + 1))
        x[two] = n.matrix(learn.loc[two], spec)
        fit = m.rankfit(x, (i[keep], j[keep], offset[keep], w))
        params[day] = dict(fit=fit, scaler=spec, races=len(count))

        def predict(feed):
            sel = feed.jump_starts.eq(2).to_numpy()
            adjustment = np.zeros((len(feed), 4))
            adjustment[sel] = n.matrix(feed.loc[sel], spec) @ fit["beta"]
            p = feed[m.inp.RANK].to_numpy()
            alt = n.balance(p, adjustment, feed.race_id)
            small = feed.groupby("race_id").race_id.transform("size").lt(8)
            q = 0.5 * (p + alt)
            q[small, 2] = q[small, 1]
            return q

        feed = test[m.FEED]
        results[day] = predict(feed)
        np.testing.assert_array_equal(results[day], predict(feed.assign(**m.t.h.PROBE)))
    return np.vstack(list(results.values())), params


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = sc.load()
    ev = c.sealed(c.read(OUT / "scores.json"), "evaluation_sha")
    assert (
        ev["code"] == c.file_sha(sc.__file__) and ev["training"] == proof["report_sha"]
    )
    assert all(c.file_sha(OUT / (key + ".csv")) == v for key, v in ev["files"].items())
    metrics = pd.read_csv(OUT / "metrics.csv").set_index(["model", "period"])
    z = pd.read_parquet(OUT / "panel.parquet")
    limited, params = restricted(z, proof)
    base = pd.read_parquet(sc.prev.OUT / "anchor.parquet")
    base_cols = m.inp.BASE
    _, market = s.rs.cohorts_for(base, prices, frozen, True)
    keys = ["control_corrected_" + k for k in n.EVENTS]
    cand = ["candidate_corrected_" + k for k in n.EVENTS]
    group = market[n.K + ["market_group"]]
    restrict = base.copy()
    restrict[m.b.NEW] = limited
    _, restricted_market = s.rs.cohorts_for(restrict, prices, frozen, True)
    pd.testing.assert_frame_equal(group, restricted_market[n.K + ["market_group"]])
    sources = dict(
        incumbent=(base[base_cols], market[keys]),
        anchor=(base[m.b.NEW], market[cand]),
        two_rank=(restrict[m.b.NEW], restricted_market[cand]),
    )
    intervals, records = {}, []
    with np.load(OUT / "predictions.npz") as arrays:
        for name in CHECK:
            z = base.copy()
            z[m.b.NEW] = arrays[name]
            _, q = s.rs.cohorts_for(z, prices, frozen, True)
            pd.testing.assert_frame_equal(group, q[n.K + ["market_group"]])
            for control, (values, marks) in sources.items():
                if control == "two_rank" and name != "ranking_full_50":
                    continue
                a = z.copy()
                a[base_cols] = values.to_numpy()
                y = q.copy()
                y[keys] = marks.to_numpy()
                for period, rows in sc.history.prior.periods(a):
                    if period not in sc.PERIODS:
                        continue
                    v = y[y.race_id.isin(rows.race_id)]
                    delta = s.measures(rows, v)
                    if control != "two_rank":
                        prefix = "delta_" if control == "anchor" else ""
                        src = metrics.loc[(name, period)]
                        np.testing.assert_allclose(
                            [delta[k] for k in sc.KEYS],
                            [src[prefix + k] for k in sc.KEYS],
                            rtol=0,
                            atol=1e-12,
                        )
                    if period not in intervals:
                        intervals[period] = sc.history.samples(rows, v)
                    ex = leave_one_out(rows, v)
                    changed = rows.loc[
                        np.abs(
                            rows[m.b.NEW].to_numpy() - rows[base_cols].to_numpy()
                        ).max(1)
                        > 1e-12,
                        "race_id",
                    ].unique()
                    passes = ex[sc.KEYS].lt(-1e-12).all(axis=1)
                    records.append(
                        dict(
                            model=name,
                            period=period,
                            control=control,
                            **delta,
                            **sc.history.intervals(rows, v, intervals[period]),
                            affected=len(changed),
                            loo_pass=int(passes.sum()),
                            affected_pass=int(passes[ex.race_id.isin(changed)].sum()),
                            **{
                                "loo_" + k: int((ex[k] < -1e-12).sum()) for k in sc.KEYS
                            },
                        )
                    )
    sensitivity = sc.save("sensitivity", records)
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                parent=ev["evaluation_sha"],
                sensitivity=sensitivity,
                exploratory_two_rank=params,
            ),
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    run()
