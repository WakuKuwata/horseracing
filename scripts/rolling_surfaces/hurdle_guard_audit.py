"""Test day and race sensitivity and account for shifts on protected and other runners."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_guard_scores as sc
from .hurdle_sustain_robustness import leave_one_out

OUT, s, n, c, b = sc.OUT, sc.s, sc.n, sc.c, sc.b
CHECK = [
    "restore_peers",
    "restore_field",
    "restore_before",
    "class_both_100",
    "class_both_100_peers",
    "class_both_50",
    "class_both_50_peers",
    "class_open_100_peers",
    "experience_2_brier_half",
    "separate_all_50",
    "young_class_25",
]


def split(name, period, x, groups):
    idx = x.index
    targets = groups["protected"][idx]
    label = np.select(
        [targets, groups["peers"][idx], groups["others"][idx], groups["two"][idx]],
        ["protected", "peers", "others", "two_outside"],
        default="other_outside",
    )
    a = x[["race_id"]].assign(
        group=label,
        outcome=np.select(
            [x.win.eq(1), x.top2.eq(1), x.place.eq(1)],
            ["win", "second", "paid_third"],
            default="outside",
        ),
    )
    selected = np.zeros(len(x), bool)
    for k in n.EVENTS:
        prior = x["base_" + k]
        new = x["new_" + k]
        a["shift_" + k] = new - prior
        selected |= (new - prior).abs().gt(1e-12).to_numpy()
        if k == "win":
            a[k] = np.where(x.win, np.log(prior / new), 0.0) / x.win.sum()
        else:
            a[k] = (new - prior) * (new + prior - 2 * x[k].astype(float)) / len(x)
    cols = n.EVENTS + ["shift_" + k for k in n.EVENTS]
    rows = a[selected].groupby(["group", "outcome"])
    summary = rows[cols].sum()
    summary["rows"] = rows.size()
    return summary.reset_index().assign(period=period, model=name)


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = sc.load()
    ev = c.sealed(c.read(OUT / "scores.json"), "evaluation_sha")
    assert ev["report"] == proof["report_sha"] and ev["code"] == c.file_sha(sc.__file__)
    assert all(c.file_sha(OUT / (k + ".csv")) == sha for k, sha in ev["files"].items())
    metrics = pd.read_csv(OUT / "metrics.csv").set_index(["model", "period"])
    z = sc.panel()
    groups = sc.subsets(z)
    ref = pd.read_parquet(sc.podium.OUT / "anchor.parquet")
    with np.load(OUT / "predictions.npz") as data:
        arrays = {name: data[name] for name in ["locked", *CHECK]}
    ref[b.NEW] = arrays["locked"]
    _, market = s.rs.cohorts_for(ref, prices, frozen, True)
    draws, rows, effects = {}, [], []
    for name in CHECK:
        frame = ref.copy()
        frame[b.NEW] = arrays[name]
        _, q = s.rs.cohorts_for(frame, prices, frozen, True)
        pd.testing.assert_frame_equal(
            market[n.K + ["market_group"]], q[n.K + ["market_group"]]
        )
        paired = frame.copy()
        paired[sc.model.inp.BASE] = arrays["locked"]
        marked = q.copy()
        for k in n.EVENTS:
            marked["control_corrected_" + k] = market["candidate_corrected_" + k]
        for period, x in sc.periods(frame):
            if period not in sc.PERIODS:
                continue
            y = q[q.race_id.isin(x.race_id)]
            if period not in draws:
                draws[period] = sc.history.samples(x, y)
            src = metrics.loc[(name, period)]
            for control, v, w in [
                ("incumbent", x, y),
                ("locked", paired.loc[x.index], marked.loc[y.index]),
            ]:
                delta = s.measures(v, w)
                prefix = "delta_" if control == "locked" else ""
                np.testing.assert_allclose(
                    [delta[k] for k in sc.KEYS],
                    [src[prefix + k] for k in sc.KEYS],
                    atol=1e-12,
                    rtol=0,
                )
                if control == "locked":
                    impact = split(name, period, v, groups)
                    np.testing.assert_allclose(
                        impact[n.EVENTS].sum(),
                        [delta[k] for k in n.EVENTS],
                        atol=1e-12,
                        rtol=0,
                    )
                    effects.append(impact)
                ex = leave_one_out(v, w)
                changed = v.loc[
                    np.max(
                        abs(v[b.NEW].to_numpy() - v[sc.model.inp.BASE].to_numpy()),
                        axis=1,
                    )
                    > 1e-12,
                    "race_id",
                ].unique()
                passed = ex[sc.KEYS].lt(-1e-12).all(axis=1)
                rows.append(
                    dict(
                        model=name,
                        period=period,
                        control=control,
                        **delta,
                        **sc.history.intervals(v, w, draws[period]),
                        affected=len(changed),
                        loo_pass=passed.sum(),
                        affected_pass=passed[ex.race_id.isin(changed)].sum(),
                        **{"loo_" + k: ex[k].lt(-1e-12).sum() for k in sc.KEYS},
                    )
                )
    files = dict(
        sensitivity=sc.save("sensitivity", rows),
        outcomes=sc.save("outcomes", pd.concat(effects, ignore_index=True)),
    )
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                code=c.file_sha(__file__), evaluation=ev["evaluation_sha"], files=files
            ),
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    run()
