"""Sensitivity of shortlisted proposals and two exploratory scope restrictions."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_promotion_scores as sc
from .hurdle_sustain_robustness import leave_one_out

m, OUT, b, n, s, c = sc.model, sc.OUT, sc.b, sc.n, sc.s, sc.c
CHECK = [
    "ties_second_near",
    "joint_second_near",
    "shrink_either_outside",
    "quality_short_second_near",
    "promo_bias_second_near",
]


def narrow(feed, fifth, ties):
    # Use only the pre-race uplift and the locked decisions of the tie model.
    sizes, _, _ = b.m.structure(feed, "all")
    mask = m.groups(feed)
    target = mask["promo"] & mask["mid"]
    uplift = feed.prior_second.gt(feed.base_second + 1e-12).to_numpy()
    delta = ties[:, 1] - fifth[:, 1]
    results = {}
    for key, selected in [("intersection", target), ("up_only", target & uplift)]:
        transfer = m.redistribute(feed, sizes, selected, delta, "near")
        a = fifth.copy()
        a[:, 1:] += transfer[:, None]
        np.testing.assert_array_equal(a[:, 0], fifth[:, 0])
        np.testing.assert_allclose(a[selected], ties[selected], rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            np.add.reduceat(a - fifth, sizes.cumsum() - sizes, axis=0),
            0,
            rtol=0,
            atol=1e-10,
        )
        assert a.max() <= 1 and a.min() > 0 and (np.diff(a, axis=1) >= -1e-12).all()
        results[key] = a
    return results


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = sc.load()
    ev = c.sealed(c.read(OUT / "scores.json"), "evaluation_sha")
    assert ev["report"] == proof["report_sha"] and ev["code"] == c.file_sha(sc.__file__)
    assert all(
        ev["files"][key] == c.file_sha(OUT / (key + ".csv")) for key in ev["files"]
    )
    scores = pd.read_csv(OUT / "metrics.csv").set_index(["model", "period"])
    ref = pd.read_parquet(OUT / "fifth.parquet")
    card = (
        pd.read_parquet(OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(card[n.K], ref[n.K])
    original = {k: pd.read_parquet(OUT / (k + ".parquet")) for k in CHECK}
    feed = card[m.FEED]
    args = ref[b.NEW].to_numpy(float), original[CHECK[0]][b.NEW].to_numpy(float)
    limited = narrow(feed, *args)
    check = narrow(feed.assign(**m.t.h.PROBE), *args)
    files = {}
    for name, data in limited.items():
        np.testing.assert_array_equal(data, check[name])
        frame = ref.copy()
        frame[b.NEW] = data
        original[name] = frame
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    _, reference_market = s.rs.cohorts_for(ref, prices, frozen, True)
    marks = (
        ref[n.K]
        .merge(
            reference_market[n.K + ["market_group"]],
            on=n.K,
            how="left",
            validate="one_to_one",
        )
        .market_group.fillna("absent")
        .to_numpy()
    )
    sub = sc.subgroup(card)
    names = ["incumbent", "fifth", *limited]
    prob = np.stack([ref[m.inp.BASE].to_numpy(float), args[0], *limited.values()])
    records, focus = [], []
    for period, a in sc.prev.old.prior.periods(ref):
        if period in sc.prev.PERIODS:
            idx = a.index.to_numpy()
            focus.extend(
                sc.focus_rows(
                    names,
                    period,
                    sub,
                    idx,
                    prob[:, idx],
                    a[n.EVENTS].to_numpy(float),
                    marks[idx],
                )
            )
    draws = {}
    for name, z in original.items():
        _, market = s.rs.cohorts_for(z, prices, frozen, True)
        pd.testing.assert_frame_equal(
            market[n.K + ["market_group"]], reference_market[n.K + ["market_group"]]
        )
        alt = z.copy()
        alt[m.inp.BASE] = ref[b.NEW].to_numpy()
        other = market.copy()
        for k in n.EVENTS:
            other["control_corrected_" + k] = reference_market[
                "candidate_corrected_" + k
            ]
        for period, a in sc.prev.old.prior.periods(z):
            if period not in sc.prev.PERIODS:
                continue
            g = market[market.race_id.isin(a.race_id)]
            if period not in draws:
                draws[period] = sc.prev.old.samples(a, g)
            for control, v, w in [
                ("incumbent", a, g),
                ("fifth", alt.loc[a.index], other.loc[g.index]),
            ]:
                loss = s.measures(v, w)
                if name in CHECK:
                    src = scores.loc[(name, period)]
                    prefix = "" if control == "incumbent" else "delta_"
                    np.testing.assert_allclose(
                        [loss[k] for k in sc.KEYS],
                        [src[prefix + k] for k in sc.KEYS],
                        rtol=0,
                        atol=1e-12,
                    )
                ex = leave_one_out(v, w)
                cols = sc.KEYS[1:] if control == "fifth" else sc.KEYS
                records.append(
                    dict(
                        model=name,
                        period=period,
                        control=control,
                        **loss,
                        **sc.prev.old.intervals(v, w, draws[period]),
                        loo_pass=int((ex[cols] < -1e-12).all(axis=1).sum()),
                        **{"loo_" + k: int(ex[k].lt(-1e-12).sum()) for k in cols},
                    )
                )
    files["sensitivity"] = sc.save("sensitivity", records)
    files["restricted"] = sc.save("restricted", focus)
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                evaluation=ev["evaluation_sha"],
                files=files,
                exploratory=list(limited),
            ),
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    run()
