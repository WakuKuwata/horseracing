"""Compare incumbent, two frozen references and all place-only fits on identical rows."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_third as h
from . import hurdle_sustain_scores as prior

s, KEYS, OUT, c, n = prior.s, prior.KEYS, h.OUT, h.c, h.n
PERIODS = ["all", *s.SCOPES, "2022-25", "2024-25", "through_h1", "latest_year"]


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (s.DOCS / ("hurdle-third-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def samples(z, market):
    # Common random draws across models and paired controls. Use market days for calibration.
    def counts(frame):
        ids, days = pd.factorize(frame.race_date, sort=True)
        rng = np.random.default_rng(20261221)
        weights = rng.multinomial(
            len(days), np.full(len(days), 1 / len(days)), size=3000
        ).astype(float)
        return ids, weights

    i, w = counts(z)
    j, v = counts(market)
    return i, w, j, v


def intervals(z, market, draws):
    i, w, j, v = draws

    def avg(weight, index, val):
        return (weight @ np.bincount(index, weights=val, minlength=weight.shape[1])) / (
            weight @ np.bincount(index, minlength=weight.shape[1])
        )

    result = {}
    for k in KEYS[:3]:
        if k == "win":
            sel = z.win.eq(1).to_numpy()
            diff = avg(w, i[sel], np.log(z.base_win[sel] / z.new_win[sel]))
        else:
            diff = avg(w, i, (z["new_" + k] - z[k]) ** 2 - (z["base_" + k] - z[k]) ** 2)
        result[k + "_low"], result[k + "_high"] = np.quantile(diff, [0.025, 0.975])
    changes = []
    for label in ["model_higher", "model_lower"]:
        sel = market.market_group.eq(label).to_numpy()
        for k in KEYS[:3]:
            y = market[k][sel]
            a = avg(v, j[sel], market["candidate_corrected_" + k][sel] - y)
            b = avg(v, j[sel], market["control_corrected_" + k][sel] - y)
            changes.append(abs(a) - abs(b))
    result["market_pp_low"], result["market_pp_high"] = np.nanquantile(
        np.mean(changes, axis=0) * 100, [0.025, 0.975]
    )
    return result


def prepare():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(h.__file__) and proof["odds_invariant"]
    assert proof["inputs"] == c.file_sha(OUT / "inputs.json")
    src = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert src["plan"] == h.inp.PLAN == c.read(OUT / "plan.json") and src[
        "sha"
    ] == c.file_sha(OUT / "panel.parquet")
    assert all(
        c.file_sha(OUT / (k + ".parquet")) == sha for k, sha in proof["files"].items()
    )
    _, prices, frozen = s.load()
    return proof, prices, frozen


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = prepare()
    groups, records = [], []
    refs = {k: pd.read_parquet(OUT / (k + ".parquet")) for k in h.inp.LOCKS}
    draws = {}
    common = n.K + n.EVENTS + ["base_" + k for k in n.EVENTS] + ["new_win", "new_top2"]
    for name in proof["files"]:
        lock = name.split("_")[0]
        ref = refs[lock]
        z = pd.read_parquet(OUT / (name + ".parquet"))
        pd.testing.assert_frame_equal(z[common], ref[common], check_exact=True)
        _, market = s.rs.cohorts_for(z, prices, frozen, True)
        market = market.merge(
            ref[n.K + ["new_place"]], on=n.K, how="left", validate="one_to_one"
        )
        for period, a in prior.periods(z):
            g = market[market.race_id.isin(a.race_id)]
            b = ref.loc[a.index]
            row = dict(model=name, lock=lock, period=period, **s.measures(a, g))
            if period in PERIODS:
                if period not in draws:
                    draws[period] = samples(a, g)
                row.update(intervals(a, g, draws[period]))
                linked = a.assign(
                    base_win=b.new_win, base_top2=b.new_top2, base_place=b.new_place
                )
                marked = g.copy()
                for k in n.EVENTS:
                    marked["control_corrected_" + k] = (
                        g["new_place"]
                        if k == "place"
                        else g["candidate_corrected_" + k]
                    )
                change = intervals(linked, marked, draws[period])
                row.update(
                    {
                        "vs_lock_" + key: v
                        for key, v in change.items()
                        if key.startswith(("place", "market"))
                    }
                )
                for label in ["model_higher", "model_lower"]:
                    q = g[g.market_group.eq(label)]
                    for k in n.EVENTS:
                        p = q["control_corrected_" + k].mean()
                        v = q["candidate_corrected_" + k].mean()
                        old = q.new_place.mean() if k == "place" else v
                        y = q[k].mean()
                        groups.append(
                            dict(
                                model=name,
                                period=period,
                                group=label,
                                metric=k,
                                rows=len(q),
                                actual=y,
                                base=p,
                                reference=old,
                                new=v,
                                delta_pp=(abs(v - y) - abs(p - y)) * 100,
                                vs_lock_pp=(abs(v - y) - abs(old - y)) * 100,
                            )
                        )
            records.append(row)
        print(name, flush=True)
    d = pd.DataFrame(records)
    for lock in h.inp.LOCKS:
        old = d[d.model.eq(lock)].set_index("period")
        mask = d.lock.eq(lock)
        for k in KEYS:
            d.loc[mask, "vs_lock_" + k] = d.loc[mask, k] - d.loc[mask, "period"].map(
                old[k]
            )
    assert (d[["vs_lock_win", "vs_lock_top2"]] == 0).all().all()
    d["incumbent_pass"] = d[KEYS].lt(-1e-12).all(axis=1)
    d["lock_pass"] = d[["vs_lock_place", "vs_lock_market_pp"]].lt(-1e-12).all(axis=1)
    decision = d.pivot(index="model", columns="period", values="incumbent_pass")[
        PERIODS
    ]
    locks = d.pivot(index="model", columns="period", values="lock_pass")[PERIODS]
    decision["eligible"] = decision[list(s.SCOPES)].all(axis=1) & locks[
        list(s.SCOPES)
    ].all(axis=1)
    decision = decision.join(locks.add_prefix("beats_lock_")).join(
        d[d.period.eq("2022-25")].set_index("model")[
            KEYS + ["vs_lock_place", "vs_lock_market_pp"]
        ]
    )
    summary = pd.DataFrame(groups)
    err = summary.groupby(["model", "period"]).delta_pp.mean()
    v = d.set_index(["model", "period"]).loc[err.index]
    np.testing.assert_allclose(err, v.market_pp, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        summary.groupby(["model", "period"]).vs_lock_pp.mean(),
        v.vs_lock_market_pp,
        atol=1e-12,
        rtol=0,
    )
    files = {
        key: save(key, df)
        for key, df in dict(
            metrics=d, decisions=decision.reset_index(), market=summary
        ).items()
    }
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                files=files,
                training=proof["report_sha"],
                code=c.file_sha(__file__),
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
