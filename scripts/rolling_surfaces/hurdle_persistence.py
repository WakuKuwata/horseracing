"""Third-start conditional offset and separate retention classification."""

from datetime import timedelta
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from . import hurdle_persistence_inputs as inp

OUT, c, t, n, h = inp.OUT, inp.c, inp.t, inp.n, inp.h
DESIGNS = dict(
    inp.DESIGNS,
    legacy=t.BLOCKS["combined"],
    legacy_context=t.BLOCKS["combined"] + inp.CONDITIONS + inp.ALL_CROSS,
)
POPULATIONS = inp.PLAN["populations"]
AUX_BASE = ["first_merit", "second_merit", *inp.GROWTH, *n.H]
AUX = {
    "base": AUX_BASE,
    "add": AUX_BASE + inp.CONDITIONS,
    "full": AUX_BASE + inp.CONDITIONS + inp.ALL_CROSS,
}


def eligible(z, pop):
    valid = z.jump_starts.eq(2)
    if pop == "lower":
        valid &= n.protect.eligible(z)
    return valid


def fit_aux(frame, cols):
    # No outcome from a forecast fold enters scaling, intercept or slopes.
    fit = dict(
        features=cols,
        center=frame[cols].mean().fillna(0).tolist(),
        scale=frame[cols].std(ddof=0).clip(lower=1e-6).fillna(1).tolist(),
    )
    x = n.matrix(frame, fit)
    y = frame.retained.to_numpy(float)
    assert set(y) == {0.0, 1.0}

    def loss(b):
        u = x @ b
        v = np.mean(np.logaddexp(0, u) - y * u) + n.L2 * (b[1:] @ b[1:]) / 2
        grad = x.T @ (expit(u) - y) / len(y)
        grad[1:] += n.L2 * b[1:]
        return v, grad

    opt = minimize(
        loss,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-14},
    )
    assert opt.success and np.max(abs(opt.jac)) < 1e-6
    return dict(**fit, beta=opt.x.tolist())


def forecast(feed, pop, models):
    assert not set(feed) & set(n.EVENTS + ["top3", "retained", "finish_order"])
    active = eligible(feed, pop)
    grew = active & feed.grew.eq(1)
    base = feed[n.H].to_numpy(float)
    results = {}
    for name, fit in models["two"].items():
        mask = grew if name == "improved" else active
        a = np.zeros((len(feed), 4))
        a[mask] = n.matrix(feed.loc[mask], fit)[:, 1:] @ np.array(fit["beta"])
        assert not a[~mask].any()
        p = n.balance(base, a, feed.race_id)
        stable = ~mask.groupby(feed.race_id).transform("any")
        np.testing.assert_array_equal(p[stable], base[stable])
        results[name] = p
    predictions = {
        key: expit(n.matrix(feed.loc[grew], fit) @ np.array(fit["beta"]))
        for key, fit in models["aux"].items()
    }
    return results, predictions


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["code"] == c.file_sha(inp.__file__) and proof["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    assert proof["plan"] == inp.PLAN == c.read(OUT / "plan.json")
    z = pd.read_parquet(OUT / "panel.parquet")
    assert z.target.equals(n.protect.eligible(z))
    stamps = z.race_date.map(h.study.prior._anchor)
    cols = list(
        dict.fromkeys(
            [
                "race_id",
                "jump_starts",
                "idm",
                "grew",
                *sum(DESIGNS.values(), []),
                *AUX["full"],
            ]
        )
    )
    assert not any("odds" in k for k in cols)
    folds, parts, aux = {}, {}, []
    for day in t.hv.DATES:
        if day.year < 2018:
            continue
        start = str(day.replace(year=day.year - 3))
        stop = str(day - timedelta(days=8))
        test = z.loc[stamps.eq(day)].reset_index(drop=True)
        feed = test[cols]
        block = folds[str(day)] = dict(start=start, stop=stop)
        for pop in POPULATIONS:
            learn = z.loc[eligible(z, pop) & z.race_date.between(start, stop)]
            positive = learn.loc[learn.grew.eq(1)]
            assert learn.race_date.max() <= stop < test.race_date.min()
            assert positive.race_date.map(h.study.prior._anchor).nunique() == 6
            models = block[pop] = dict(
                rows=len(learn),
                positive=len(positive),
                wins=int(learn.win.sum()),
                last=learn.race_date.max(),
                two={
                    name: t.fit_two(positive if name == "improved" else learn, keys)
                    for name, keys in DESIGNS.items()
                    if pop == "lower" or not name.startswith("legacy")
                },
                aux={name: fit_aux(positive, keys) for name, keys in AUX.items()},
            )
            results, ret = forecast(feed, pop, models)
            probe, dirty = forecast(feed.assign(**h.PROBE), pop, models)
            target = eligible(feed, pop) & feed.grew.eq(1)
            extra = test.loc[
                target,
                n.K
                + [
                    "retained",
                    "days",
                    "metres",
                    "same_track",
                    "same_rider",
                    "three_rides",
                ],
            ].copy()
            for k, v in ret.items():
                np.testing.assert_array_equal(v, dirty[k])
                extra[k] = v
            aux.append(extra.assign(population=pop))
            frame = test[n.K + n.EVENTS].copy()
            frame[["base_" + k for k in n.EVENTS]] = t.hv.paid(
                test, test[n.H].to_numpy(float)
            )
            for name, pred in results.items():
                np.testing.assert_array_equal(pred, probe[name])
                out = frame.copy()
                out[["new_" + k for k in n.EVENTS]] = t.hv.paid(test, pred)
                parts.setdefault(pop + "_" + name, []).append(out)
        print(day, block["lower"]["rows"], block["all"]["rows"], flush=True)
    assert len(folds) == 18
    ref = c.sealed(c.read(t.OUT / "report.json"), "report_sha")
    assert ref["files"]["combined"] == c.file_sha(t.OUT / "combined.parquet")
    reference = pd.read_parquet(t.OUT / "combined.parquet")
    files = {}
    for name, blocks in parts.items():
        frame = pd.concat(blocks, ignore_index=True)
        common = n.K + n.EVENTS + ["base_" + k for k in n.EVENTS]
        pd.testing.assert_frame_equal(
            frame[common], reference[common], check_exact=True
        )
        if name == "lower_legacy":
            pd.testing.assert_frame_equal(frame, reference, rtol=0, atol=1e-12)
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    pd.concat(aux, ignore_index=True).to_parquet(OUT / "retention.parquet", index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                files=files,
                folds=folds,
                features=cols,
                aux=c.file_sha(OUT / "retention.parquet"),
                odds_invariant=True,
                code=c.file_sha(__file__),
                inputs=c.file_sha(OUT / "inputs.json"),
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
