"""Learn shared, transfer, promotion, multiclass and pairwise jump residuals."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from threadpoolctl import threadpool_limits
from . import hurdle_pool_inputs as inp

OUT, b, c, n, t = inp.OUT, inp.b, inp.c, inp.n, inp.t
FEED = ["race_id", "jump_starts", *inp.RANK, *inp.SETS["full"]]
WEIGHTS = np.array([[1.0, 0.8, 0.65, 0.0]])
BASIS = {"shared": WEIGHTS, "multi": np.eye(4)[:3]}
MIX = [0.25, 0.5, 1.0]


def optimize(loss, start):
    v = np.linspace(-0.18, 0.21, len(start))
    trial = start + 0.2 * v
    deriv = (loss(trial + v * 1e-5)[0] - loss(trial - v * 1e-5)[0]) / 2e-5
    assert abs(deriv - loss(trial)[1] @ v) < 1e-7
    result = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-8, ftol=1e-14, maxls=60),
    )
    grad = float(abs(result.jac).max())
    assert result.success and grad < 1e-6, (result.message, grad)
    return result.x, grad


def fit(z, x, kind, parent=None):
    basis = BASIS[kind]
    shape = (x.shape[1], len(basis))
    center = (
        np.zeros(np.prod(shape))
        if parent is None
        else np.asarray(parent["coef"]).ravel()
    )
    penalty = 0.12 if parent is None else 0.24
    logp = np.log(n.mass(z[inp.RANK].to_numpy(float)))
    y = n.mass(z[inp.LABEL].to_numpy(float))
    assert (y >= 0).all() and (y.sum(1) == 1).all()

    def loss(theta):
        logits = logp + x @ theta.reshape(shape) @ basis
        diff = theta - center
        val = (logsumexp(logits, axis=1) - (y * logits).sum(1)).mean()
        grad = x.T @ (softmax(logits, axis=1) - y) @ basis.T / len(x)
        return val + 0.5 * penalty * (diff @ diff), grad.ravel() + penalty * diff

    coef, grad = optimize(loss, center)
    theta = coef.reshape(shape)
    return dict(
        rows=len(z),
        coef=theta.tolist(),
        beta=(theta @ basis).tolist(),
        gradient=grad,
        penalty=penalty,
    )


def pairs(z):
    # One ordered pair for each known comparison. Never invent order within fourth or worse.
    sizes, _, _ = b.m.structure(z, "all")
    cls = n.mass(z[inp.LABEL].to_numpy(float)).argmax(1)
    first = sizes.cumsum() - sizes
    winners = np.column_stack([np.flatnonzero(cls == j) for j in range(3)])
    np.testing.assert_array_equal(
        z.race_id.to_numpy()[winners],
        np.repeat(z.race_id.to_numpy()[first, None], 3, axis=1),
    )
    i = np.repeat(winners, sizes, axis=0).ravel()
    j = np.repeat(np.arange(len(z)), 3)
    sel = cls[i] < cls[j]
    i, j = i[sel], j[sel]
    # Comparable probability under independent rank marginals, conditional on unequal bins.
    p = n.mass(z[inp.RANK].to_numpy(float))
    below = 1 - p.cumsum(1)

    def prob(left, right):
        return (p[left, :3] * below[right, :3]).sum(1)

    offset = np.log(prob(i, j) / prob(j, i))
    weights = 1 / np.repeat(3 * sizes - 6, 3 * sizes - 6) / len(sizes)
    assert np.isclose(weights.sum(), 1) and len(weights) == len(i)
    return i, j, offset, weights


def rankfit(x, pair):
    i, j, offset, weights = pair
    dx = x[i] - x[j]

    def loss(theta):
        a = offset + dx @ theta
        value = weights @ np.logaddexp(0, -a) + 0.06 * (theta @ theta)
        return value, 0.12 * theta - dx.T @ (weights * expit(-a))

    theta, grad = optimize(loss, np.zeros(x.shape[1]))
    return dict(
        rows=len(x),
        pairs=len(i),
        beta=(theta[:, None] * WEIGHTS).tolist(),
        gradient=grad,
        penalty=0.12,
    )


def populations(z):
    two = z.jump_starts.eq(2).to_numpy()
    return {
        "two": two,
        "young": z.jump_starts.between(1, 3).to_numpy(),
        "all": np.ones(len(z), bool),
        "other": ~two,
        "promotion": z.promoted.eq(1).to_numpy(),
    }


def train(z):
    pop = populations(z)
    pair = pairs(z)
    bundle = {}
    for name, cols in inp.SETS.items():
        scales, models = {}, {}
        for group, mask in pop.items():
            frame = z[mask]
            # Drop constant training columns, including the missing experience-2 indicator in the disjoint control.
            use = [k for k in cols if frame[k].std(ddof=0) > 1e-6]
            spec = b.tr.spec(frame, use)
            scales[group] = spec
            x = n.matrix(frame, spec)
            for kind in BASIS:
                pre = fit(frame, x, kind)
                models[group + "_" + kind] = dict(**pre, scale=group)
                if group in ("all", "other"):
                    focus = z[pop["two"]]
                    adapt = fit(focus, n.matrix(focus, spec), kind, pre)
                    models["adapt_" + group + "_" + kind] = dict(**adapt, scale=group)
            if group == "all":
                models["ranking"] = dict(**rankfit(x, pair), scale="all")
        bundle[name] = dict(scales=scales, models=models)
    return bundle


def predict(z, bundle):
    assert not set(z) & set(inp.LABEL + ["place"])
    sizes, _, _ = b.m.structure(z, "all")
    first = sizes.cumsum() - sizes
    small = np.repeat(sizes < 8, sizes)
    p = z[inp.RANK].to_numpy(float)
    base = p.copy()
    base[small, 2] = base[small, 1]
    two = z.jump_starts.eq(2).to_numpy()
    promo = two & z.promoted.eq(1).to_numpy()
    result = {"anchor": base}
    for name, item in bundle.items():
        signals = {}
        for key, fit in item["models"].items():
            if key.startswith("other_"):
                continue
            target = promo if key.startswith("promotion_") else two
            x = n.matrix(z.loc[target], item["scales"][fit["scale"]])
            signals[key] = np.zeros((len(z), 4))
            signals[key][target] = x @ fit["beta"]
        for group in ["young", "all", "adapt_all"]:
            signals["combo_" + group] = (
                signals["ranking"] + signals[group + "_multi"]
            ) / 2
        for key, signal in signals.items():
            active = promo if key.startswith("promotion_") else two
            off = ~np.repeat(np.logical_or.reduceat(active, first), sizes)
            raw = n.balance(p, signal, z.race_id)
            raw[small, 2] = raw[small, 1]
            np.testing.assert_array_equal(raw[off], base[off])
            assert raw.min() > 0 and raw.max() < 1 and (np.diff(raw, axis=1) >= 0).all()
            np.testing.assert_allclose(
                np.add.reduceat(raw - base, first, axis=0), 0, atol=1e-10, rtol=0
            )
            for weight in MIX:
                pred = base + weight * (raw - base)
                np.testing.assert_array_equal(pred[small, 2], pred[small, 1])
                result[f"{key}_{name}_{int(weight * 100)}"] = pred
    return result


@threadpool_limits.wrap(limits=1)
def run():
    meta = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert meta["plan"] == inp.PLAN == c.read(OUT / "plan.json")
    assert meta["code"] == c.file_sha(inp.__file__) and meta["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    assert not any("odds" in k for k in FEED)
    z = pd.read_parquet(OUT / "panel.parquet")
    folds, parts = {}, {}
    for day, start, end, learn, test in inp.old.folds(z):
        info = train(learn)
        feed = test[FEED].reset_index(drop=True)
        results = predict(feed, info)
        probe = predict(feed.assign(**t.h.PROBE), info)
        folds[day] = dict(
            start=start,
            cutoff=end,
            last=learn.race_date.max(),
            races=learn.race_id.nunique(),
            fits=info,
        )
        for key, a in results.items():
            np.testing.assert_array_equal(a, probe[key])
            parts.setdefault(key, []).append(a)
        print(day, len(results), flush=True)
    path = OUT / "predictions.npz"
    arrays = {k: np.vstack(v) for k, v in parts.items()}
    np.testing.assert_array_equal(
        arrays["anchor"], z.loc[z.race_date.ge("2018"), inp.REF].to_numpy()
    )
    np.savez(path, **arrays)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                inputs=meta["input_sha"],
                folds=folds,
                features=FEED,
                sha=c.file_sha(path),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
