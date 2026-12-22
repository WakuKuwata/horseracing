"""Exploratory test after independent heads: paid place -> top two -> win."""

from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import hurdle_clock as m
from . import hurdle_clock_scores as score

OUT, n, c, t = m.OUT, m.n, m.c, m.t


def offsets(frame, small):
    win, two, three = frame[n.H].to_numpy(float).T
    return logit(
        np.clip(
            np.column_stack([np.where(small, two, three), two / three, win / two]),
            1e-9,
            1 - 1e-9,
        )
    )


def train(frame, pop, cols):
    sizes, active, _ = m.structure(frame, pop)
    small = np.repeat(sizes < 8, sizes)
    base = offsets(frame, small)
    models = []
    for j, (label, mask) in enumerate(
        [
            ("place", active),
            ("top2", active & ~small & frame.place.eq(1).to_numpy()),
            ("win", active & frame.top2.eq(1).to_numpy()),
        ]
    ):
        sample = frame.loc[mask, cols]
        fit = dict(
            features=cols,
            rows=len(sample),
            center=sample.mean().fillna(0).tolist(),
            scale=sample.std(ddof=0).clip(lower=1e-6).fillna(1).tolist(),
        )
        x = n.matrix(sample, fit)[:, 1:]
        y = frame.loc[mask, label].to_numpy(float)

        # Strictly convex regularized conditional logistic loss.
        def equations(b, x=x, y=y, offset=base[mask, j]):
            p = expit(offset + x @ b)
            grad = x.T @ (p - y) / len(y) + n.L2 * b
            hess = x.T @ ((p * (1 - p))[:, None] * x) / len(y) + n.L2 * np.eye(len(b))
            return grad, hess

        r = root(equations, np.zeros(len(cols)), jac=True, method="lm")
        assert r.success and abs(r.fun).max() < 1e-8, (label, r.message, r.fun)
        models.append(
            dict(**fit, label=label, beta=r.x.tolist(), positive=int(y.sum()))
        )
    return models


def predict(frame, pop, models):
    sizes, active, use = m.structure(frame, pop)
    small = np.repeat(sizes < 8, sizes)
    base = offsets(frame, small)
    first = sizes.cumsum() - sizes
    cap = np.ones(len(frame))
    out = []
    for j, fit in enumerate(models):
        u = base[:, j] + m.design(frame, active, fit) @ fit["beta"]
        total = np.minimum(3 - j, np.where(sizes < 8, 2, 3))
        lo = np.full(len(sizes), -60.0)
        hi = -lo
        for _ in range(60):
            mid = (lo + hi) / 2
            vals = cap * expit(u + np.repeat(mid, sizes))
            left = np.add.reduceat(vals, first) < total
            lo = np.where(left, mid, lo)
            hi = np.where(left, hi, mid)
        if j == 1:
            vals[small] = cap[small]
        cap = vals
        out.append(vals)
    result = np.column_stack(out[::-1])
    off = np.repeat(~use, sizes)
    raw = frame[n.H].to_numpy(float, copy=True)
    raw[small, 2] = raw[small, 1]
    result[off] = raw[off]
    assert (
        (np.diff(result, axis=1) >= -1e-12).all()
        and (result >= 0).all()
        and (result <= 1).all()
    )
    np.testing.assert_allclose(
        np.add.reduceat(result, first, axis=0),
        np.add.reduceat(raw, first, axis=0),
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_array_equal(result[small, 1], result[small, 2])
    return result


@threadpool_limits.wrap(limits=1)
def run():
    src = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert src["sha"] == c.file_sha(OUT / "panel.parquet")
    panel = pd.read_parquet(OUT / "panel.parquet")
    stamps = panel.race_date.map(t.h.study.prior._anchor)
    parts, folds = {}, {}
    for day in t.hv.DATES:
        if day.year < 2018:
            continue
        start = str(day.replace(year=day.year - 3))
        cutoff = str(day - timedelta(days=8))
        learn = panel.loc[panel.race_date.between(start, cutoff)].reset_index(drop=True)
        test = panel.loc[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= cutoff < test.race_date.min()
        fold = folds[str(day)] = dict(start=start, cutoff=cutoff)
        feed = test[["race_id", "jump_starts", "idm", *n.H, *m.inp.DESIGNS["full"]]]
        for pop in m.inp.PLAN["populations"]:
            for key, cols in [
                ("cascade", m.inp.BASE),
                ("cascade_full", m.inp.DESIGNS["full"]),
            ]:
                name = pop + "_" + key
                models = fold[name] = train(learn, pop, cols)
                a = predict(feed, pop, models)
                np.testing.assert_array_equal(
                    a, predict(feed.assign(**t.h.PROBE), pop, models)
                )
                z = test[n.K + n.EVENTS].copy()
                z[["base_" + k for k in n.EVENTS]] = t.hv.paid(
                    test, test[n.H].to_numpy(float)
                )
                z[["new_" + k for k in n.EVENTS]] = a
                parts.setdefault(name, []).append(z)
        print(day, flush=True)
    assert len(folds) == 18
    files = {}
    for name, blocks in parts.items():
        path = OUT / (name + ".parquet")
        pd.concat(blocks, ignore_index=True).to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "conditional-fit.json",
        c.seal(
            dict(
                inputs=src["sha"],
                files=files,
                code=c.file_sha(__file__),
                folds=folds,
                odds_invariant=True,
            ),
            "fit_sha",
        ),
    )
    old = c.sealed(c.read(score.previous.OUT / "evaluation.json"), "evaluation_sha")
    paths = [
        t.OUT / "archive-market.parquet",
        score.prior.market.OUT / "market.parquet",
    ]
    assert old["prices"] == [c.file_sha(path) for path in paths]
    prices = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    rows = []
    for scope, (start, end) in score.prior.SCOPES.items():
        frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
        for name, blocks in parts.items():
            full = pd.concat(blocks, ignore_index=True)
            z = full.loc[
                full.race_date.between(start, end, inclusive="left")
            ].reset_index(drop=True)
            _, records = score.rs.measure(name, z, prices, frozen, True)
            rows.append(pd.DataFrame(records).assign(scope=scope))
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(c.ROOT / "docs/research/hurdle-clock-conditional.csv", index=False)
    print(
        data.query("period=='all'")
        .pivot(index=["model", "scope"], columns="metric", values="delta")
        .to_string()
    )


if __name__ == "__main__":
    run()
