"""Field-constrained learning of paid place, with win and top two immutable."""

from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from . import hurdle_third_inputs as inp

OUT, c, n, t, m, tr = inp.OUT, inp.c, inp.n, inp.t, inp.m, inp.tr


class Third:
    """One unit of third-place probability, bounded above by each 1 - P(top2)."""

    def __init__(self, prior, sizes):
        self.first = sizes.cumsum() - sizes
        self.idx = np.repeat(np.arange(len(sizes)), sizes)
        self.cap = 1 - prior[:, 1]
        self.extra = prior[:, 2] - prior[:, 1]
        assert (self.cap > self.extra).all() and (self.extra > 0).all()
        self.total = self.sum(self.extra)
        np.testing.assert_allclose(self.total, 1, atol=1e-10, rtol=0)
        self.offset = logit(self.extra / self.cap)

    def sum(self, x):
        return np.add.reduceat(x, self.first)

    def project(self, delta):
        u = self.offset + delta
        shift = np.zeros(len(self.first))
        for _ in range(15):
            q = expit(u + shift[self.idx])
            p = self.cap * q
            err = self.sum(p) - self.total
            if abs(err).max() < 2e-13:
                return p, p * (1 - q)
            shift -= np.clip(err / np.maximum(self.sum(p * (1 - q)), 1e-12), -3, 3)
        lo = -np.maximum.reduceat(delta, self.first) - 1
        hi = -np.minimum.reduceat(delta, self.first) + 1
        for _ in range(52):
            mid = (lo + hi) / 2
            q = expit(u + mid[self.idx])
            p = self.cap * q
            left = self.sum(p) < self.total
            lo = np.where(left, mid, lo)
            hi = np.where(left, hi, mid)
        assert abs(self.sum(p) - self.total).max() < 1e-11
        return p, p * (1 - q)

    def fit(self, x, truth, objective):
        top2, place = truth.T
        third = place - top2
        np.testing.assert_array_equal(self.sum(third), 1)
        penalty = 0.012 if objective == "brier" else 0.12

        def loss(beta):
            p, slope = self.project(x @ beta)
            if objective == "brier":
                error = 1 - self.cap + p - place
                value = error @ error
                grad = 2 * error
            else:
                value = -third @ np.log(p)
                grad = -third / p
            center = self.sum(slope * grad) / self.sum(slope)
            gradient = x.T @ (slope * (grad - center[self.idx]))
            return value / len(self.first) + penalty * (
                beta @ beta
            ) / 2, gradient / len(self.first) + penalty * beta

        v = np.linspace(-0.05, 0.05, x.shape[1])
        d = np.linspace(0.1, 0.7, x.shape[1])
        fd = (loss(v + d * 1e-5)[0] - loss(v - d * 1e-5)[0]) / 2e-5
        assert abs(fd - loss(v)[1] @ d) < 1e-7
        fit = minimize(
            loss,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-9, "ftol": 1e-14, "maxls": 60},
        )
        assert fit.success and np.max(abs(fit.jac)) < 1e-6, (fit.message, fit.jac)
        return dict(
            beta=fit.x.tolist(), penalty=penalty, gradient=float(np.max(abs(fit.jac)))
        )


def design(z, method, params=None):
    sizes, a, _ = m.structure(z, "all")
    active = a & np.repeat(sizes >= 8, sizes)
    if method == "fast_only":
        active &= z.speed_recent.gt(0).to_numpy()
    if method == "maiden":
        active &= z.op.eq(0).to_numpy()
    use = np.logical_or.reduceat(active, sizes.cumsum() - sizes)
    fields = np.repeat(use, sizes)
    cols = inp.DESIGNS[method]
    blocks = []
    info = []
    for j in range(3 if method == "split" else 1):
        selected = active & z.band.eq(j).to_numpy() if method == "split" else active
        fit = tr.spec(z.loc[selected], cols) if params is None else params[j]
        block = np.zeros((len(z), 1 + len(cols)))
        block[selected] = n.matrix(z.loc[selected], fit)
        blocks.append(block)
        info.append(fit)
    return np.column_stack(blocks)[fields], sizes[use], fields, info


def train(z):
    truth = z[["top2", "place"]].to_numpy(float)
    fits = {}
    for method in inp.DESIGNS:
        x, sizes, fields, scaler = design(z, method)
        for lock in inp.LOCKS:
            prior = z.loc[fields, [lock + str(j) for j in range(3)]].to_numpy(float)
            head = Third(prior, sizes)
            for objective in ["brier", "third"]:
                fit = head.fit(x, truth[fields], objective)
                fits["_".join([lock, objective, method])] = dict(
                    **fit,
                    lock=lock,
                    method=method,
                    scaler=scaler,
                    races=len(sizes),
                    objective=objective,
                )
    return fits


def predict(z, fits):
    assert not set(z) & set(n.EVENTS + ["top3", "finish_order"])
    sizes, active, use = m.structure(z, "all")
    small = np.repeat(sizes < 8, sizes)
    off = ~np.repeat(use, sizes) | small
    first = sizes.cumsum() - sizes
    result = {}
    for lock in inp.LOCKS:
        prior = z[[lock + str(j) for j in range(3)]].to_numpy(float)
        result[lock] = prior
        control = prior.copy()
        control[~off, 2] = prior[~off, 1] + (z.p3 - z.p2).to_numpy(float)[~off]
        assert control.max() <= 1
        result[lock + "_restore"] = control
    cache = {}
    for name, fit in fits.items():
        lock, method = fit["lock"], fit["method"]
        prior = result[lock]
        if (lock, method) not in cache:
            x, length, fields, _ = design(z, method, fit["scaler"])
            cache[lock, method] = (x, fields, Third(prior[fields], length))
        x, fields, head = cache[lock, method]
        extra, _ = head.project(x @ fit["beta"])
        a = prior.copy()
        a[fields, 2] = prior[fields, 1] + extra
        result[name] = a
    for name, a in result.items():
        prior = result[name.split("_")[0]]
        np.testing.assert_array_equal(a[:, :2], prior[:, :2])
        np.testing.assert_array_equal(a[off], prior[off])
        assert (np.diff(a, axis=1) >= -1e-12).all() and a.min() > 0 and a.max() <= 1
        np.testing.assert_allclose(
            np.add.reduceat(a - prior, first, axis=0), 0, atol=1e-10, rtol=0
        )
    return result


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["plan"] == inp.PLAN == c.read(OUT / "plan.json")
    assert proof["sha"] == c.file_sha(OUT / "panel.parquet") and proof[
        "code"
    ] == c.file_sha(inp.__file__)
    z = pd.read_parquet(OUT / "panel.parquet")
    stamps = z.race_date.map(t.h.study.prior._anchor)
    cols = list(
        dict.fromkeys(
            [
                "race_id",
                "idm",
                "jump_starts",
                "band",
                "op",
                "p2",
                "p3",
                *[k + str(j) for k in inp.LOCKS for j in range(3)],
                *sum(inp.DESIGNS.values(), []),
            ]
        )
    )
    assert not any("odds" in k for k in cols)
    folds, parts = {}, {}
    for day in [date(y, mo, 1) for y in range(2018, 2027) for mo in (1, 7)]:
        start = str(day.replace(year=day.year - 3))
        end = str(day - timedelta(days=8))
        learn = z[z.race_date.between(start, end)].reset_index(drop=True)
        test = z[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= end < test.race_date.min()
        fits = train(learn)
        folds[str(day)] = dict(
            start=start, cutoff=end, last=learn.race_date.max(), models=fits
        )
        feed = test[cols]
        answers = predict(feed, fits)
        probe = predict(feed.assign(**t.h.PROBE), fits)
        block = test[n.K + n.EVENTS].copy()
        block[["base_" + k for k in n.EVENTS]] = t.hv.paid(
            test, test[n.H].to_numpy(float)
        )
        for name, a in answers.items():
            np.testing.assert_array_equal(a, probe[name])
            part = block.copy()
            part[["new_" + k for k in n.EVENTS]] = a
            parts.setdefault(name, []).append(part)
        print(day, flush=True)
    files = {}
    for name, blocks in parts.items():
        path = OUT / (name + ".parquet")
        frame = pd.concat(blocks, ignore_index=True)
        if name in inp.LOCKS:
            pd.testing.assert_frame_equal(
                frame,
                pd.read_parquet(inp.prev.OUT / (name + ".parquet")),
                check_dtype=False,
                check_exact=True,
            )
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                inputs=c.file_sha(OUT / "inputs.json"),
                code=c.file_sha(__file__),
                features=cols,
                folds=folds,
                files=files,
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
