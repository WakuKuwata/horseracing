"""An exact distribution over ordered triples of distinct runners in each field."""

import itertools
import numpy as np
from scipy.special import logsumexp
from . import hurdle_gate as gate

n, pool, h = gate.n, gate.pool, gate.h


class Podium:
    def __init__(self, race):
        self.sizes = race.groupby(race, sort=False).size().to_numpy()
        self.first = self.sizes.cumsum() - self.sizes
        self.index = np.repeat(np.arange(len(self.sizes)), self.sizes)
        assert min(self.sizes) >= 3
        np.testing.assert_array_equal(
            race.to_numpy(), race.to_numpy()[self.first][self.index]
        )

    def sum(self, x):
        return np.add.reduceat(x, self.first, axis=0)

    def marginal(self, logits):
        # For runner i in slot 1, sum slots 2 and 3 excluding i, then
        # subtract all equal-runner combinations. Rotate to compute all slots.
        w = np.exp(logits)
        left = self.sum(w)[self.index] - w
        cross = w * np.roll(w, 1, axis=1)
        pairs = left * np.roll(left, 1, axis=1) - (self.sum(cross)[self.index] - cross)
        numer = w * np.roll(pairs, 1, axis=1)
        z = self.sum(numer[:, 0])
        assert numer.min() > 0
        return np.log(z), numer / z[self.index, None]

    def anchor(self, base):
        # Iterative proportional fitting, one categorical position at a time.
        target = n.mass(base)[:, :3]
        assert target.min() > 0
        np.testing.assert_allclose(self.sum(target), 1.0, atol=1e-10, rtol=0)
        raw = np.log(target)
        for cycle in range(500):
            for j in range(3):
                _, p = self.marginal(raw)
                raw[:, j] += np.log(target[:, j] / p[:, j])
            _, p = self.marginal(raw)
            if abs(p - target).max() < 1e-11:
                return raw
        raise AssertionError(abs(p - target).max())

    def validate(self, logits):
        logz, p = self.marginal(logits)
        for start, size in zip(self.first, self.sizes, strict=True):
            ids = np.array(list(itertools.permutations(range(start, start + size), 3)))
            v = logits[ids, np.arange(3)].sum(1)
            den = logsumexp(v)
            np.testing.assert_allclose(logz[self.index[start]], den, atol=1e-11, rtol=0)
            for j in range(3):
                expected = np.bincount(ids[:, j] - start, weights=np.exp(v - den))
                np.testing.assert_allclose(
                    p[start : start + size, j], expected, atol=1e-11, rtol=0
                )

    def fit(self, x, offset, y, basis, penalty):
        shape = (x.shape[1], len(basis))
        target = n.mass(y)[:, :3]
        np.testing.assert_array_equal(self.sum(target), 1.0)

        def loss(theta):
            scores = offset + x @ theta.reshape(shape) @ basis
            den, probs = self.marginal(scores)
            value = (den.sum() - (target * scores).sum()) / len(den)
            grad = (x.T @ (probs - target) @ basis.T) / len(den)
            return value + 0.5 * penalty * (
                theta @ theta
            ), grad.ravel() + penalty * theta

        theta, grad = pool.optimize(loss, np.zeros(np.prod(shape)))
        return dict(
            beta=(theta.reshape(shape) @ basis).tolist(),
            gradient=grad,
            penalty=penalty,
            races=len(self.first),
        )
