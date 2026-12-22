"""Exact marginalisation of the two independently learned conditional stages."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from .dirt_direct import c, K, OUT, EVENTS, cols, prior


def marginal(z, incumbent):
    p = incumbent.copy()
    assert np.all(z.groupby("race_id").horse_id.transform("size") == z.field_size)
    logits = z[["logit2", "logit3"]].to_numpy(float)
    for idx in z.groupby("race_id", sort=False).indices.values():
        n = len(idx)
        if n < 8:
            continue
        a = p[idx, 0]
        b, d = softmax(logits[idx], axis=0).T
        # P(i first, j second), excluding the winner from the second-stage risk set.
        pair = a[:, None] * b[None, :] / (1 - b[:, None])
        np.fill_diagonal(pair, 0.0)
        second = pair.sum(0)
        # P(k third) sums over all pairs (i,j) that do not contain k.
        denominator = 1 - d[:, None] - d[None, :]
        np.fill_diagonal(denominator, 1.0)
        exposure = pair / denominator
        third = d * (exposure.sum() - exposure.sum(0) - exposure.sum(1))
        if not idx[0] % 100:
            literal = exposure[:, :, None] * d[None, None, :]
            pos = np.arange(n)
            literal[pos, :, pos] = 0
            literal[:, pos, pos] = 0
            np.testing.assert_allclose(third, literal.sum((0, 1)), rtol=0, atol=1e-13)
        p[idx, 1] = a + second
        p[idx, 2] = a + second + third
    return p


def check(z, v, lock=True):
    base = z[cols("v32")].to_numpy(float)
    small = z.field_size.lt(8)
    starts = np.flatnonzero(~z.race_id.duplicated())
    for name, p in v.items():
        assert (p > 0).all() and (p < 1).all() and np.diff(p, axis=1).min() >= 0
        np.testing.assert_allclose(
            np.add.reduceat(p, starts, axis=0),
            np.add.reduceat(base, starts, axis=0),
            rtol=0,
            atol=1e-10,
        )
        np.testing.assert_array_equal(p[small], base[small])
        if lock:
            np.testing.assert_array_equal(p[:, 0], base[:, 0])


def inputs():
    proof = c.sealed(c.read(OUT / "stage.json"), "stage_sha")
    assert proof["sha"] == c.file_sha(OUT / "stage.parquet") and proof["odds_invariant"]
    assert proof["plan"] == c.file_sha(OUT / "plan.json")
    old = c.sealed(c.read(prior.OUT / "fits.json"), "fit_sha")
    assert (
        old["sha"] == c.file_sha(prior.OUT / "predictions.parquet")
        and old["odds_invariant"]
    )
    z = pd.read_parquet(
        prior.OUT / "predictions.parquet",
        columns=K + EVENTS + cols("v32") + cols("third30"),
    )
    raw = pd.read_parquet(OUT / "stage.parquet")
    q = z.merge(raw, on=K, validate="one_to_one")
    assert len(q) == len(raw) == len(z) == 62636 and q[K].equals(z[K])
    # Non-finishers are retained as outside the top three in the upstream PL target.
    assert not q.loc[q.finish_order.isna(), EVENTS].any().any()
    q["finish_order"] = q.finish_order.fillna(4)
    np.testing.assert_array_equal(q.win, q.finish_order.eq(1))
    np.testing.assert_array_equal(q.top2, q.finish_order.le(2))
    np.testing.assert_array_equal(
        q.place, np.where(q.field_size.ge(8), q.finish_order.le(3), q.top2)
    )
    return q


def direct(z):
    raw = marginal(z, z[cols("v32")].to_numpy(float))
    preds = {"direct_raw": raw}
    for arm, tag in [("v32", "v32"), ("third30", "fixed")]:
        p = z[cols(arm)].to_numpy(float)
        for w in (10, 20, 30):
            preds[f"direct_{tag}_{w}"] = p + (raw - p) * w / 100
    check(z, preds)
    return preds


def save(z, preds, name):
    output = z[K].copy()
    for k, p in preds.items():
        output[cols(k)] = p
    path = OUT / (name + ".parquet")
    output.to_parquet(path, index=False)
    c.write(
        OUT / (name + ".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                stage=c.file_sha(OUT / "stage.json"),
                code=c.file_sha(Path(__file__)),
                arms=list(preds),
                odds_invariant=True,
            ),
            "output_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        z = inputs()
        save(z, direct(z), "direct")
