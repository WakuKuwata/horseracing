"""Learn rank submodels, archived out-of-fold weights, and guarded field projections."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logit
from . import hurdle_pool as pool

inp, b, c, n, t = pool.inp, pool.b, pool.c, pool.n, pool.t
OUT = pool.OUT.with_name("rolling-hurdle-guard-v1")
LOCK = "ranking_full_50"
FEED = pool.FEED
PLAN = dict(
    parent=c.file_sha(pool.__file__),
    lock=LOCK,
    backup="anchor (intersection)",
    timing="2016-17 rolling warm-up, evaluate 2018-2026 Jan/Jul. D-8 last day; 3-year rolling, D-7 features. Prices only after sealing.",
    protect="Exactly two past starts and previous maiden now OP and within-field IDM min rank 4..7. Restore all three previous probabilities exactly. Rake other runners or non-two only; also skip protected runners before applying tilt.",
    rates="OOF 4-class log loss and mean Brier of the 3 paid events; independently tilt runners with 1, 2 or 3 starts, fit separate or pooled slopes. Evaluate weight of 2 only, raw and shrunk halfway to 0.5.",
    class_models="Separate maiden and OP pairs and standardization, compare each separately or both. Interpolate 50% or 100% with global tilt.",
    ranks="Binary boundary pairs for first, top two, top three, per race equal weight. Use first only, upper only, or all. Blend each with original tilt at 50% and 100%.",
    common="Combine 1..3 shared core, class, full with full ranking signals. Residual mix 25% and 50% shared; fixed 50% anchor. Compare every design with and without guard.",
    gate="All 4 errors strictly below incumbent AND frozen ranking_full_50 in each of 2018,2019-21,2022-23,2024+. Track 2022-25, latest year, through Jun 2026, two and protected cohorts. Previously used periods, research only.",
)


def spec(z, cols):
    return b.tr.spec(z, [k for k in cols if z[k].std(ddof=0) > 1e-6])


def global_rank(z):
    scaler = spec(z, inp.SETS["full"])
    return dict(scaler=scaler, **pool.rankfit(n.matrix(z, scaler), pool.pairs(z)))


def boundary_pairs(z, k):
    # Compare every member inside the boundary with each runner outside.
    sizes = z.groupby("race_id", sort=False).size().to_numpy()
    y = z[inp.LABEL[k - 1]].to_numpy(bool)
    inside = np.flatnonzero(y).reshape(len(sizes), k)
    left = np.repeat(inside, sizes - k, axis=0).ravel()
    right = np.repeat(np.flatnonzero(~y), k)
    race = z.race_id.to_numpy()
    np.testing.assert_array_equal(race[left], race[right])
    offset = logit(z[inp.RANK[k - 1]].to_numpy(float))
    counts = k * (sizes - k)
    weights = np.repeat(1 / counts, counts) / len(sizes)
    assert np.isclose(weights.sum(), 1) and len(weights) == len(left)
    return left, right, offset[left] - offset[right], weights


def train(z, global_fit):
    fits = {"global": global_fit}
    assert z.groupby("race_id").op.nunique().eq(1).all()
    for op in [0, 1]:
        fits["class" + str(op)] = global_rank(z[z.op.eq(op)])
    x = n.matrix(z, global_fit["scaler"])
    for k in [1, 2, 3]:
        fits["rank" + str(k)] = dict(
            scaler=global_fit["scaler"], **pool.rankfit(x, boundary_pairs(z, k))
        )
    young = z[z.jump_starts.between(1, 3)]
    for key in ["core", "class", "full"]:
        scaler = spec(young, inp.SETS[key])
        fits[key] = dict(
            scaler=scaler, **pool.fit(young, n.matrix(young, scaler), "shared")
        )
    return fits


def tilt(feed, fit, select):
    x = np.zeros((len(feed), 4))
    x[select] = n.matrix(feed.loc[select], fit["scaler"]) @ fit["beta"]
    return x


def paid(x, small):
    a = x.copy()
    a[small, 2] = a[small, 1]
    return a


def past_forecasts(feed, fit):
    # Independently replay each experience level, without transferring a signal from another one.
    prior = feed[inp.RANK].to_numpy(float)
    rows = []
    for k in [1, 2, 3]:
        sel = feed.jump_starts.eq(k).to_numpy()
        pred = n.balance(prior, tilt(feed, fit, sel), feed.race_id)
        frame = pd.DataFrame(
            pred[sel], columns=["raw1", "raw2", "raw3"], index=feed.index[sel]
        )
        rows.append(frame)
    return pd.concat(rows).sort_index()


def weights(z):
    info = {}
    for k in [1, 2, 3, 0]:
        rows = z if not k else z[z.jump_starts.eq(k)]
        p = rows[inp.RANK].to_numpy(float)
        alt = rows[["raw1", "raw2", "raw3"]].to_numpy(float)
        truth = rows[inp.LABEL].to_numpy(float)
        diff = alt - p
        target = n.mass(truth)

        def loss(w):
            return -np.mean(np.log((target * n.mass(p + w * diff)).sum(axis=1)))

        opt = minimize_scalar(
            loss, bounds=(0, 1), method="bounded", options={"xatol": 1e-10}
        )
        assert opt.success
        likelihood = min([0.0, 1.0, float(opt.x)], key=loss)
        small = rows.small.to_numpy()
        x = paid(diff, small)
        err = paid(truth - p, small)
        brier = float(np.clip((x * err).sum() / (x * x).sum(), 0.0, 1.0))
        info[str(k)] = dict(
            nll=likelihood,
            brier=brier,
            rows=len(rows),
            first=rows.race_date.min(),
            last=rows.race_date.max(),
        )
    return info


def guard(proposal, base, sizes, target, two, keep_peers):
    """Keep the protected rows exact and adjust only the required mass on other rows."""
    first = sizes.cumsum() - sizes
    out = proposal.copy()
    out[target] = base[target]
    for j in np.flatnonzero(np.logical_or.reduceat(target, first)):
        idx = np.arange(first[j], first[j] + sizes[j])
        free = idx[~two[idx]] if keep_peers else idx[~target[idx]]
        k = 2 if sizes[j] < 8 else 3
        required = n.mass(base[idx, :k]).sum(0) - n.mass(
            out[np.setdiff1d(idx, free), :k]
        ).sum(0)
        assert len(free) and required.min() > 0
        a = n.mass(proposal[free, :k])
        for _ in range(250):
            a *= required / a.sum(0)
            a /= a.sum(1, keepdims=True)
            if np.max(abs(a.sum(0) - required)) < 1e-13:
                break
        np.testing.assert_allclose(a.sum(0), required, rtol=0, atol=1e-12)
        out[free, :k] = a[:, :k].cumsum(1)
        if k == 2:
            out[free, 2] = out[free, 1]
    np.testing.assert_array_equal(out[target], base[target])
    if keep_peers:
        np.testing.assert_array_equal(out[two & ~target], proposal[two & ~target])
    affected = np.repeat(np.logical_or.reduceat(target, first), sizes)
    np.testing.assert_array_equal(out[~affected], proposal[~affected])
    return out
