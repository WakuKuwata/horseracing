"""Refit jump rankings with shared coordinates and regularized class deviations."""

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from . import hurdle_class as prev

inp, h, n, c, pool = prev.inp, prev.h, prev.n, prev.c, prev.pool
OUT = prev.OUT.with_name("rolling-hurdle-shrink-v1")
EXP = ["log_starts", "debut", "one", "two", "three"]
BLOCKS = {"two": ["two"], "exp": EXP, "all": inp.SETS["full"]}
STRENGTH = [0.12, 0.48, 1.92]
PLAN = dict(
    parent="e2e9d5badd47758c76d65b7e0783cd146195d57c99938faab8eac737f02b1af2",
    lock="split_both_shared_25",
    previous="locked",
    dates="Jan and July rolling 3 years through D-8, features D-7. 2016-17 available history for OOF warmup. Compare 2018 to 2026-11-01. No race-day prices in training or inference.",
    shared="Same two scaler and clipping in both classes. Fix to global coefficient; also optimize a joint slope across the two class fits weighted by number of races.",
    remove="Drop two alone or five experience terms from both global and class fits. Two remains as routing mask only.",
    regularization="Ridge .12 plus lambda/2 * squared deviation from global in shared coordinates. Omit constants. Scaling-only controls.",
    blocks=BLOCKS,
    strengths=STRENGTH,
    veteran="Open veterans only 25/50%, with and without restoring promoted runners exactly.",
    combine="Evaluate rankings standalone, with original split specialists (25%), and retrained on matching OOF ranks (25%).",
    decision="All four metrics lower than incumbent and split_both_shared_25 in each of 2018, 2019-21, 2022-23, 2024+. Review 2022-25, latest 12 months, 2026H1 exclusions, experience cohorts. Reused historical data, no deployment.",
)


def pack(z, spec, coef, grad):
    return dict(
        scaler=spec,
        rows=len(z),
        beta=(coef[:, None] * pool.WEIGHTS).tolist(),
        gradient=grad,
    )


def class_design(z, global_model, block):
    # Columns outside the block retain their local normalization and clipping.
    local = h.spec(z, inp.SETS["full"])
    common = global_model["scaler"]
    ix = []
    center = []
    for j, k in enumerate(local["features"]):
        if k in BLOCKS[block]:
            pos = common["features"].index(k)
            for key in ("center", "scale"):
                local[key][j] = common[key][pos]
            ix.append(j + 1)
            center.append(global_model["beta"][pos + 1][0])
    i, j, offset, w = pool.pairs(z)
    x = n.matrix(z, local)
    return local, x[i] - x[j], offset, w, np.array(ix), np.array(center)


def local_models(z, global_model, block):
    spec, dx, offset, w, ix, target = class_design(z, global_model, block)

    def fit(lam):
        free = np.ones(dx.shape[1], bool)
        if lam is None:
            free[ix] = False

        def expand(v):
            b = np.zeros(len(free))
            b[ix] = target
            b[free] = v
            return b

        def loss(v):
            beta = expand(v)
            a = offset + dx @ beta
            g = 0.12 * beta - dx.T @ (w * expit(-a))
            val = w @ np.logaddexp(0, -a) + 0.06 * (beta @ beta)
            if lam:
                diff = beta[ix] - target
                val += 0.5 * lam * (diff @ diff)
                g[ix] += lam * diff
            return val, g[free]

        coef, grad = pool.optimize(loss, np.zeros(free.sum()))
        return pack(z, spec, expand(coef), grad)

    out = {f"scale_{block}": fit(0.0)}
    if block == "two":
        out["share_fixed"] = fit(None)
    for lam in STRENGTH:
        out[f"limit_{block}_{round(100 * lam)}"] = fit(lam)
    return out


def joint(frames, global_model):
    # Optimize one common two coefficient, carrying the same ridge weight as
    # one coefficient in a race-count weighted mean of the two objectives.
    parts = []
    count = sum(sub.race_id.nunique() for sub in frames)
    length = 1
    for sub in frames:
        spec, dx, offset, w, ix, _ = class_design(sub, global_model, "two")
        pos = np.arange(length, length + dx.shape[1])
        pos[ix] = 0
        pos[ix[0] + 1 :] -= 1
        length += dx.shape[1] - 1
        parts.append((spec, dx, offset, w, pos, sub.race_id.nunique() / count))

    def loss(v):
        value = 0.0
        grad = np.zeros_like(v)
        for _, dx, offset, w, pos, frac in parts:
            beta = v[pos]
            a = offset + dx @ beta
            value += frac * (w @ np.logaddexp(0, -a) + 0.06 * (beta @ beta))
            grad[pos] += frac * (0.12 * beta - dx.T @ (w * expit(-a)))
        return value, grad

    theta, g = pool.optimize(loss, np.zeros(length))
    return [
        pack(z, part[0], theta[part[4]], g)
        for z, part in zip(frames, parts, strict=True)
    ]


def train(z):
    frames = [z[z.op.eq(k)] for k in [0, 1]]
    glob = {"base": h.global_rank(z)}
    classes = []
    for sub in frames:
        fits = {"base": h.global_rank(sub)}
        for block in BLOCKS:
            fits.update(local_models(sub, glob["base"], block))
        classes.append(fits)
    for fits, m in zip(classes, joint(frames, glob["base"]), strict=True):
        fits["share_joint"] = m
    for block in ("two", "exp"):
        cols = [k for k in inp.SETS["full"] if k not in BLOCKS[block]]
        for target, sub in zip([glob, *classes], [z, *frames], strict=True):
            spec = h.spec(sub, cols)
            target["drop_" + block] = dict(
                scaler=spec, **pool.rankfit(n.matrix(sub, spec), pool.pairs(sub))
            )
    return dict(common=glob, maiden=classes[0], open=classes[1])


def rankings(feed, fits):
    two = feed.jump_starts.eq(2).to_numpy()
    op = feed.op.to_numpy(bool)
    raw = feed[inp.RANK].to_numpy(float)
    assert not set(feed) & set(inp.LABEL + ["place"])

    def signals(key):
        return {k: h.tilt(feed, fit, two) for k, fit in fits[key].items()}

    g, m, o = map(signals, ["common", "maiden", "open"])
    out = {}
    for k in m:
        score = 0.5 * g.get(k, g["base"]) + 0.5 * np.where(op[:, None], o[k], m[k])
        out[k] = raw + 0.5 * (n.balance(raw, score, feed.race_id) - raw)
    return out


def specialists(past, keys):
    fits = {}
    for name in ["promo", "veteran"]:
        q = past[prev.group(past, name)].copy()
        spec = h.spec(q, prev.BASIC)
        x = n.matrix(q, spec)
        for k in keys:
            q[inp.RANK] = q[prev.columns(k)].to_numpy()
            fits.setdefault(k, {})[name] = dict(scaler=spec, **pool.fit(q, x, "shared"))
    return fits


def combine(z, ranks, fits):
    assert not set(z) & set(inp.LABEL + ["place"])
    sizes, two, _ = h.b.m.structure(z, "all")
    first = sizes.cumsum() - sizes
    small = np.repeat(sizes < 8, sizes)
    promo = prev.group(z, "promo")
    off = ~np.repeat(np.logical_or.reduceat(two, first), sizes)

    def tilt(key, group):
        return h.tilt(z, fits[key][group], prev.group(z, group))

    def apply(mid, score, weight=25):
        p = h.paid(mid, small)
        adj = h.paid(n.balance(mid, score, z.race_id), small)
        return p + weight / 100 * (adj - p)

    both = {k: tilt(k, "promo") + tilt(k, "veteran") for k in ranks}
    base = ranks["base"]
    out = {"locked": apply(base, both["base"]), "previous": h.paid(base, small)}
    for pct in [25, 50]:
        adjusted = apply(base, tilt("base", "veteran"), pct)
        out[f"veteran_only_{pct}"] = adjusted
        out[f"veteran_keep_{pct}"] = h.guard(
            adjusted, out["previous"], sizes, promo, two, True
        )
    for k, mid in ranks.items():
        if k == "base":
            continue
        out[k] = h.paid(mid, small)
        if not k.startswith("scale_"):
            out["frozen_" + k] = apply(mid, both["base"])
        out["refit_" + k] = apply(mid, both[k])
    for a in out.values():
        np.testing.assert_array_equal(a[off], out["locked"][off])
        np.testing.assert_array_equal(a[small, 1], a[small, 2])
        np.testing.assert_allclose(
            np.add.reduceat(a - out["locked"], first, axis=0), 0, atol=1e-10, rtol=0
        )
        assert (np.diff(a, axis=1) >= 0).all() and a.min() > 0 and a.max() < 1
    return out


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    parent = c.sealed(c.read(prev.OUT / "report.json"), "report_sha")
    assert parent["report_sha"] == PLAN["parent"] and parent["code"] == c.file_sha(
        prev.__file__
    )
    assert (
        parent["sha"] == c.file_sha(prev.OUT / "predictions.npz")
        and parent["odds_invariant"]
    )
    meta = c.sealed(c.read(pool.OUT / "inputs.json"), "input_sha")
    assert meta["sha"] == c.file_sha(pool.OUT / "panel.parquet")
    z = prev.panel(meta)
    hist, parts, folds = [], {}, {}
    for day, start, end, learn, test in inp.old.folds(z, 2016):
        fits = train(learn)
        fold = dict(start=start, cutoff=end, last=learn.race_date.max(), fits=fits)
        feed = test[h.FEED]
        assert not any("odds" in k for k in feed)
        probe = feed.assign(**h.t.h.PROBE)
        ranks = rankings(feed, fits)
        other = rankings(probe, fits)
        for k, v in ranks.items():
            np.testing.assert_array_equal(v, other[k])
        if day >= "2018":
            archive = pd.concat(hist, ignore_index=True)
            past = archive[archive.race_date.between(start, end)]
            assert past.race_date.max() <= end < test.race_date.min()
            extra = specialists(past, ranks)
            fold.update(
                extra=extra,
                first_oof=past.race_date.min(),
                last_oof=past.race_date.max(),
            )
            out = combine(feed, ranks, extra)
            check = combine(probe, other, extra)
            for name, arr in out.items():
                np.testing.assert_array_equal(arr, check[name])
                parts.setdefault(name, []).append(arr)
        item = test[
            n.K + ["jump_starts", "op", "promoted", *inp.LABEL, *prev.BASIC]
        ].copy()
        for k, v in ranks.items():
            item[prev.columns(k)] = v
        hist.append(item)
        folds[day] = fold
        print(day, len(ranks), len(parts), flush=True)
    arrays = {k: np.vstack(v) for k, v in parts.items()}
    with np.load(prev.OUT / "predictions.npz") as saved:
        for name, key in [
            ("locked", PLAN["lock"]),
            ("previous", PLAN["previous"]),
            ("veteran_only_25", "split_veteran_shared_25"),
            ("veteran_only_50", "split_veteran_shared_50"),
        ]:
            np.testing.assert_array_equal(arrays[name], saved[key])
    np.savez(OUT / "predictions.npz", **arrays)
    pd.concat(hist, ignore_index=True).to_parquet(OUT / "history.parquet", index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                plan=PLAN,
                folds=folds,
                code=c.file_sha(__file__),
                sha=c.file_sha(OUT / "predictions.npz"),
                history=c.file_sha(OUT / "history.parquet"),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
