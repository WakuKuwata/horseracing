"""Walk-forward fit, prior-fold win scaling and bounded rival allocations."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import brentq, root
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from . import hurdle_transfer_inputs as inp

m, t, n, c, OUT = inp.m, inp.t, inp.n, inp.c, inp.OUT
ADAPT = {
    "adaptive": "shared",
    "adaptive_near": "near",
    "adaptive_protect": "protect",
    "adaptive_finish": "finish",
    "adaptive_class": "class",
    "adaptive_full": "full",
    "full_near": "raw_full_near",
    "full_protect": "raw_full_protect",
    "combined": "raw_combined",
}


def spec(rows, cols):
    return dict(
        features=cols,
        rows=len(rows),
        center=rows[cols].mean().fillna(0).tolist(),
        scale=rows[cols].std(ddof=0).clip(lower=1e-6).fillna(1).tolist(),
    )


def shared(rows, cols):
    fit = spec(rows, cols)
    x = n.matrix(rows, fit)[:, 1:]
    weights = np.array([1, 0.8, 0.65, 0])
    offset = np.log(n.mass(rows[n.H].to_numpy(float)))
    y = n.mass(rows[["win", "top2", "top3"]].to_numpy(float)) @ weights

    def grad(beta):
        p = softmax(offset + (x @ beta)[:, None] * weights, axis=1)
        u = p @ weights
        v = p @ (weights**2) - u**2
        return x.T @ (u - y) / len(y) + n.L2 * beta, x.T @ (x * v[:, None]) / len(
            y
        ) + n.L2 * np.eye(len(beta))

    opt = root(grad, np.zeros(len(cols)), jac=True, method="lm")
    assert opt.success and abs(opt.fun).max() < 1e-8
    return dict(**fit, beta=(opt.x[:, None] * weights).tolist())


def train(learn, pop):
    sizes, a, use = m.structure(learn, pop)
    z = learn[a]
    models = dict(shared=shared(z, inp.BASE), full=shared(z, inp.FULL))
    for j in range(2):
        models["class" + str(j)] = shared(z[z.op.eq(j)], inp.BASE)
    fit = spec(z, inp.BASE + inp.FINISH)
    keep = np.repeat(use, sizes)
    head = m.Head(learn.p1.to_numpy(float)[keep], sizes[use], 1, "winner")
    x = m.design(learn, a, fit)[keep]
    b = head.fit(x, learn.win.to_numpy(float)[keep], n.L2)
    models["finish"] = dict(**fit, beta=b.tolist())
    return models


def allocate(base, trial, sizes, active, method):
    # Transfer a whole field's net amount at once. Saturated rivals are removed.
    result = trial.copy()
    for start, size in zip(sizes.cumsum() - sizes, sizes, strict=True):
        sl = slice(start, start + size)
        mask = active[sl]
        if not mask.any() or mask.all():
            continue
        p = base[sl, 0]
        q = p[~mask]
        diff = (p[mask] - trial[sl, 0][mask]).sum()
        w = q.copy()
        if method == "near":
            distance = np.abs(np.log(q[:, None] / p[mask])).min(axis=1)
            w /= 1 + distance
        elif method == "protect":
            w *= 1 + np.sign(diff) * q
        else:
            assert method == "proportional"
        room = trial[sl, 1][~mask] - q if diff >= 0 else q * (1 - 1e-10)
        assert room.min() >= -1e-12 and room.sum() >= abs(diff) - 1e-11
        amount = np.zeros_like(q)
        for _ in range(size):
            remaining = abs(diff) - amount.sum()
            if remaining < 1e-14:
                break
            proposal = w * remaining / w.sum()
            hit = proposal > room - amount
            if not hit.any():
                amount += proposal
                break
            amount[hit] = room[hit]
            w[hit] = 0
        result[sl, 0][~mask] = q + np.sign(diff) * amount
    np.testing.assert_array_equal(result[active], trial[active])
    np.testing.assert_array_equal(result[:, 1:], trial[:, 1:])
    return result


def compatible(base, trial, sizes):
    # One common multiplier ensures both original and new win vectors can be used.
    first = sizes.cumsum() - sizes
    slack = base[:, 1] - base[:, 0]
    bad = trial[:, 1] < base[:, 0]
    scale = np.ones(len(base))
    scale[bad] = (1 - 1e-9) * slack[bad] / (base[bad, 1] - trial[bad, 1])
    ratio = np.repeat(np.minimum.reduceat(scale, first), sizes)
    trial = m.ordered(base, trial, sizes)[0]
    return base + (trial - base) * ratio[:, None]


def forecasts(feed, pop, fits):
    assert not set(n.EVENTS + ["top3"]) & set(feed)
    sizes, active, use = m.structure(feed, pop)
    small = np.repeat(sizes < 8, sizes)
    field = np.repeat(use, sizes)
    raw = feed[n.H].to_numpy(float)
    base = raw.copy()
    base[small, 2] = base[small, 1]

    def score(key, mask):
        f = fits[key]
        return m.design(feed, mask, f) @ f["beta"]

    ans = {}
    for key in ["shared", "full", "class"]:
        if key == "class":
            x = sum(
                score("class" + str(j), active & feed.op.eq(j).to_numpy())
                for j in range(2)
            )
        else:
            x = score(key, active)
        trial = n.balance(raw, x, feed.race_id)
        trial[small, 2] = trial[small, 1]
        ans[key] = compatible(base, trial, sizes)
    for key, prefix in [("shared", ""), ("full", "raw_full_")]:
        for method in (
            ["near", "protect", "proportional"] if not prefix else ["near", "protect"]
        ):
            ans[prefix + method] = allocate(base, ans[key], sizes, active, method)
    head = m.Head(raw[field, 0], sizes[use], 1, "winner")
    wins = head.predict(score("finish", active)[field])
    for key, src in [("finish", "shared"), ("raw_combined", "class")]:
        trial = ans[src].copy()
        trial[field, 0] = wins
        # Preserve retention predictions even when a winner would cross top two.
        bad = trial[:, 0] > trial[:, 1]
        limit = np.ones(len(trial))
        limit[bad] = (trial[bad, 1] - base[bad, 0]) / (trial[bad, 0] - base[bad, 0])
        ratio = np.repeat(np.minimum.reduceat(limit, sizes.cumsum() - sizes), sizes)
        trial[:, 0] = base[:, 0] + ratio * (trial[:, 0] - base[:, 0])
        ans[key] = (
            trial if key == "finish" else allocate(base, trial, sizes, active, "near")
        )
    for a in ans.values():
        assert np.isfinite(a).all() and np.min(a) > 0 and np.max(a) <= 1
        assert (np.diff(a, axis=1) >= -1e-12).all()
        np.testing.assert_array_equal(a[~field], base[~field])
        np.testing.assert_array_equal(a[small, 1], a[small, 2])
        np.testing.assert_allclose(
            np.add.reduceat(a - base, sizes.cumsum() - sizes, axis=0),
            0,
            rtol=0,
            atol=1e-11,
        )
    return base, ans


def strength(past, start, cutoff, key):
    history = pd.concat(past, ignore_index=True)
    data = history.loc[history.race_date.between(start, cutoff)]
    assert len(data) and data.race_date.max() <= cutoff
    change = data[key].to_numpy() / data.base.to_numpy() - 1

    def derivative(a):
        return a - (change / (1 + a * change)).sum()

    if derivative(0) >= 0:
        return 0.0
    if derivative(1) <= 0:
        return 1.0
    return brentq(derivative, 0, 1)


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["code"] == c.file_sha(inp.__file__) and proof["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    assert proof["plan"] == inp.PLAN == c.read(OUT / "plan.json")
    z = pd.read_parquet(OUT / "panel.parquet")
    days = z.race_date.map(t.h.study.prior._anchor)
    cols = ["race_id", "jump_starts", "idm", "op", *n.H, *inp.FULL, *inp.FINISH]
    assert not any("odds" in col for col in cols)
    parts, folds, past = {}, {}, {p: [] for p in inp.POP}
    for day in [date(y, mo, 1) for y in range(2016, 2027) for mo in [1, 7]]:
        start = str(day.replace(year=day.year - 3))
        cutoff = str(day - timedelta(days=8))
        learn = z.loc[z.race_date.between(start, cutoff)].reset_index(drop=True)
        test = z.loc[days.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= cutoff < test.race_date.min()
        fold = folds[str(day)] = dict(
            start=start, last=learn.race_date.max(), cutoff=cutoff
        )
        feed = test[cols]
        for pop in inp.POP:
            fits = train(learn, pop)
            base, ans = forecasts(feed, pop, fits)
            probe = forecasts(feed.assign(**t.h.PROBE), pop, fits)[1]
            for k, a in ans.items():
                np.testing.assert_array_equal(a, probe[k])
            record = fold[pop] = dict(fits=fits)
            if day.year >= 2018:
                weights = {
                    name: strength(past[pop], start, cutoff, src)
                    for name, src in ADAPT.items()
                }
                weights.update(half=0.5, retain=0.0)
                record["weights"] = weights
                for name, v in weights.items():
                    x = ans[ADAPT.get(name, "shared")].copy()
                    x[:, 0] = base[:, 0] + v * (x[:, 0] - base[:, 0])
                    assert (np.diff(x, axis=1) >= -1e-12).all() and 0 <= v <= 1
                    ans[name] = x
                block = test[n.K + n.EVENTS].copy()
                block[["base_" + k for k in n.EVENTS]] = base
                for name in inp.ARMS:
                    frame = block.copy()
                    frame[["new_" + k for k in n.EVENTS]] = ans[name]
                    parts.setdefault(pop + "_" + name, []).append(frame)
            winner = test.win.eq(1).to_numpy()
            log = test.loc[winner, ["race_date", "race_id"]].copy()
            log["base"] = base[winner, 0]
            for key in set(ADAPT.values()):
                log[key] = ans[key][winner, 0]
            past[pop].append(log)
        print(day, flush=True)
    files = {}
    assert len(parts) == len(inp.POP) * len(inp.ARMS)
    for pop, blocks in past.items():
        path = OUT / (pop + "-prequential.parquet")
        pd.concat(blocks, ignore_index=True).to_parquet(path, index=False)
    for name, blocks in parts.items():
        path = OUT / (name + ".parquet")
        frame = pd.concat(blocks, ignore_index=True)
        if name.split("_", 1)[1] == "shared":
            old = pd.read_parquet(m.OUT / (name + ".parquet"))
            pd.testing.assert_frame_equal(frame, old, atol=1e-6, rtol=0)
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                inputs=c.file_sha(OUT / "inputs.json"),
                files=files,
                folds=folds,
                features=cols,
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
