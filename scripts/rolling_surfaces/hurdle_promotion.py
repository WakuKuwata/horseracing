"""Second-only recalibration and controlled transfers with locked first/third."""

from datetime import timedelta
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_promotion_inputs as inp

OUT, b, c, n, t = inp.OUT, inp.b, inp.c, inp.n, inp.t
FEED = [
    "race_id",
    "jump_starts",
    "promoted",
    "middle",
    "tied",
    "base_second",
    "prior_second",
    *inp.PRIOR,
]
FEED = list(dict.fromkeys(FEED + sum([v for _, v in inp.DESIGNS.values()], [])))


def groups(z):
    two = z.jump_starts.eq(2).to_numpy()
    promo = two & z.promoted.eq(1).to_numpy()
    mid = two & z.middle.eq(1).to_numpy()
    tied = z.tied.to_numpy(bool)
    return dict(
        promo=promo,
        unique=mid & ~tied,
        tied=mid & tied,
        unique_maiden_or_op=mid & ~tied & ~promo,
        tied_maiden_or_op=mid & tied & ~promo,
        mid=mid,
        focus=mid | promo,
    )


def design(z, key, params=None):
    names, cols = inp.DESIGNS[key]
    masks = groups(z)
    parts, scalers = [], []
    for i, name in enumerate(names):
        active = masks[name]
        rows = z.loc[active]
        fit = b.tr.spec(rows, cols) if params is None else params[i]
        assert fit["rows"] > 0
        block = np.zeros((len(z), len(cols) + 1))
        block[active] = n.matrix(rows, fit)
        parts.append(block)
        scalers.append(fit)
    return (
        np.column_stack(parts),
        np.logical_or.reduce([masks[k] for k in names]),
        scalers,
    )


def head(z):
    # Fit on the top2 scale, then limit transfers to preserve paid third mass.
    sizes = z.groupby("race_id", sort=False).size().to_numpy()
    a = z[inp.PRIOR].to_numpy(float)
    return b.head(a, sizes)


def shrink_masks(z, key):
    g = groups(z)
    upward = z.prior_second.gt(z.base_second).to_numpy()
    if key == "by_tie":
        return [g["unique"] & upward, g["tied"] & upward]
    return [g["mid"] & upward] if key == "up" else [g["mid"]]


def train(z):
    fits, adaptive = {}, {}
    sizes, _, _ = b.m.structure(z, "all")
    for key in inp.DESIGNS:
        x, active, params = design(z, key)
        mask = np.repeat(np.logical_or.reduceat(active, sizes.cumsum() - sizes), sizes)
        solver = head(z.loc[mask])
        y = z.loc[mask, ["win", "top2"]].to_numpy(float)
        for obj in inp.PLAN["objectives"]:
            fit = solver.fit(x[mask], y, obj)
            fits[key + "_" + obj] = dict(
                method=key,
                scalers=params,
                races=int(z.loc[mask, "race_id"].nunique()),
                **fit,
            )
    for key in inp.PLAN["adaptive"]:
        blocks = []
        for mask in shrink_masks(z, key):
            # Minimize historical top2 squared error when reverting part of the second increment.
            amount = (z.prior_second - z.base_second).to_numpy()[mask]
            err = (z.lock_top2 - z.top2).to_numpy()[mask]
            # Regularize toward keeping the lock with 30 pseudo-observations.
            raw = float((err @ amount) / max(amount @ amount, 1e-14))
            rate = float(np.clip(raw, 0, 1) * len(err) / (len(err) + 30))
            blocks.append(dict(rows=len(err), raw=raw, rate=rate))
        adaptive[key] = blocks
    return fits, adaptive


def restrict(delta, z, sizes):
    """Apply one multiplier per race so third-only probability stays unchanged."""
    room = 1 - z.lock_place.to_numpy()
    cap = np.ones(len(z))
    hit = delta > room
    cap[hit] = (1 - 1e-10) * room[hit] / delta[hit]
    return delta * np.repeat(np.minimum.reduceat(cap, sizes.cumsum() - sizes), sizes)


def redistribute(z, sizes, active, delta, method):
    p = z.prior_second.to_numpy()
    room = 1 - z.lock_place.to_numpy()
    focus = groups(z)["focus"]
    out = np.zeros(len(z))
    first = sizes.cumsum() - sizes
    for i in np.flatnonzero(np.logical_or.reduceat(active, first)):
        ids = np.arange(first[i], first[i] + sizes[i])
        sel = ids[active[ids]]
        other = ids[~active[ids]]
        out[sel] = delta[sel]
        net = -out[sel].sum()
        if abs(net) < 1e-14:
            continue
        if method == "outside":
            pool = other[~focus[other]]
            if (room[pool] if net > 0 else p[pool]).sum() > abs(net) + 1e-10:
                other = pool
        capacity = (room[other] if net > 0 else p[other]) * (1 - 1e-10)
        assert capacity.sum() >= abs(net) - 1e-12 and len(other)
        weights = p[other].copy()
        if method == "near":
            weights /= 1 + np.abs(np.log(weights[:, None] / p[sel])).min(axis=1)
        paid = np.zeros(len(other))
        for _ in other:
            left = abs(net) - paid.sum()
            if left < 1e-14:
                break
            proposal = left * weights / weights.sum()
            full = proposal > capacity - paid
            if not full.any():
                paid += proposal
                break
            paid[full] = capacity[full]
            weights[full] = 0
        out[other] = np.sign(net) * paid
    np.testing.assert_array_equal(out[active], delta[active])
    return out


def predict(z, fits, adaptive):
    assert not set(z) & set(n.EVENTS)
    sizes, _, _ = b.m.structure(z, "all")
    first = sizes.cumsum() - sizes
    prior = z[inp.PRIOR].to_numpy(float)
    solver = head(z)
    raw = {}
    for key, fit in fits.items():
        x, active, _ = design(z, fit["method"], fit["scalers"])
        shift = solver.project(x @ fit["beta"])[0] - solver.extra
        shift[~np.repeat(np.logical_or.reduceat(active, first), sizes)] = 0
        raw[key] = (active, restrict(shift, z, sizes))
    for key, blocks in adaptive.items():
        masks = shrink_masks(z, key)
        change = (z.base_second - z.prior_second).to_numpy()
        shift = sum(
            mask * change * fit["rate"] for mask, fit in zip(masks, blocks, strict=True)
        )
        raw["shrink_" + key] = (np.logical_or.reduce(masks), restrict(shift, z, sizes))
    results = {"fifth": prior}
    for key, (active, delta) in raw.items():
        methods = inp.PLAN["redistribution"]
        if not key.startswith("shrink"):
            methods = ["field", *methods]
        for method in methods:
            shift = (
                delta
                if method == "field"
                else redistribute(z, sizes, active, delta, method)
            )
            a = prior.copy()
            a[:, 1:] += shift[:, None]
            np.testing.assert_array_equal(a[:, 0], prior[:, 0])
            np.testing.assert_allclose(
                a[:, 2] - a[:, 1], prior[:, 2] - prior[:, 1], atol=1e-14, rtol=0
            )
            np.testing.assert_allclose(
                np.add.reduceat(a - prior, first, axis=0), 0, atol=1e-10, rtol=0
            )
            assert (
                (a > 0).all() and a.max() <= 1 and (np.diff(a, axis=1) >= -1e-13).all()
            )
            np.testing.assert_array_equal(
                a[~np.repeat(np.logical_or.reduceat(active, first), sizes)],
                prior[~np.repeat(np.logical_or.reduceat(active, first), sizes)],
            )
            results[key + "_" + method] = a
    return results


@threadpool_limits.wrap(limits=1)
def run():
    spec = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert spec["sha"] == c.file_sha(OUT / "panel.parquet") and spec[
        "code"
    ] == c.file_sha(inp.__file__)
    assert spec["plan"] == inp.PLAN == c.read(OUT / "plan.json")
    z = pd.read_parquet(OUT / "panel.parquet")
    stamps = z.race_date.map(t.h.study.prior._anchor)
    parts, folds = {}, {}
    for day in sorted(stamps.unique()):
        if day.year < 2018:
            continue
        start = str(day.replace(year=day.year - 3))
        end = str(day - timedelta(days=8))
        learn = z[z.race_date.between(start, end)].reset_index(drop=True)
        test = z[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= end < test.race_date.min()
        fits, adaptive = train(learn)
        folds[str(day)] = dict(
            start=start,
            cutoff=end,
            last=learn.race_date.max(),
            fits=fits,
            adaptive=adaptive,
        )
        feed = test[FEED]
        pred = predict(feed, fits, adaptive)
        probe = predict(feed.assign(**t.h.PROBE), fits, adaptive)
        for name, values in pred.items():
            np.testing.assert_array_equal(values, probe[name])
            frame = test[n.K + n.EVENTS + inp.BASE].copy()
            frame[b.NEW] = values
            parts.setdefault(name, []).append(frame)
        print(day, len(pred), flush=True)
    files = {}
    for name, blocks in parts.items():
        path = OUT / (name + ".parquet")
        frame = pd.concat(blocks, ignore_index=True)
        if name == "fifth":
            pd.testing.assert_frame_equal(
                frame,
                pd.read_parquet(b.OUT / (inp.LOCK + ".parquet")),
                check_exact=True,
            )
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                inputs=spec["input_sha"],
                features=FEED,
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
