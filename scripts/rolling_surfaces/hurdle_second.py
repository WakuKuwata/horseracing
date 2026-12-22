"""Win-locked second-place heads paired with the previously selected third heads."""

from datetime import date, timedelta
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_second_inputs as inp

third, c, n, t, m, tr, OUT = inp.third, inp.c, inp.n, inp.t, inp.m, inp.tr, inp.OUT
HEADS = [("third", "fast"), ("brier", "opponents")]
NEW = ["new_" + k for k in n.EVENTS]


def design(z, key, params=None):
    sizes, a, _ = m.structure(z, "all")
    if key in ["mid_only", "mid_bias"]:
        a = a & z.band.eq(1).to_numpy()
    if key == "maiden":
        a = a & z.op.eq(0).to_numpy()
    use = np.logical_or.reduceat(a, sizes.cumsum() - sizes)
    mask = np.repeat(use, sizes)
    cols = inp.DESIGNS[key]
    blocks, scalers = [], []
    for j in range(3 if key == "split" else 1):
        active = a & z.band.eq(j).to_numpy() if key == "split" else a
        fit = tr.spec(z.loc[active], cols) if params is None else params[j]
        block = np.zeros((len(z), len(cols) + 1))
        block[active] = n.matrix(z.loc[active], fit)
        blocks.append(block)
        scalers.append(fit)
    return np.column_stack(blocks)[mask], sizes[use], mask, scalers


def head(prior, sizes):
    # The generic rank increment solver takes [unused, lower rank CDF, upper rank CDF].
    return third.Third(prior[:, [0, 0, 1]], sizes)


def train(learn):
    y = learn[["win", "top2"]].to_numpy(float)
    fits, place = {}, {}
    for key in inp.DESIGNS:
        x, sizes, mask, params = design(learn, key)
        for lock in inp.LOCKS:
            prior = learn.loc[mask, [lock + "0", lock + "1"]].to_numpy(float)
            second = head(prior, sizes)
            for objective in ["second", "brier"]:
                fit = second.fit(x, y[mask], objective)
                fits["_".join([lock, objective, key])] = dict(
                    **fit,
                    lock=lock,
                    method=key,
                    objective=objective,
                    scaler=params,
                    races=len(sizes),
                )
    for obj, key in HEADS:
        x, sizes, mask, params = third.design(learn, key)
        for lock in inp.LOCKS:
            prior = learn.loc[mask, [lock + str(j) for j in range(3)]].to_numpy(float)
            y3 = learn.loc[mask, ["top2", "place"]].to_numpy(float)
            fit = third.Third(prior, sizes).fit(x, y3, obj)
            place["_".join([lock, obj, key])] = dict(
                **fit,
                lock=lock,
                method=key,
                objective=obj,
                scaler=params,
                races=len(sizes),
            )
    return fits, place


def predict(z, fits, place):
    assert not set(z) & set(n.EVENTS + ["finish_order", "top3"])
    sizes, _, use = m.structure(z, "all")
    first = sizes.cumsum() - sizes
    small = np.repeat(sizes < 8, sizes)
    off = np.repeat(~use, sizes)
    p = third.predict(z, place)
    result, limits = {}, {}
    for lock in inp.LOCKS:
        result[lock] = p[lock]
        pair = p[lock].copy()
        pair[:, 2] = 0.5 * sum(
            p["_".join([lock, obj, key])][:, 2] for obj, key in HEADS
        )
        result[lock + "_pair"] = pair
    cache = {}
    for name, fit in fits.items():
        lock, key = fit["lock"], fit["method"]
        prior = p[lock]
        if (lock, key) not in cache:
            x, length, mask, _ = design(z, key, fit["scaler"])
            cache[lock, key] = x, mask, head(prior[mask], length)
        x, mask, second = cache[lock, key]
        delta = np.zeros(len(z))
        delta[mask] = second.project(x @ fit["beta"])[0] - second.extra
        # A single common multiplier keeps the second-only and paired comparisons identical.
        cap = np.maximum(prior[:, 2], result[lock + "_pair"][:, 2])
        scale = np.ones(len(z))
        bad = cap + delta > 1
        scale[bad] = (1 - cap[bad]) * (1 - 1e-10) / delta[bad]
        ratio = np.minimum.reduceat(scale, first)
        delta *= np.repeat(ratio, sizes)
        limits[name] = int((ratio < 1).sum())
        for suffix in ["", "_pair"]:
            a = result[lock + suffix].copy()
            a[:, 1:] += delta[:, None]
            result[name + suffix] = a
    for name, a in result.items():
        ref = result[name.split("_")[0]]
        np.testing.assert_array_equal(a[:, 0], ref[:, 0])
        np.testing.assert_array_equal(a[off], ref[off])
        np.testing.assert_array_equal(a[small, 1], a[small, 2])
        if name.endswith("_pair"):
            np.testing.assert_array_equal(a[:, 1], result[name[:-5]][:, 1])
        assert a.min() > 0 and a.max() <= 1 and (np.diff(a, axis=1) >= -1e-12).all()
        np.testing.assert_allclose(
            np.add.reduceat(a - ref, first, axis=0), 0, atol=1e-10, rtol=0
        )
    return result, limits


@threadpool_limits.wrap(limits=1)
def run():
    inputs = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert inputs["code"] == c.file_sha(inp.__file__) and inputs[
        "plan"
    ] == inp.PLAN == c.read(OUT / "plan.json")
    assert inputs["sha"] == c.file_sha(OUT / "panel.parquet")
    z = pd.read_parquet(OUT / "panel.parquet")
    stamps = z.race_date.map(t.h.study.prior._anchor)
    cols = list(
        dict.fromkeys(
            [
                "race_id",
                "jump_starts",
                "band",
                "op",
                "idm",
                "p2",
                "p3",
                *[lock + str(j) for lock in inp.LOCKS for j in range(3)],
                *sum(inp.DESIGNS.values(), []),
                *third.inp.FAST,
                *third.inp.FIELD,
            ]
        )
    )
    assert not any("odds" in k for k in cols)
    parts, folds = {}, {}
    for day in [date(year, mo, 1) for year in range(2018, 2027) for mo in [1, 7]]:
        start = str(day.replace(year=day.year - 3))
        cutoff = str(day - timedelta(days=8))
        learn = z[z.race_date.between(start, cutoff)].reset_index(drop=True)
        test = z[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= cutoff < test.race_date.min()
        fits, place = train(learn)
        feed = test[cols]
        predictions, limits = predict(feed, fits, place)
        probe, _ = predict(feed.assign(**t.h.PROBE), fits, place)
        folds[str(day)] = dict(
            start=start,
            cutoff=cutoff,
            last=learn.race_date.max(),
            second=fits,
            third=place,
            limits=limits,
        )
        block = test[n.K + n.EVENTS].copy()
        block[["base_" + k for k in n.EVENTS]] = t.hv.paid(
            test, test[n.H].to_numpy(float)
        )
        for name, a in predictions.items():
            np.testing.assert_array_equal(a, probe[name])
            frame = block.copy()
            frame[NEW] = a
            parts.setdefault(name, []).append(frame)
        print(day, flush=True)
    files = {}
    for name, blocks in parts.items():
        frame = pd.concat(blocks, ignore_index=True)
        if name in inp.LOCKS or name in [key + "_pair" for key in inp.LOCKS]:
            ref = pd.read_parquet(
                third.OUT / (name.replace("_pair", "_blend") + ".parquet")
            )
            pd.testing.assert_frame_equal(
                frame, ref, check_exact=True, check_dtype=False
            )
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                files=files,
                inputs=c.file_sha(OUT / "inputs.json"),
                features=cols,
                folds=folds,
                odds_invariant=True,
                code=c.file_sha(__file__),
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
