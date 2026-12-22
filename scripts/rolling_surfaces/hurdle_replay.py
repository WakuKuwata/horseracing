"""Frozen two-start hurdle mix, class-specific prequential scaling and rank transfers."""

from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from . import hurdle_transfer as tr

m, c, n, t = tr.m, tr.c, tr.n, tr.t
OUT = tr.OUT.with_name("rolling-hurdle-replay-v1")
COLS = ["race_id", "jump_starts", "idm", "op", "promoted", *n.H, *tr.inp.BASE]
MODES = ["fixed", "two", "place", "both"]
ARMS = {key: [key, "fixed"] for key in MODES}
ARMS.update(
    {
        k: ["fixed", k]
        for k in [
            "pooled",
            "class_win",
            "class_retention",
            "class_all",
            "maiden",
            "promotion",
        ]
    }
)
ARMS.update({key + "_scaled": [key, "class_all"] for key in MODES[1:]})
PLAN = dict(
    arms=ARMS,
    mix=[0.75, 0.25],
    ref=c.file_sha(tr.__file__),
    base="Refit shared rank offsets separately for maiden and newly promoted within lower and all, 2018-26 Jan/July trailing 3 years, D-8; predictions from 2016 for scaling, truncated by 2015 start. Historical signals D-7.",
    scale="Trailing OOF to D-8 after fixed blend; sum NLL + .5*a^2 and sum squared error + .05*a^2. 0<=a<=1. Compare pooled and class by outcome. Small fields top two equals place.",
    rivals="Within each model hold direct and win probabilities. Top2 and/or paid-place: reassign net shift by current outcome probability divided by 1+nearest absolute log ratio. Preserve totals and order.",
    gate="Require four negative deltas vs incumbent separately in 2018, 2019-21, 2022-23, 2024 onward. Also compare fixed, 2024-25, through June 2026, latest year, 2026H2 and all. Dates reused, no deployment.",
    diagnostic="Inspect top three NLL gains. Match prior two starts, maiden, IDM below top three, positive last and change for both field and course time. Compare exact venue/trip and class. Post hoc diagnosis only.",
)


def balance(base, trial, active, sizes, mode):
    a = trial.copy()
    for first, size in zip(sizes.cumsum() - sizes, sizes, strict=True):
        sl = slice(first, first + size)
        picked = active[sl]
        if not picked.any() or picked.all():
            continue
        others = ~picked
        for j in (1, 2):
            if (j == 1 and mode == "place") or (j == 2 and (mode == "two" or size < 8)):
                continue
            b = base[sl, j]
            p = b[others]
            d = abs(np.log(p[:, None] / b[picked])).min(axis=1)
            w = p / (1 + d)
            lower = a[sl, j - 1][others]
            upper = a[sl, 2][others] if j == 1 and size >= 8 else np.ones_like(p)
            # Project to a fixed sum along the weighted direction with box bounds.
            total = trial[sl, j][others].sum()
            lo = ((lower - p) / w).min()
            hi = ((upper - p) / w).max()
            for _ in range(52):
                mid = (lo + hi) / 2
                q = np.clip(p + mid * w, lower, upper)
                if q.sum() < total:
                    lo = mid
                else:
                    hi = mid
            a[sl, j][others] = q
            if size < 8:
                a[sl, 2] = a[sl, 1]
    np.testing.assert_array_equal(a[active], trial[active])
    np.testing.assert_array_equal(a[:, 0], trial[:, 0])
    return a


def forecast(feed, fits):
    assert not set(n.EVENTS + ["top3"]) & set(feed)
    raw = feed[n.H].to_numpy(float)
    sizes, _, _ = m.structure(feed, "all")
    small = np.repeat(sizes < 8, sizes)
    base = raw.copy()
    base[small, 2] = base[small, 1]
    components = {}
    for pop in ["lower", "all"]:
        _, a, _ = m.structure(feed, pop)
        active = a & (feed.op.eq(0) | feed.promoted.eq(1)).to_numpy()
        scores = np.zeros((len(feed), 4))
        for j, fit in enumerate(fits[pop]):
            scores += (
                m.design(feed, active & feed.op.eq(j).to_numpy(), fit) @ fit["beta"]
            )
        trial = n.balance(raw, scores, feed.race_id)
        trial[small, 2] = trial[small, 1]
        trial = tr.compatible(base, trial, sizes)
        trial = tr.allocate(base, trial, sizes, active, "near")
        parts = {"fixed": trial}
        for mode in MODES[1:]:
            parts[mode] = balance(base, trial, active, sizes, mode)
        components[pop] = parts
    mix = {
        k: 0.75 * components["lower"][k] + 0.25 * components["all"][k] for k in MODES
    }
    return base, mix, components


def fit_scale(hist):
    y = hist[n.EVENTS].to_numpy(float)
    p = hist[["b0", "b1", "b2"]].to_numpy(float)
    v = hist[["d0", "d1", "d2"]].to_numpy(float)
    change = (v[:, 0] / p[:, 0])[y[:, 0] == 1]

    def derivative(x):
        return x - (change / (1 + x * change)).sum()

    a = (
        0.0
        if derivative(0) >= 0
        else 1.0
        if derivative(1) <= 0
        else brentq(derivative, 0, 1)
    )
    factors = [a]
    for j in [1, 2]:
        keep = hist.large.to_numpy() if j == 2 else np.ones(len(hist), bool)
        d = v[keep, j]
        factors.append(
            float(np.clip(d @ (y[keep, j] - p[keep, j]) / (d @ d + 0.05), 0, 1))
        )
    return factors


def scale(base, trial, sizes, op, weights, policy):
    if policy == "fixed":
        return trial
    factor = np.ones_like(base)
    for j, group in enumerate(["maiden", "promotion"]):
        if policy in ["maiden", "promotion"] and policy != group:
            continue
        factor[op == j] = weights["pooled" if policy == "pooled" else group]
    if policy == "class_win":
        factor[:, 1:] = 1
    if policy == "class_retention":
        factor[:, 0] = 1
    small = np.repeat(sizes < 8, sizes)
    factor[small, 2] = factor[small, 1]
    return m.ordered(base, base + factor * (trial - base), sizes)[0]


def validate(base, a, sizes, off):
    assert (a > 0).all() and (a <= 1).all() and (np.diff(a, axis=1) >= -1e-12).all()
    np.testing.assert_allclose(
        np.add.reduceat(a - base, sizes.cumsum() - sizes, axis=0), 0, atol=1e-10
    )
    np.testing.assert_allclose(a[off], base[off], atol=1e-14, rtol=0)
    small = np.repeat(sizes < 8, sizes)
    np.testing.assert_array_equal(a[small, 1], a[small, 2])


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    proof = c.sealed(c.read(tr.OUT / "promotion.json"), "promotion_sha")
    assert proof["parent"] == c.file_sha(tr.OUT / "report.json")
    parent = c.sealed(c.read(tr.OUT / "report.json"), "report_sha")
    assert parent["code"] == PLAN["ref"] and parent["inputs"] == c.file_sha(
        tr.OUT / "inputs.json"
    )
    source = c.sealed(c.read(tr.OUT / "inputs.json"), "input_sha")
    assert source["sha"] == c.file_sha(tr.OUT / "panel.parquet")
    z = pd.read_parquet(tr.OUT / "panel.parquet")
    stamps = z.race_date.map(t.h.study.prior._anchor)
    original = {}
    for pop in ["lower", "all"]:
        key = pop + "_promoted_near"
        path = tr.OUT / (key + ".parquet")
        assert proof["files"][key] == c.file_sha(path)
        original[pop] = pd.read_parquet(path)
    parts, history, folds = {}, [], {}
    for day in [date(year, month, 1) for year in range(2016, 2027) for month in [1, 7]]:
        cutoff = str(day - timedelta(days=8))
        start = str(day.replace(year=day.year - 3))
        train = z[z.race_date.between(start, cutoff)]
        test = z[stamps.eq(day)].reset_index(drop=True)
        assert train.race_date.max() <= cutoff < test.race_date.min()
        fits = {}
        for pop in original:
            a = m.prev.eligible(train, pop)
            fits[pop] = [
                tr.shared(train[a & mask], tr.inp.BASE)
                for mask in [train.op.eq(0), train.promoted.eq(1)]
            ]
        fold = folds[str(day)] = dict(
            start=start, cutoff=cutoff, last=train.race_date.max(), fits=fits
        )
        feed = test[COLS]
        base, mix, components = forecast(feed, fits)
        probe = forecast(feed.assign(**t.h.PROBE), fits)[1]
        sizes, a, _ = m.structure(feed, "all")
        active = a & (feed.op.eq(0) | feed.promoted.eq(1)).to_numpy()
        fields = pd.Series(active).groupby(feed.race_id).transform("any").to_numpy()
        op = feed.op.groupby(feed.race_id).transform("max").fillna(-1).to_numpy()
        assert (op[fields] >= 0).all()
        for mode, trial in mix.items():
            np.testing.assert_array_equal(trial, probe[mode])
            validate(base, trial, sizes, ~fields)
        if day.year >= 2018:
            for pop, df in original.items():
                ref = df.loc[
                    df.race_date.between(test.race_date.min(), test.race_date.max())
                ].reset_index(drop=True)
                pd.testing.assert_frame_equal(test[n.K], ref[n.K], check_exact=True)
                np.testing.assert_allclose(
                    components[pop]["fixed"],
                    ref[["new_" + k for k in n.EVENTS]],
                    atol=1e-12,
                    rtol=0,
                )
            past = pd.concat(history, ignore_index=True)
            past = past[past.race_date.between(start, cutoff)]
            assert past.race_date.max() <= cutoff
            fold["weights"] = {}
            for mode in MODES:
                sample = past.loc[past["mode"].eq(mode)]
                groups = {
                    "maiden": sample[sample.op.eq(0)],
                    "promotion": sample[sample.op.eq(1)],
                    "pooled": sample,
                }
                fold["weights"][mode] = {
                    key: fit_scale(data) for key, data in groups.items()
                }
                fold["races"] = {
                    key: data.race_id.nunique() for key, data in groups.items()
                }
            for name, (mode, policy) in ARMS.items():
                pred = scale(base, mix[mode], sizes, op, fold["weights"][mode], policy)
                validate(base, pred, sizes, ~fields)
                block = test[n.K + n.EVENTS].copy()
                block[["base_" + k for k in n.EVENTS]] = base
                block[["new_" + k for k in n.EVENTS]] = pred
                parts.setdefault(name, []).append(block)
        for mode, trial in mix.items():
            log = test[["race_id", "race_date", *n.EVENTS]].copy()
            log[["b0", "b1", "b2"]] = base
            log[["d0", "d1", "d2"]] = trial - base
            history.append(
                log.assign(mode=mode, op=op, large=np.repeat(sizes >= 8, sizes))[fields]
            )
        print(day, flush=True)
    files = {}
    for name, blocks in {**parts, "history": history}.items():
        path = OUT / (name + ".parquet")
        pd.concat(blocks, ignore_index=True).to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                folds=folds,
                files=files,
                inputs=source["sha"],
                code=c.file_sha(__file__),
                plan=PLAN,
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
