"""Refit the locked dirt podium arm and reduce selected cumulative adjustments."""

from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_podium_diagnose as d

old, BASE, EVENTS, OUT, K, c = d.old, d.BASE, d.EVENTS, d.OUT, d.K, d.c
TAG, LOCK = d.TAG, d.LOCK
joint = old.joint
FULL = [TAG + "_" + k for k in EVENTS]
LEVELS = [10, 20, 25, 30, 40, 50]
ARMS = {
    f"w{w}_t{t}": dict(w=w, t=t, rule="global")
    for w, t in product(LEVELS, repeat=2)
    if (w, t) != (50, 50)
}
ARMS.update(
    {
        f"{rule}_w{w}_t{t}": dict(w=w, t=t, rule=rule)
        for rule in ["high_win", "workout", "layoff", "any"]
        for w, t in [(25, 50), (50, 25), (25, 25)]
    }
)
PLAN = dict(
    previous=LOCK,
    model="form_multi_48; same Jan/July three-year D-8 rolling fits; under eight unchanged",
    arms=ARMS,
    place=50,
    gate="Only for upward revisions: base win >.20, workout vs median >.5, previous days >=85, or union. Scale reductions proportionally to balance gains.",
    constraints="Move toward locked prediction uniformly within field if cumulative order is threatened. Place unchanged.",
    criteria=old.PLAN["decision"],
    comparison="Evaluate all vs production and lock on the same production-based cohorts. 2025 used for diagnosis. Conditional rules exploratory only.",
    preference="Prefer global passing arms with all overall 95% upper endpoints below zero, then lower NLL, lower top2 Brier and smaller market error.",
)


def freeze():
    proof = c.sealed(c.read(OUT / "diagnosis.json"), "diagnosis_sha")
    assert proof["csv"] == c.file_sha(d.DOC)
    previous = c.sealed(c.read(old.OUT / "dirt.json"), "fit_sha")
    assert previous["predictions"] == c.file_sha(old.OUT / "dirt.parquet")
    prior = c.sealed(c.read(old.OUT / "plan.json"), "plan_sha")
    assert previous["plan"] == c.file_sha(old.OUT / "plan.json")
    for path, sha in prior["sources"].items():
        assert c.file_sha(path) == sha
    plan = c.seal(
        dict(
            plan=PLAN,
            source=previous["fit_sha"],
            diagnosis=proof["diagnosis_sha"],
            code={
                str(path): c.file_sha(path)
                for path in [Path(__file__), Path(old.__file__), Path(joint.__file__)]
            },
        ),
        "plan_sha",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert c.read(path) == plan
    else:
        c.write(path, plan)
    return previous


def refit(prior):
    z = old.panel("dirt")
    active = z[z.field_size.ge(8)].reset_index(drop=True)
    raw = np.empty((len(active), 3))
    for _, g in active.groupby(active.groupby("race_id").ngroup() // 300):
        raw[g.index] = joint.Podium(g.race_id).anchor(g[BASE].to_numpy(float))
    folds = {}
    outputs = []
    for key, reference in prior["folds"].items():
        day = pd.Timestamp(key)
        start = (day - pd.DateOffset(years=3)).date().isoformat()
        stop = (day - pd.Timedelta(days=8)).date().isoformat()
        end = (day + pd.DateOffset(months=6)).date().isoformat()
        train = active[active.race_date.between(start, stop)]
        val = active[active.race_date.between(key, end, inclusive="left")]
        assert train.race_date.max() <= stop < key <= val.race_date.min()
        card = joint.Podium(train.race_id)
        spec = joint.h.spec(train, old.FORM)
        model = card.fit(
            joint.n.matrix(train, spec),
            raw[train.index],
            train[EVENTS].to_numpy(float),
            joint.pool.BASIS["multi"][:, :3],
            0.48,
        )
        model["spec"] = spec
        assert model["spec"] == reference["fits"][TAG]["spec"]
        np.testing.assert_allclose(
            model["beta"], reference["fits"][TAG]["beta"], rtol=0, atol=1e-12
        )
        pred = val[K + old.FORM]
        baseline = old.forecast(pred, raw[val.index], model)
        for value in (1.1, 999.9):
            np.testing.assert_array_equal(
                baseline, old.forecast(probe(pred, value), raw[val.index], model)
            )
        block = z.loc[
            z.race_date.between(key, end, inclusive="left"),
            K
            + EVENTS
            + BASE
            + ["previous_days_ago", "workout_relative_index", "field_size"],
        ].copy()
        ok = block.field_size.ge(8)
        np.testing.assert_array_equal(block.loc[ok, K], val[K])
        block[FULL] = block[BASE].to_numpy(float)
        block.loc[ok, FULL] = baseline
        folds[key] = dict(
            model=model,
            first=train.race_date.min(),
            last=train.race_date.max(),
            rows=len(val),
            races=val.race_id.nunique(),
        )
        outputs.append(block)
    z = pd.concat(outputs, ignore_index=True)
    source = pd.read_parquet(old.OUT / "dirt.parquet", columns=K + EVENTS + BASE + FULL)
    pd.testing.assert_frame_equal(z[source.columns], source, check_exact=True)
    return z, folds


def probe(z, value):
    return z.assign(
        odds10_win=value, win_odds=value, place_odds=value, odds10_place=value
    )


def adjust(z, params):
    b = z[BASE].to_numpy(float)
    raw = z[FULL].to_numpy(float)
    fixed = b + (raw - b) * 0.5
    if params is None:
        return fixed, 0
    sizes = z.race_id.value_counts(sort=False).to_numpy()
    starts = sizes.cumsum() - sizes
    new = fixed.copy()
    factors = np.array([params["w"], params["t"]], float) / 50
    if params["rule"] == "global":
        new[:, :2] = b[:, :2] + (raw[:, :2] - b[:, :2]) * (factors * 0.5)
    else:
        rules = {
            "high_win": b[:, 0] > 0.2,
            "workout": z.workout_relative_index.gt(0.5).fillna(False).to_numpy(bool),
            "layoff": z.previous_days_ago.ge(85).fillna(False).to_numpy(bool),
        }
        rules["any"] = np.logical_or.reduce(list(rules.values()))
        use = rules[params["rule"]]
        delta = fixed[:, :2] - b[:, :2]
        gain = np.maximum(delta, 0.0)
        cut = gain * np.where(use[:, None], 1.0 - factors, 0.0)
        budget = np.add.reduceat(gain, starts, axis=0)
        refund = np.add.reduceat(cut, starts, axis=0)
        frac = np.divide(refund, budget, out=np.zeros_like(budget), where=budget > 0)
        new[:, :2] -= cut + np.minimum(delta, 0.0) * np.repeat(frac, sizes, axis=0)
    gap = np.diff(new, axis=1)
    bad = gap < 0
    old_gap = np.diff(fixed, axis=1)
    if bad.any():
        max_step = np.ones_like(gap)
        max_step[bad] = old_gap[bad] / (old_gap[bad] - gap[bad]) * (1.0 - 1e-9)
        step = np.minimum.reduceat(max_step.min(1), starts)
        shrink = np.repeat(step, sizes)
        idx = shrink < 1.0
        new[idx, :2] = fixed[idx, :2] + shrink[idx, None] * (
            new[idx, :2] - fixed[idx, :2]
        )
        assert np.diff(new, axis=1).min() >= 0.0
        return new, int((step < 1).sum())
    return new, 0


def run():
    prior = freeze()
    z, folds = refit(prior)
    assert len(folds) == 6 and z.race_id.nunique() == 4417
    feed = z.drop(columns=EVENTS)
    first = np.flatnonzero(~z.race_id.duplicated())
    base = z[BASE].to_numpy(float)
    fixed, _ = adjust(feed, None)
    small = z.field_size.lt(8)
    estimates = {}
    clamped = {}
    for tag, config in {LOCK: None, **ARMS}.items():
        pred, count = adjust(feed, config)
        for value in (1.1, 999.9):
            np.testing.assert_array_equal(pred, adjust(probe(feed, value), config)[0])
        np.testing.assert_array_equal(pred[:, 2], fixed[:, 2])
        np.testing.assert_array_equal(pred[small], base[small])
        assert pred.min() > 0 and pred.max() < 1 and np.diff(pred, axis=1).min() >= 0
        np.testing.assert_allclose(
            np.add.reduceat(pred, first, axis=0),
            np.add.reduceat(base, first, axis=0),
            rtol=0,
            atol=1e-11,
        )
        estimates[tag] = pred
        clamped[tag] = count
    path = OUT / "predictions.npz"
    np.savez_compressed(path, **estimates)
    c.write(
        OUT / "fit.json",
        c.seal(
            dict(
                plan=c.file_sha(OUT / "plan.json"),
                folds=folds,
                clamped=clamped,
                odds_invariant=True,
                lock_replay_exact=True,
                predictions=c.file_sha(path),
            ),
            "fit_sha",
        ),
    )
    print("Fits", len(folds), "arms", len(estimates), "limited", sum(clamped.values()))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
