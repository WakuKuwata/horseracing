"""Semiannual third-start specialist comparison with class partial pooling."""

from datetime import timedelta
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from . import hurdle_opposition_inputs as inp

n, c, t, prev, OUT = inp.n, inp.c, inp.t, inp.prev, inp.OUT
SHARED = ("shared", "joint_shared")


def design(z, fit):
    x = n.matrix(z, fit)[:, 1:]
    if "open_share" in fit:
        # Class deviations are penalized more strongly than common slopes.
        d = z.op.to_numpy(float)[:, None] - fit["open_share"]
        x = np.column_stack([x, d, 0.5 * d * x])
    return x


def shared(learn, features):
    fit = dict(
        features=features,
        rows=len(learn),
        open_share=float(learn.op.mean()),
        center=learn[features].mean().fillna(0).tolist(),
        scale=learn[features].std(ddof=0).clip(lower=1e-6).fillna(1).tolist(),
    )
    x = design(learn, fit)
    y = n.mass(learn[["win", "top2", "top3"]].to_numpy(float))
    base = np.log(n.mass(learn[n.H].to_numpy(float)))
    weights = np.array([1.0, 0.8, 0.65, 0.0])

    def objective(b):
        logits = base + (x @ b)[:, None] * weights
        value = (logsumexp(logits, axis=1) - (logits * y).sum(axis=1)).mean() + n.L2 * (
            b @ b
        ) / 2
        grad = x.T @ ((softmax(logits, axis=1) - y) @ weights) / len(x) + n.L2 * b
        return value, grad

    init = np.zeros(x.shape[1])
    direction = np.linspace(-0.1, 0.1, len(init))
    eps = 1e-5 * direction
    assert (
        abs(
            (objective(eps)[0] - objective(-eps)[0]) / 2e-5
            - objective(init)[1] @ direction
        )
        < 1e-7
    )
    result = minimize(
        objective,
        init,
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-14},
    )
    assert result.success and np.max(abs(result.jac)) < 1e-6
    return dict(**fit, beta=(result.x[:, None] * weights).tolist())


def train(learn):
    models = {}
    assert set(learn.op) == {0, 1}
    for key, cols in inp.DESIGNS.items():
        if key == "separate":
            models[key] = {
                str(k): t.fit_two(learn.loc[learn.op.eq(k)], cols) for k in (0, 1)
            }
        else:
            models[key] = {
                "both": (shared if key in SHARED else t.fit_two)(learn, cols)
            }
    return models


def predict(feed, pop, models):
    assert not set(feed) & set(n.EVENTS + ["top3", "retained", "finish_order"])
    active = prev.eligible(feed, pop)
    assert feed.loc[active, "op"].notna().all()
    base = feed[n.H].to_numpy(float)
    stable = ~active.groupby(feed.race_id).transform("any")
    result = {}
    for key, by_class in models.items():
        delta = np.zeros((len(feed), 4))
        for group, fit in by_class.items():
            mask = active if group == "both" else active & feed.op.eq(int(group))
            delta[mask] = design(feed.loc[mask], fit) @ np.asarray(fit["beta"])
        assert not delta[~active].any()
        if key == "beaten":
            # No earlier finishers beaten means all columns were unobserved.
            assert not delta[active & feed.beaten_coverage.isna()].any()
        result[key] = n.balance(base, delta, feed.race_id)
        np.testing.assert_array_equal(result[key][stable], base[stable])
    return result


@threadpool_limits.wrap(limits=1)
def run():
    source = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert source["code"] == c.file_sha(inp.__file__) and source[
        "plan"
    ] == inp.PLAN == c.read(OUT / "plan.json")
    assert source["sha"] == c.file_sha(OUT / "panel.parquet")
    z = pd.read_parquet(OUT / "panel.parquet")
    cols = list(
        dict.fromkeys(
            [
                "race_id",
                "jump_starts",
                "idm",
                "op",
                *n.H,
                *sum(inp.DESIGNS.values(), []),
            ]
        )
    )
    assert not any("odds" in k for k in cols)
    stamps = z.race_date.map(t.h.study.prior._anchor)
    parts, folds = {}, {}
    for day in t.hv.DATES:
        if day.year < 2018:
            continue
        first = str(day.replace(year=day.year - 3))
        end = str(day - timedelta(days=8))
        learn = z.loc[z.race_date.between(first, end)]
        test = z.loc[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= end < test.race_date.min()
        fold = folds[str(day)] = dict(first=first, end=end, last=learn.race_date.max())
        for pop in inp.PLAN["populations"]:
            sub = learn.loc[prev.eligible(learn, pop)]
            assert sub.race_date.map(t.h.study.prior._anchor).nunique() == 6
            fits = train(sub)
            fold[pop] = dict(
                rows=len(sub),
                races=sub.race_id.nunique(),
                wins=int(sub.win.sum()),
                models=fits,
            )
            feed = test[cols]
            probe = predict(feed.assign(**t.h.PROBE), pop, fits)
            frame = test[n.K + n.EVENTS].copy()
            frame[["base_" + k for k in n.EVENTS]] = t.hv.paid(
                test, test[n.H].to_numpy(float)
            )
            for name, pred in predict(feed, pop, fits).items():
                np.testing.assert_array_equal(pred, probe[name])
                block = frame.copy()
                block[["new_" + k for k in n.EVENTS]] = t.hv.paid(test, pred)
                parts.setdefault(pop + "_" + name, []).append(block)
        print(day, fold["lower"]["rows"], fold["all"]["rows"], flush=True)
    assert len(folds) == 18
    ref = c.sealed(c.read(prev.OUT / "report.json"), "report_sha")
    path = prev.OUT / "lower_growth.parquet"
    assert ref["files"]["lower_growth"] == c.file_sha(path)
    control = pd.read_parquet(path)
    common = n.K + n.EVENTS + ["base_" + k for k in n.EVENTS]
    files = {}
    for name, blocks in parts.items():
        frame = pd.concat(blocks, ignore_index=True)
        pd.testing.assert_frame_equal(frame[common], control[common], check_exact=True)
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                folds=folds,
                files=files,
                inputs=c.file_sha(OUT / "inputs.json"),
                code=c.file_sha(__file__),
                odds_invariant=True,
                features=cols,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
