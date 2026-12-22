"""Train and apply JRDB residual specialists to a production hurdle probability vector."""

from datetime import timedelta
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits
from .hurdle_novice_inputs import OUT, PLAN, BLOCKS, FEATURES, H, K, c, w, h
from . import hurdle_protect as protect

EVENTS = list(w.hi.EVENTS)
DESIGNS = {"intercept": [], **BLOCKS, "joint": FEATURES, "separate": FEATURES}
MODELS = [*DESIGNS, "ensemble"]
L2 = 0.12


def mass(p):
    return np.diff(np.column_stack([np.zeros(len(p)), p, np.ones(len(p))]), axis=1)


def matrix(z, fit):
    a = z[fit["features"]].to_numpy(float)
    standard = (a - fit["center"]) / fit["scale"]
    return np.column_stack([np.ones(len(z)), np.nan_to_num(standard).clip(-3, 3)])


def train(z, name):
    cols = DESIGNS[name]
    spec = dict(
        features=cols,
        center=z[cols].mean().fillna(0).tolist(),
        scale=z[cols].std(ddof=0).clip(lower=1e-6).fillna(1).tolist(),
    )
    x = matrix(z, spec)
    base = mass(z[H].to_numpy(float))
    assert (base > 0).all()
    offset = np.log(base)
    y = mass(z[["win", "top2", "top3"]].to_numpy(float))
    assert (y >= 0).all() and (y.sum(1) == 1).all()
    heads = np.eye(4)[:3] if name == "separate" else np.array([[1.0, 0.8, 0.65, 0.0]])
    shape = (x.shape[1], len(heads))

    def loss(b):
        logits = offset + x @ b.reshape(shape) @ heads
        value = (logsumexp(logits, axis=1) - (y * logits).sum(1)).mean() + L2 * (
            b @ b
        ) / 2
        grad = x.T @ (softmax(logits, axis=1) - y) @ heads.T / len(x)
        return value, grad.ravel() + L2 * b

    initial = np.zeros(np.prod(shape))
    probe = np.linspace(-0.1, 0.1, len(initial))
    check = (loss(initial + 1e-5 * probe)[0] - loss(initial - 1e-5 * probe)[0]) / 2e-5
    assert abs(check - loss(initial)[1] @ probe) < 1e-7
    fit = minimize(
        loss,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-9, "ftol": 1e-14},
    )
    assert fit.success and np.max(abs(fit.jac)) < 1e-6
    return dict(**spec, beta=(fit.x.reshape(shape) @ heads).tolist())


def balance(base, scores, race):
    # Preserve each rank's field sum and each runner's total, allowing probability
    # to cross the subgroup boundary. Never touch races with no eligible runner.
    sizes = race.groupby(race, sort=False).size().to_numpy()
    first = sizes.cumsum() - sizes
    ix = np.repeat(np.arange(len(sizes)), sizes)
    np.testing.assert_array_equal(race.to_numpy()[first][ix], race)
    start = mass(base)
    assert np.min(start) >= 0
    target = np.add.reduceat(start, first, axis=0)
    result = start * np.exp(scores)
    for _ in range(250):
        result *= (target / np.add.reduceat(result, first, axis=0))[ix]
        result /= result.sum(1, keepdims=True)
        if np.max(abs(np.add.reduceat(result, first, axis=0) - target)) < 1e-13:
            break
    np.testing.assert_allclose(
        np.add.reduceat(result, first, axis=0), target, atol=1e-12, rtol=0
    )
    pred = result[:, :3].cumsum(1)
    stable = ~np.logical_or.reduceat(np.any(scores != 0, axis=1), first)[ix]
    pred[stable] = base[stable]
    assert (np.diff(pred, axis=1) >= 0).all() and pred.min() > 0 and pred.max() <= 1
    return pred


def predict(z, models):
    assert not set(z) & set(EVENTS + ["top3"])
    target = protect.eligible(z)
    delta = {}
    for name, fit in models.items():
        matrix_target = matrix(z.loc[target], fit)
        adjustment = np.zeros((len(z), 4))
        adjustment[target] = matrix_target @ np.array(fit["beta"])
        delta[name] = adjustment
    delta["ensemble"] = np.mean([delta[name] for name in BLOCKS], axis=0)
    return {k: balance(z[H].to_numpy(float), v, z.race_id) for k, v in delta.items()}


@threadpool_limits.wrap(limits=1)
def run():
    receipt = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert (
        receipt["plan"] == PLAN == c.read(OUT / "plan.json")
        and receipt["odds_invariant"]
    )
    assert receipt["sha"] == c.file_sha(OUT / "panel.parquet")
    rows = pd.read_parquet(OUT / "panel.parquet")
    ref = h.prior._read(w.OUT / "report.json", "report_sha", {})
    assert ref["inputs"] == receipt["inputs"]
    control = h.prior._table(
        w.OUT / "shallow_idm_v7.parquet", ref["files"]["shallow_idm_v7"], {}
    )
    output = {k: [] for k in MODELS}
    folds = {}
    for day in w.hv.TEST:
        start = str(day.replace(year=day.year - 3))
        cutoff = str(day - timedelta(days=8))
        mask = rows.race_date.between(start, cutoff) & rows.target
        learn = rows.loc[mask]
        test = rows.loc[rows.race_date.map(h.study.prior._anchor).eq(day)].reset_index(
            drop=True
        )
        assert learn.race_date.map(h.study.prior._anchor).nunique() == 6
        assert learn.race_date.max() <= cutoff < test.race_date.min()
        assert rows.target.equals(protect.eligible(rows))
        models = {k: train(learn, k) for k in DESIGNS}
        feed = test[["race_id", "jump_starts", "idm", *H, *FEATURES]]
        answers = predict(feed, models)
        probe = predict(feed.assign(**h.PROBE), models)
        frame = test[K + EVENTS].copy()
        frame[["base_" + t for t in EVENTS]] = w.hv.paid(test, test[H].to_numpy(float))
        for name, pred in answers.items():
            np.testing.assert_array_equal(pred, probe[name])
            block = frame.copy()
            block[["new_" + t for t in EVENTS]] = w.hv.paid(test, pred)
            output[name].append(block)
        folds[str(day)] = dict(
            lower=start,
            cutoff=cutoff,
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            train_rows=len(learn),
            races=learn.race_id.nunique(),
            wins=int(learn.win.sum()),
            models=models,
            test_rows=int(test.target.sum()),
            test_races=test.race_id.nunique(),
        )
        print(day, len(learn), int(learn.win.sum()), int(test.target.sum()), flush=True)
    files = {}
    for name, parts in output.items():
        joined = pd.concat(parts, ignore_index=True)
        keys = K + EVENTS + ["base_" + t for t in EVENTS]
        pd.testing.assert_frame_equal(
            joined[keys], control[keys], check_exact=True, check_dtype=False
        )
        path = OUT / (name + ".parquet")
        joined.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                folds=folds,
                files=files,
                code=c.file_sha(__file__),
                inputs=c.file_sha(OUT / "inputs.json"),
                l2=L2,
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
