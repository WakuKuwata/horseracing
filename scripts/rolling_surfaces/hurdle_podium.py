"""Fit independent place and top-two heads, plus second-to-third recovery alternatives."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from . import hurdle_podium_inputs as inp

OUT, b, c, n, t = inp.OUT, inp.b, inp.c, inp.n, inp.t
FEED = list(
    dict.fromkeys(
        ["race_id", "jump_starts", "middle", "promoted", "drop", *inp.REF]
        + sum([cols for _, cols in inp.DESIGNS.values()], [])
    )
)
PENALTY = {"brier": 0.012, "binary": 0.12}


def layout(z):
    sizes, _, _ = b.m.structure(z, "all")
    return sizes, sizes.cumsum() - sizes, np.repeat(sizes >= 8, sizes)


def move(z, method):
    """P2 is already reduced. Add back only the missing P3, debiting rivals' P3."""
    sizes, first, large = layout(z)
    selected = inp.active(z)["target"] & large
    third = (z.anchor_place - z.anchor_top2).to_numpy()
    change = np.where(selected, z["drop"].to_numpy(), 0.0)
    for j in np.flatnonzero(np.add.reduceat(change, first) > 0):
        rows = np.arange(first[j], first[j] + sizes[j])
        donor = rows[~selected[rows]]
        debit = change[rows].sum()
        w = third[donor].copy()
        if method == "near":
            target = rows[change[rows] > 0]
            w /= 1 + np.abs(np.log(w[:, None] / third[target])).min(axis=1)
        change[donor] = -debit * w / w.sum()
        assert (third[donor] + change[donor] > 0).all()
    np.testing.assert_allclose(np.add.reduceat(change, first), 0, atol=1e-12, rtol=0)
    return change


def transition(train):
    # Odds of a paid third among second/third finishers, using lagged opponents.
    _, _, large = layout(train)
    sel = (
        inp.active(train)["promo"]
        & large
        & train.place.eq(1).to_numpy()
        & train.win.eq(0).to_numpy()
    )
    rows = train.loc[sel]
    spec = b.tr.spec(rows, inp.STEP)
    x = n.matrix(rows, spec)
    y = (rows.place.astype(float) - rows.top2).to_numpy()
    assert len(y) > 0

    def loss(beta):
        p = x @ beta
        return np.logaddexp(0, p).sum() - p @ y + 0.5 * beta @ beta, x.T @ (
            expit(p) - y
        ) + beta

    opt = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-9, ftol=1e-14),
    )
    assert opt.success and abs(opt.jac).max() < 1e-6
    return dict(scaler=spec, beta=opt.x.tolist(), third=int(y.sum()))


def marginal(solver, x, y, penalty):
    """Constrained binary or Brier objective with an explicit stationarity check."""
    np.testing.assert_array_equal(solver.total(y), solver.count)

    def loss(beta):
        p = solver.predict(x @ beta)
        error = p - y
        if solver.objective == "binary":
            value = -np.mean(np.where(y, np.log(p), np.log1p(-p)))
            grad = error
        else:
            value = np.mean(error**2)
            weight = p * (1 - p)
            center = solver.total(weight * error) / solver.total(weight)
            grad = 2 * weight * (error - center[solver.group])
        return value + 0.5 * penalty * (beta @ beta), x.T @ grad / len(
            y
        ) + penalty * beta

    direction = np.linspace(0.1, 0.6, x.shape[1])
    point = direction * 0.05
    fd = (loss(point + 1e-5 * direction)[0] - loss(point - 1e-5 * direction)[0]) / 2e-5
    assert abs(fd - loss(point)[1] @ direction) < 1e-7
    opt = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-8, ftol=1e-14, maxls=60),
    )
    assert opt.success and abs(opt.jac).max() < 1e-7
    return opt.x.tolist(), float(abs(opt.jac).max())


def train(z):
    sizes, first, large = layout(z)
    masks = inp.active(z)
    info = dict(rates={}, designs={}, transition=transition(z))
    for method in inp.PLAN["methods"]:
        d = move(z, method)
        err = (z.place - z.anchor_place).to_numpy()
        rate = float(np.clip(d @ err / max(d @ d, 1e-15), 0, 1))
        info["rates"][method] = rate
    for name, (group, cols) in inp.DESIGNS.items():
        fits = {}
        for j, label in [(1, "top2"), (2, "place")]:
            sel = masks[group] & (large if j == 2 else True)
            spec = b.tr.spec(z.loc[sel], cols)
            used = np.logical_or.reduceat(sel, first)
            rows = np.repeat(used, sizes)
            sample = z[rows]
            x = np.zeros((len(sample), 1 + len(cols)))
            x[sel[rows]] = n.matrix(z[sel], spec)
            prior = sample[inp.REF].to_numpy(float)
            sizes_fit = sizes[used]
            y = sample[label].to_numpy(float)
            fit = dict(scaler=spec, races=int(used.sum()))
            for obj, penalty in PENALTY.items():
                solver = b.m.Head(prior[:, j], sizes_fit, j + 1, obj)
                fit[obj], fit[obj + "_gradient"] = marginal(solver, x, y, penalty)
            if j == 2 or name.startswith("late"):
                solver = (
                    b.head(prior, sizes_fit)
                    if j == 1
                    else b.third.Third(prior, sizes_fit)
                )
                truth = sample[n.EVENTS[j - 1 : j + 1]].to_numpy(float)
                fit["rank"] = solver.fit(x, truth, "second" if j == 1 else "third")[
                    "beta"
                ]
                if j == 2:
                    fit["rank_brier"] = solver.fit(x, truth, "brier")["beta"]
            fits[label] = fit
        info["designs"][name] = fits
    return info


def coherent(prior, proposal, sizes):
    # Keep the totals of both marginal distributions, limiting changes only if they cross.
    ratio = np.ones(len(prior))
    for old, new in zip(
        np.diff(prior, axis=1).T, np.diff(proposal, axis=1).T, strict=True
    ):
        bad = new < 0
        ratio[bad] = np.minimum(
            ratio[bad], (1 - 1e-9) * old[bad] / (old[bad] - new[bad])
        )
    over = proposal[:, 2] > 1
    ratio[over] = np.minimum(
        ratio[over],
        (1 - 1e-9) * (1 - prior[over, 2]) / (proposal[over, 2] - prior[over, 2]),
    )
    mult = np.minimum.reduceat(ratio, sizes.cumsum() - sizes)
    return prior + np.repeat(mult, sizes)[:, None] * (proposal - prior), int(
        (mult < 1).sum()
    )


def predict(z, fit):
    assert not set(z) & set(n.EVENTS)
    sizes, first, large = layout(z)
    prior = z[inp.REF].to_numpy(float)
    target = inp.active(z)["target"]
    outputs = {"anchor": prior}
    affected = np.repeat(np.logical_or.reduceat(target, first), sizes)
    for method in inp.PLAN["methods"]:
        d = move(z, method)
        for key, rate in [
            *((str(int(frac * 100)), frac) for frac in inp.PLAN["shift"]),
            ("learned", fit["rates"][method]),
        ]:
            a = prior.copy()
            a[:, 2] += rate * d
            outputs["move_" + method + "_" + key] = a
    trans = fit["transition"]
    share = expit(n.matrix(z, trans["scaler"]) @ trans["beta"])
    weighted = z.copy()
    weighted["drop"] = weighted["drop"] * share
    for method in inp.PLAN["methods"]:
        a = prior.copy()
        a[:, 2] += move(weighted, method)
        outputs["transition_" + method] = a
    for name, heads in fit["designs"].items():
        ph = {}
        for j, label in [(1, "top2"), (2, "place")]:
            h = heads[label]
            sel = target & (large if j == 2 else True)
            used = np.logical_or.reduceat(sel, first)
            rows = np.repeat(used, sizes)
            p = prior[rows]
            x = np.zeros((len(p), len(h["scaler"]["features"]) + 1))
            x[sel[rows]] = n.matrix(z.loc[sel], h["scaler"])
            for obj in PENALTY:
                pred = prior[:, j].copy()
                if len(p):
                    solver = b.m.Head(p[:, j], sizes[used], j + 1, obj)
                    pred[rows] = solver.predict(x @ h[obj])
                ph[label, obj] = pred
            for obj in ["rank", "rank_brier"]:
                if obj not in h:
                    continue
                delta = np.zeros(len(z))
                if len(p):
                    solver = (
                        b.head(p, sizes[used])
                        if j == 1
                        else b.third.Third(p, sizes[used])
                    )
                    delta[rows] = solver.project(x @ h[obj])[0] - solver.extra
                ph[label, obj] = delta
        for obj in PENALTY:
            a = prior.copy()
            a[:, 2] = ph["place", obj]
            outputs[name + "_place_" + obj] = a.copy()
            a[:, 1] = ph["top2", obj]
            a[~large, 2] = a[~large, 1]
            outputs[name + "_independent_" + obj] = a
        for obj in ["rank", "rank_brier"]:
            a = prior.copy()
            a[:, 2] += ph["place", obj]
            outputs[name + "_third_" + obj] = a.copy()
            if name.startswith("late"):
                a[:, 1:] += ph["top2", "rank"][:, None]
                outputs[name + "_separate_" + obj] = a
    limits = {}
    for name, a in outputs.items():
        a, limits[name] = coherent(prior, a, sizes)
        outputs[name] = a
        np.testing.assert_array_equal(a[:, 0], prior[:, 0])
        np.testing.assert_array_equal(a[~affected], prior[~affected])
        if not ("_independent_" in name or "_separate_" in name):
            np.testing.assert_array_equal(a[:, 1], prior[:, 1])
        np.testing.assert_array_equal(a[~large, 1], a[~large, 2])
        np.testing.assert_allclose(
            np.add.reduceat(a - prior, first, axis=0), 0, rtol=0, atol=1e-10
        )
        assert a.min() > 0 and a.max() <= 1 and (np.diff(a, axis=1) >= -1e-13).all()
    return outputs, limits


@threadpool_limits.wrap(limits=1)
def run():
    meta = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert meta["code"] == c.file_sha(inp.__file__) and meta["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    assert meta["plan"] == inp.PLAN == c.read(OUT / "plan.json")
    assert not any("odds" in col for col in FEED)
    z = pd.read_parquet(OUT / "panel.parquet")
    folds, parts = {}, {}
    for day, start, end, learn, test in inp.folds(z):
        info = train(learn)
        feed = test[FEED].reset_index(drop=True)
        results, limits = predict(feed, info)
        probe, _ = predict(feed.assign(**t.h.PROBE), info)
        folds[day] = dict(
            start=start, cutoff=end, last=learn.race_date.max(), limits=limits, fit=info
        )
        for key, a in results.items():
            np.testing.assert_array_equal(a, probe[key])
            frame = test[n.K + n.EVENTS + inp.BASE].copy()
            frame[b.NEW] = a
            parts.setdefault(key, []).append(frame)
        print(day, len(results), flush=True)
    paths = {}
    for name, blocks in parts.items():
        path = OUT / (name + ".parquet")
        frame = pd.concat(blocks, ignore_index=True)
        if name == "anchor":
            pd.testing.assert_frame_equal(
                frame,
                pd.read_parquet(inp.m.OUT / "intersection.parquet"),
                check_exact=True,
            )
        frame.to_parquet(path, index=False)
        paths[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                input_sha=meta["input_sha"],
                folds=folds,
                features=FEED,
                files=paths,
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
