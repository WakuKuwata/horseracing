"""Dated fits around the frozen v33 joint five percent prediction."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from . import dirt_win33 as parent, hurdle_field_joint as joint

K, EVENTS, cols, c = parent.K, parent.EVENTS, parent.cols, parent.c
OUT = parent.OUT.parent / "rolling-dirt-joint-v1"
REF = "v33_joint5"
LIVE = "v33"
RATIO = "ratio_6_100_joint5"
CONTRACT = dict(
    dates="2024H1..2026H2 through Nov 1. 2023 previously scored predictions for warm-up. Prior 3 years when available through D-8.",
    refs=[LIVE, REF],
    bands="v33 (0,5],(5,10],(10,20],(20,100] percent. No changes under 8 runners.",
    one="Retain half/all downward changes in second band. Fit positive historical win residual per band or also signed direction, 2000 pseudo starts, cap at 4% relative, half/full. Redistribute by win with capacity guard.",
    two="Quadratic loss for band weights near .05, bounds [0,.20], ridge .005/.05, winner or combined proper losses. Center by p*(1-p) and use one feasible field step.",
    three="Relearn downstream corrections at v32, v30 or flat root. Include a full refit of draw, pace, opponent and incident. Store separately.",
    four="Joint ordered-triple log likelihood anchored on joint5, three head disagreements vs v33, with/without probability and band terms, ridge .48/2, blend .05/.20.",
    five="Interpolate to ratio_6_100_joint5 by past exact second or top2 Brier, by band or global, penalty equivalent to 2000 average changes squared. Also gate on half-year consistency.",
    gate="Both references, strict NLL, top2 and place Brier, v33-group market MAE in all, 2024,2025,2026,2025+,late,latest_year. Late exact2 MAE must improve. No deployment. Dates reused.",
    price="No same-day odds. Post hoc 10am diagnostic only.",
)
FIELDS = K + ["field_size"] + sum((cols(t) for t in (LIVE, REF, RATIO)), [])


def read():
    parts, sources = [], {}
    for name in ("confirm", "predictions"):
        path = parent.OUT / (name + ".parquet")
        proof = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
        assert proof["odds_invariant"] and proof["sha"] == c.file_sha(path)
        assert proof["stage"] == c.file_sha(parent.OUT / "stage.json")
        sources[name] = proof["pred_sha"]
        parts.append(pd.read_parquet(path, columns=FIELDS + EVENTS))
    z = pd.concat(parts, ignore_index=True)
    by = z.groupby("race_id")
    assert not z.duplicated(K).any() and z.race_date.is_monotonic_increasing
    assert z.field_size.eq(by.win.transform("size")).all()
    assert len(parts[1]) == 62636 and parts[0].race_date.max() < "2024"
    return z, sources


class Fields:
    def __init__(self, z):
        self.card = joint.Podium(z.race_id)
        self.i = self.card.index
        self.p = z[cols(REF)].to_numpy(float)
        self.base = z[cols(LIVE)].to_numpy(float)
        self.ratio = z[cols(RATIO)].to_numpy(float)
        self.band = np.searchsorted([0.05, 0.10, 0.20], self.base[:, 0])
        self.m = self.band == 1
        self.down = self.base[:, 0] > self.p[:, 0]
        self.d = (self.p - self.base) / 0.05
        self.share = self.p * (1 - self.p)
        self.share /= self.card.sum(self.share)[self.i]

    def center(self, d):
        return d - self.share * self.card.sum(d)[self.i]

    def feasible(self, d):
        # Reduce the whole race step at the first binding exact-rank constraint.
        cell = joint.n.mass(self.p)
        delta = np.diff(d, axis=1, prepend=0.0, append=0.0)
        bound = np.min(cell / np.maximum(-delta, 1e-30), axis=1)
        scale = np.minimum(1.0, 0.999999 * np.minimum.reduceat(bound, self.card.first))
        return self.p + scale[self.i, None] * d

    def lift(self, change):
        delta = np.zeros_like(self.p)
        delta[:, 0] = change - self.p[:, 0] * self.card.sum(change)[self.i]
        return self.feasible(delta)

    def design(self, more):
        x = np.log(self.p / self.base) / 0.05
        if more:
            x = np.column_stack([x, np.log(self.p), self.m, self.m & self.down])
        return x


def weights(f, y, all_heads, penalty):
    # Second order expansion about the 5% reference, after field centering.
    deriv = np.stack([f.center(f.d * (f.band == k)[:, None]) for k in range(4)], axis=2)
    count = len(f.card.first)
    dx = deriv[:, 0] / f.p[:, :1]
    hits = dx[y[:, 0] == 1]
    grad = -hits.sum(0) / count
    hess = (hits.T @ hits) / count
    if all_heads:
        x = deriv[:, 1:].reshape(-1, 4)
        grad += 20 * x.T @ (f.p[:, 1:] - y[:, 1:]).ravel() / len(y)
        hess += 20 * (x.T @ x) / len(y)
    hess += penalty * np.eye(4)

    def objective(v):
        return 0.5 * v @ hess @ v + grad @ v, hess @ v + grad

    res = minimize(
        objective,
        np.zeros(4),
        jac=True,
        bounds=[(-0.05, 0.15)] * 4,
        method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 1e-15},
    )
    assert res.success
    return (0.05 + res.x).tolist()


def stabilize(f, y, halves, target, split):
    a = f.p[:, 1] - y[:, 1]
    if target == "second":
        a -= f.p[:, 0] - y[:, 0]
    d = f.ratio[:, 1] - f.p[:, 1]
    assert np.array_equal(f.ratio[:, 0], f.p[:, 0])
    group = f.band if split else f.band * 0
    coeff, stable = [], []
    for k in range(group.max() + 1):
        mask = group == k
        change = d[mask]
        error = a[mask]
        den = (change @ change) * (1 + 2000 / len(error))
        w = float(np.clip(-(change @ error) / max(den, 1e-15), 0, 1))
        diff = 2 * change * error + change**2
        history = pd.Series(diff).groupby(halves[mask]).sum()
        agree = len(history) >= 2 and (history < 0).mean() >= 2 / 3
        coeff.append(w)
        stable.append(w if agree else 0.0)
    return [coeff, stable]


def train(z, offsets):
    f = Fields(z)
    y = z[EVENTS].to_numpy(float)
    err = y[:, 0] - f.p[:, 0]
    adjustments = {}
    for name, select in [("band", f.m), ("down", f.m & f.down), ("up", f.m & ~f.down)]:
        n = int(select.sum())
        avg = f.p[select, 0].mean()
        lift = err[select].sum() / ((n + 2000) * avg)
        adjustments[name] = dict(
            n=n, delta=float(lift), lift=float(np.clip(lift, 0, 0.04))
        )
    blend = {
        f"{goal}_{k}": weights(f, y, goal == "all", k / 1000)
        for goal in ("win", "all")
        for k in (5, 50)
    }
    halves = (
        z.race_date.str[:4] + np.where(z.race_date.str[5:7].lt("07"), "A", "B")
    ).to_numpy()
    adaptive = {
        target + "_" + split: stabilize(f, y, halves, target, split == "local")
        for target in ("second", "top2")
        for split in ("local", "global")
    }
    models = {}
    for more in (False, True):
        x = f.design(more)
        mu, sd = x.mean(0), x.std(0).clip(min=1e-6)
        features = ((x - mu) / sd).clip(-4, 4)
        for k in (48, 200):
            model = f.card.fit(features, offsets, y, np.eye(3), k / 100)
            models[f"{int(more)}_{k}"] = dict(
                model, mean=mu.tolist(), sd=sd.tolist(), more=more
            )
    return dict(lifts=adjustments, weights=blend, adaptive=adaptive, models=models)


def predict(feed, fit, offsets):
    f = Fields(feed)
    out = {}
    lift = fit["lifts"]
    for rate in (50, 100):
        change = f.m * f.down * (f.base[:, 0] - f.p[:, 0])
        out[f"protect_{rate}"] = f.lift(change * rate / 100)
        for kind in ("band", "signed"):
            factor = (
                lift["band"]["lift"]
                if kind == "band"
                else np.where(f.down, lift["down"]["lift"], lift["up"]["lift"])
            )
            out[f"lift_{kind}_{rate}"] = f.lift(f.p[:, 0] * f.m * factor * rate / 100)
    for tag, coeff in fit["weights"].items():
        delta = f.d * (np.array(coeff)[f.band, None] - 0.05)
        out["blend_" + tag] = f.feasible(f.center(delta))
    for tag, model in fit["models"].items():
        x = ((f.design(model["more"]) - model["mean"]) / model["sd"]).clip(-4, 4)
        _, marginal = f.card.marginal(offsets + x @ model["beta"])
        for pct in (5, 20):
            out[f"joint_{tag}_{pct}"] = f.p + (marginal.cumsum(1) - f.p) * pct / 100
    for tag, coefs in fit["adaptive"].items():
        for idx, vals in enumerate(coefs):
            w = np.array(vals)[f.band if len(vals) > 1 else f.band * 0]
            out[f"stabilize_{tag}_{idx}"] = f.feasible(
                f.center((f.ratio - f.p) * w[:, None])
            )
    return out


def run():
    OUT.mkdir(exist_ok=True)
    z, sources = read()
    plan = c.seal(
        dict(sources=sources, contract=CONTRACT, code=c.file_sha(Path(__file__))),
        "plan_sha",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert c.read(path) == plan
    else:
        c.write(path, plan)
    a = z[z.field_size.ge(8)].reset_index(drop=True)
    offsets = np.empty((len(a), 3))
    for _, batch in a.groupby(a.groupby("race_id", sort=False).ngroup() // 250):
        f = Fields(batch)
        offsets[batch.index] = f.card.anchor(f.p)
    pieces, folds = [], {}
    for start in pd.date_range("2024-01-01", "2026-07-01", freq="6MS"):
        stamp = str(start.date())
        last = str((start - pd.Timedelta(days=8)).date())
        since = str((start - pd.DateOffset(years=3)).date())
        end = str((start + pd.DateOffset(months=6)).date())
        learn = a[a.race_date.between(since, last)]
        test = a[a.race_date.between(stamp, end, inclusive="left")]
        assert learn.race_date.max() <= last < stamp <= test.race_date.min()
        fit = train(learn, offsets[learn.index])
        fit.update(
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            races=learn.race_id.nunique(),
        )
        folds[stamp] = fit
        feed = test[FIELDS]
        pred = predict(feed, fit, offsets[test.index])
        for v in (1.1, 999.9):
            check = predict(
                feed.assign(win_odds=v, place_odds=v, odds10_win=v, odds10_place=v),
                fit,
                offsets[test.index],
            )
            for tag in pred:
                np.testing.assert_array_equal(pred[tag], check[tag])
        pieces.append(
            pd.DataFrame(
                {k: p[:, i] for tag, p in pred.items() for i, k in enumerate(cols(tag))}
            )
        )
        print(stamp, fit["races"], len(test), len(pred), flush=True)
    data = z[z.race_date.ge("2024")].reset_index(drop=True)
    sel = data.field_size.ge(8)
    np.testing.assert_array_equal(data.loc[sel, K], a.loc[a.race_date.ge("2024"), K])
    df = pd.concat(pieces, ignore_index=True)
    result = pd.DataFrame(
        np.tile(data[cols(REF)].to_numpy(float), (1, len(pred))), columns=df.columns
    )
    result.loc[sel, :] = df.to_numpy()
    path = OUT / "candidate.parquet"
    data.join(result).to_parquet(path, index=False)
    c.write(
        OUT / "fits.json",
        c.seal(
            dict(
                folds=folds,
                odds_invariant=True,
                arms=list(pred),
                plan=plan["plan_sha"],
                sha=c.file_sha(path),
            ),
            "fit_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
