"""Half-yearly turf correction ablations with per-arm out-of-time parent predictions."""

import json
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from .turf_layers_data import OUT, PLAN, KEYS, LABELS, prev, annual, a, save

RECIPES = {10: a.v10.RECIPE, 13: a.previous.RECIPE, 15: a.v15.RECIPE, 16: a.v16.RECIPE}
PARENTS = {10: "v7_control", 13: "p10", 15: "p14", 16: "p15"}
PLAN_DATA = json.loads(PLAN.read_text())
PROBE = {k: v for k, v in prev.t.base.PRICE_AND_LABEL_PROBES.items() if "odds" in k}


def separate_fit(panel, x, penalty):
    truth = panel.rows[["win", "top2", "place"]].to_numpy(float)
    depth = np.add.reduceat(truth[:, 2], panel.starts)[panel.races]
    assert np.isin(depth, [2, 3]).all()
    coeff = []
    for j in range(3):
        select = depth == 3 if j == 2 else slice(None)
        z = x[select]
        y = truth[select, j]
        base = logit(panel.p[select, j].clip(1e-12, 1 - 1e-12))

        def loss(b):
            eta = base + z @ b
            return (
                np.mean(np.logaddexp(0, eta) - y * eta) + 0.5 * penalty * (b @ b),
                z.T @ (expit(eta) - y) / len(y) + penalty * b,
            )

        result = minimize(loss, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
        assert result.success
        coeff.append(result.x)
    return np.column_stack(coeff)


def independent(panel, delta):
    # A race-specific intercept preserves all three field totals. A single
    # step size per race keeps adjacent cumulative probabilities ordered.
    p = panel.p
    z = logit(p.clip(1e-12, 1 - 1e-12)) + delta
    lo = np.minimum(-np.maximum.reduceat(delta, panel.starts, axis=0), 0) - 2
    hi = np.maximum(-np.minimum.reduceat(delta, panel.starts, axis=0), 0) + 2
    for _ in range(46):
        mid = (lo + hi) / 2
        excess = np.add.reduceat(expit(z + mid[panel.races]), panel.starts, axis=0) > [
            1,
            2,
            3,
        ]
        lo, hi = np.where(excess, lo, mid), np.where(excess, mid, hi)
    alt = expit(z + mid[panel.races])
    alt[panel.sizes[panel.races] == 3, 2] = 1
    step = alt - p
    shrink = -np.diff(step, axis=1)
    cap = np.divide(
        np.diff(p, axis=1), shrink, out=np.ones_like(shrink), where=shrink > 0
    )
    scale = np.minimum(1, np.minimum.reduceat(cap.min(axis=1), panel.starts))
    return p + step * scale[panel.races, None]


def fit(stage, panel, x, split):
    penalty = RECIPES[stage]["penalty"]
    if split:
        return separate_fit(panel, x, penalty)
    if stage in (10, 13):
        return a.matchup.residual._fit(panel, x, penalty)
    return a.v16.research.scoring._fit(panel, x, "runner_calibrated", penalty)


def signals(panel, cards, ledger):
    x = a.v15._signals(cards, ledger, RECIPES[15]["half_life"])
    return a.v16_base.earlier.precedent.prior._center(panel, x)


def load():
    receipt = json.loads((OUT / "source.json").read_text())
    assert PLAN.read_bytes() == (OUT / "protocol.json").read_bytes()
    for name, digest in receipt["files"].items():
        assert a.c.file_sha(OUT / name) == digest
    data = dict(np.load(OUT / "design.npz"))
    root = pd.read_parquet(OUT / "base.parquet")
    cards = pd.read_parquet(OUT / "cards.parquet")
    pd.testing.assert_frame_equal(root[KEYS], cards[KEYS])
    assert not set(PROBE).intersection(cards.columns)
    ctx = SimpleNamespace(
        root=root, cards=cards, cache={}, x10=data["x10"], x16=data["x16"]
    )
    offset = 0
    for k, n in zip(data["keys"], data["counts"], strict=True):
        size = int(np.sqrt(n))
        ctx.cache[k] = tuple(
            data[key][offset : offset + n].reshape(size, size) for key in ("w", "obs")
        )
        offset += n
    ctx.fixed = {str(y): annual(y) for y in (2024, 2025, 2026)}
    ctx.p7 = a._forecast(root, "v7_control")
    ctx.prior = {
        s: a._forecast(root, col).copy() for s, col in PARENTS.items() if s != 10
    }
    ctx.days = root.race_date.to_numpy()
    ctx.target = np.flatnonzero(ctx.days >= "2024-01-01")
    ctx.hist = np.flatnonzero((ctx.days >= "2019-01-01") & (ctx.days < "2024-01-01"))
    ctx.x13 = np.zeros((len(root), 3))
    for idx in [ctx.hist, ctx.target]:
        panel = prev.panelize(root.iloc[idx], ctx.prior[13][idx])
        ctx.x13[idx] = prev.Context.match(ctx, panel, idx)
    return ctx


def train(ctx, prior, x13, idx, stages, split):
    ledger = None
    params = {}
    for s in stages:
        past = prev.panelize(ctx.root.iloc[idx], prior[s][idx])
        if s == 15:
            rows = a.flat._join(
                past.rows, ctx.cards.iloc[idx], ["track_code", *a.v15.CONNECTIONS]
            )
            ledger = a._history_ledger(rows)
            features = signals(past, rows, ledger)
        else:
            features = {10: ctx.x10, 13: x13, 16: ctx.x16}[s][idx]
        params[s] = fit(s, past, features, split)
    return params, ledger


def predict(ctx, idx, fixed, params, ledger, dirty=False):
    cards = ctx.cards.iloc[idx].reset_index(drop=True)
    rows = ctx.root.iloc[idx]
    if dirty:
        cards = cards.assign(**PROBE)
        rows = rows.assign(**PROBE)
    p = ctx.p7[idx]
    parent = {}
    for s in RECIPES:
        parent[s] = p
        panel = prev.panelize(rows, p)
        theta = params[s] if s in params else fixed[f"v{s}_fit"]
        if s == 13:
            x = prev.Context.match(ctx, panel, idx) if 10 in params else ctx.x13[idx]
            matchup = x
        elif s == 15:
            x = signals(panel, cards, ledger if 15 in params else fixed["v15_ledger"])
        else:
            x = (ctx.x10 if s == 10 else ctx.x16)[idx]
        alt = (
            independent(panel, x @ theta)
            if theta.shape[1] == 3
            else panel._balanced(x @ theta)
        )
        q = p + RECIPES[s]["share"] * (alt - p)
        if s == 13:
            # v14 is a fixed doubling with field fallback to v13.
            candidate = q + (q - p)
            ok = (
                (candidate >= 0).all(1)
                & (candidate <= 1).all(1)
                & (np.diff(candidate, axis=1) >= 0).all(1)
            )
            q = np.where(
                np.logical_and.reduceat(ok, panel.starts)[panel.races, None],
                candidate,
                q,
            )
        panel.check(q)
        p = q
    return p, parent, matchup


def run_arm(ctx, name, years):
    stages = PLAN_DATA["variants"].get(name, [])
    split = name.endswith("heads")
    prior = {k: v.copy() for k, v in ctx.prior.items()}
    prior[10] = ctx.p7
    x13 = ctx.x13.copy()
    trace = {}
    outputs = []
    for stamp, block in ctx.root.iloc[ctx.target].groupby("training_anchor"):
        idx = block.index.to_numpy()
        anchor = pd.Timestamp(stamp)
        start = (
            (anchor - pd.DateOffset(years=years)).date().isoformat()
            if years
            else "2019-01-01"
        )
        end = (anchor - pd.Timedelta(days=8)).date().isoformat()
        old = np.flatnonzero((ctx.days >= start) & (ctx.days <= end))
        assert ctx.days[old].max() < stamp <= ctx.days[idx].min()
        fixed = ctx.fixed[stamp[:4]]
        params, ledger = train(ctx, prior, x13, old, stages, split)
        probs, parent, matchup = predict(ctx, idx, fixed, params, ledger)
        check, other, _ = predict(ctx, idx, fixed, params, ledger, True)
        np.testing.assert_array_equal(probs, check)
        for key in (13, 15, 16):
            np.testing.assert_array_equal(parent[key], other[key])
            prior[key][idx] = parent[key]
        x13[idx] = matchup
        if name == "control":
            np.testing.assert_allclose(
                probs, a._forecast(block, "final"), rtol=0, atol=1e-9
            )
            for s in (13, 15, 16):
                np.testing.assert_allclose(
                    parent[s], ctx.prior[s][idx], rtol=0, atol=1e-9
                )
        trace[stamp] = dict(
            first=ctx.days[old][0],
            last=ctx.days[old][-1],
            rows=len(old),
            odds_probe_gap=0,
            fit={k: v.tolist() for k, v in params.items()},
        )
        outputs.append(probs)
    pred = np.vstack(outputs)
    tag = name + "_" + str(years or "expanding")
    file = OUT / (tag + ".parquet")
    output = ctx.root.iloc[ctx.target][[*KEYS, *LABELS, "training_anchor"]].reset_index(
        drop=True
    )
    output = a._with_predictions(
        output, a._forecast(ctx.root.iloc[ctx.target], "final"), "control_corrected"
    )
    a._with_predictions(output, pred, "candidate_corrected").to_parquet(
        file, index=False
    )
    save(
        tag + ".json",
        dict(
            folds=trace,
            sha=a.c.file_sha(file),
            script=a.c.file_sha(Path(__file__)),
            protocol=a.c.file_sha(PLAN),
            source=a.c.file_sha(OUT / "source.json"),
        ),
    )
    print(tag, "finished", flush=True)


@threadpool_limits.wrap(limits=1)
def worker(names):
    ctx = load()
    for name in names:
        for n in [1] if name == "control" else [1, 2, 3, 0]:
            run_arm(ctx, name, n)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                worker,
                [
                    ["control", "clock", "other", "non_clock", "profile", "all"],
                    ["match", "connections", "both_clocks", "clock_heads", "heads"],
                ],
            )
        )
