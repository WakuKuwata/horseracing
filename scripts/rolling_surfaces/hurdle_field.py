"""Reallocation and joint podium forecasts for maiden fields with a two-start runner."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from . import hurdle_field_joint as joint

gate, h, n, pool = joint.gate, joint.h, joint.n, joint.pool
inp, c = gate.inp, gate.c
OUT = gate.OUT.with_name("rolling-hurdle-field-v1")
LOCK = "gate_sign_2_free"
BASE = ["fixed1", "fixed2", "fixed3"]
OLD = ["weak1", "weak2", "weak3"]
CORE = [
    "log_starts",
    "debut",
    "one",
    "two",
    "three",
    "idm_gap",
    "middle",
    "last_merit",
    "last_clock",
    "closing",
    "completion",
    "log_rest",
    "midprob",
    "topprob",
    "logwin",
    "gap",
]
FULL = list(
    dict.fromkeys(
        CORE
        + inp.FORM
        + inp.CLASS
        + ["two_gap", "two_clock", "two_prob", "one_mid", "mid_gap"]
    )
)
PLAN = dict(
    parent="be9fbaf670dc678d1fb5b5b01d44cf50324ffe417f66d07dbb8649bfb0bbd9c4",
    lock=LOCK,
    previous="locked",
    core=CORE,
    full=FULL,
    design="Maiden races with two prior starts in field. 2016-17 prequential warmup; 2018 onward evaluate; three years through D-8 Jan and July, D-7 JRDB, no same-day odds. OP and unaffected races exact lock.",
    attribution="Prior weak penalty to lock in maiden only; whole-population denominators, pooled group calibration decomposition. Split runners by prior win rank, experience, outcome and group.",
    redistribution="Peers only: logistic offsets for past paid events, common or independent slopes. Reweight the existing signed positive and negative transfers separately. Two-start runners exact. Intensities .5, 1, 2.",
    simultaneous="Independent horse-level likelihood on 4 exclusive bins, two/peer effects, shared or separate, rebalance after fit.",
    podium="Exact probability for every ordered podium of distinct runners, offset fitted to reproduce locked marginals, joint likelihood. Core/full, shared/separate, penalty .12/.48. Train on all maiden or eligible fields. Evaluate 10/25/50% blend.",
    rule="Strict 4 metrics vs incumbent and lock in each of 2018, 2019-21, 2022-23 and 2024+. Also 2022-25, recent year and 2026H1 exclusion. Reused dates, no deployment.",
)


def active(z):
    return z.groupby("race_id").two.transform("max").eq(1).to_numpy()


def panel(parent):
    z = pd.read_parquet(pool.OUT / "panel.parquet")
    blocks = []
    for day, _, _, _, test in inp.old.folds(z, 2016):
        fold = parent["folds"][day]
        feed = test[h.FEED]
        _, ranks = gate.forecasts(feed, fold["fits"], {LOCK: fold["config"][LOCK]})
        sub = test[test.op.eq(0)].copy()
        sub[BASE] = ranks[LOCK][test.op.eq(0)]
        sub[OLD] = ranks["locked"][test.op.eq(0)]
        blocks.append(sub)
    z = pd.concat(blocks, ignore_index=True)
    z["small"] = z.groupby("race_id").two.transform("size").lt(8)
    rank = z.groupby("race_id").weak1.rank(method="min", ascending=False)
    z["midprob"] = rank.between(4, 7).astype(float)
    z["topprob"] = rank.le(3).astype(float)
    z["logwin"] = np.log(z.fixed1)
    z["gap"] = z.fixed1 - z.groupby("race_id").fixed1.transform("max")
    z["two_gap"] = z.two * z.idm_gap
    z["two_clock"] = z.two * z.last_clock
    z["two_prob"] = z.two * z.logwin
    z["one_mid"] = z.one * z.midprob
    z["mid_gap"] = z.midprob * z.idm_gap
    return z


def logit_fit(z, x, separate):
    base = h.paid(z[BASE].to_numpy(float), z.small.to_numpy())
    offset = logit(base)
    truth = z[n.EVENTS].to_numpy(float)
    shape = (x.shape[1], 3 if separate else 1)

    def loss(v):
        scores = offset + x @ v.reshape(shape)
        diff = expit(scores) - truth
        if not separate:
            diff = diff.sum(1, keepdims=True)
        grad = x.T @ diff / len(z)
        val = (np.logaddexp(0, scores) - scores * truth).sum() / len(z)
        return val + 0.06 * (v @ v), grad.ravel() + 0.12 * v

    coef, grad = pool.optimize(loss, np.zeros(np.prod(shape)))
    return dict(beta=coef.reshape(shape).tolist(), gradient=grad, rows=len(z))


def train(learn):
    models = {}
    for scope in ["all", "active"]:
        z = learn if scope == "all" else learn[active(learn)]
        z = z.copy()
        z[inp.RANK] = z[BASE].to_numpy()
        card = joint.Podium(z.race_id)
        offset = card.anchor(z[BASE].to_numpy(float))
        for names, cols in [("core", CORE), ("full", FULL)]:
            spec = h.spec(z, cols)
            x = n.matrix(z, spec)
            for kind, basis in pool.BASIS.items():
                tag = f"{scope}_{names}_{kind}"
                for strength in [0.12, 0.48]:
                    fit = card.fit(
                        x, offset, z[inp.LABEL].to_numpy(float), basis[:, :3], strength
                    )
                    models[f"joint_{tag}_{int(strength * 100)}"] = dict(
                        scaler=spec, **fit
                    )
                if scope == "active":
                    models[f"paired_{tag}"] = dict(scaler=spec, **pool.fit(z, x, kind))
            if scope == "active":
                peers = z[z.two.eq(0)]
                peer_spec = h.spec(peers, cols)
                for method in ["common", "separate"]:
                    models[method + "_" + names] = dict(
                        scaler=peer_spec,
                        **logit_fit(
                            peers, n.matrix(peers, peer_spec), method == "separate"
                        ),
                    )
    return models


def redistribute(feed, card, signal, strength):
    small = feed.small.to_numpy()
    fixed = h.paid(feed[BASE].to_numpy(float), small)
    weak = h.paid(feed[OLD].to_numpy(float), small)
    peer = feed.two.eq(0).to_numpy()
    shift = np.where(peer[:, None], fixed - weak, 0.0)
    out = np.zeros_like(shift)
    for direction in [1, -1]:
        quantity = np.maximum(0.0, direction * shift)
        w = quantity * np.exp(np.clip(direction * strength * signal, -4, 4))
        total = card.sum(w)
        ratio = np.divide(
            card.sum(quantity), total, out=np.zeros_like(total), where=total > 0
        )
        out += direction * w * ratio[card.index]
    change = out - shift
    change[small, 2] = change[small, 1]
    # A single step size per field preserves event totals, order and positivity.
    mass = n.mass(fixed)
    loss = mass - n.mass(fixed + change)
    cap = np.divide(0.999 * mass, loss, out=np.ones_like(mass), where=loss > 0)
    scale = np.minimum.reduceat(np.minimum(1, cap.min(1)), card.first)
    result = fixed + change * scale[card.index, None]
    np.testing.assert_array_equal(result[~peer], fixed[~peer])
    return result


def predict(feed, models, validate=False):
    assert not set(feed) & set(n.EVENTS + ["top3"])
    card = joint.Podium(feed.race_id)
    base = feed[BASE].to_numpy(float)
    small = feed.small.to_numpy()
    fixed = h.paid(base, small)
    offset = card.anchor(base)
    if validate:
        card.validate(offset)
    results = {}
    for key, model in models.items():
        score = n.matrix(feed, model["scaler"]) @ model["beta"]
        if key.startswith(("common", "separate")):
            for intensity in [0.5, 1, 2]:
                results[f"{key}_{int(intensity * 100)}"] = redistribute(
                    feed, card, score, intensity
                )
            continue
        if key.startswith("joint"):
            _, marginal = card.marginal(offset + score)
            pred = marginal.cumsum(1)
            if validate and key == "joint_all_full_multi_12":
                card.validate(offset + score)
        else:
            pred = n.balance(base, score, feed.race_id)
        step = h.paid(pred, small) - fixed
        for pct in [10, 25, 50]:
            results[f"{key}_{pct}"] = fixed + pct / 100 * step
    for arr in results.values():
        assert (np.diff(arr, axis=1) >= 0).all() and arr.min() > 0 and arr.max() < 1
        np.testing.assert_allclose(card.sum(arr - fixed), 0, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(arr[small, 1], arr[small, 2])
    return results


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    parent = c.sealed(c.read(gate.OUT / "report.json"), "report_sha")
    assert parent["report_sha"] == PLAN["parent"] and parent["odds_invariant"]
    assert parent["code"] == c.file_sha(gate.__file__) and parent["sha"] == c.file_sha(
        gate.OUT / "predictions.npz"
    )
    meta = c.sealed(c.read(pool.OUT / "inputs.json"), "input_sha")
    assert meta["sha"] == c.file_sha(pool.OUT / "panel.parquet")
    z = panel(parent)
    with np.load(gate.OUT / "predictions.npz") as saved:
        arrays = {"locked": saved[LOCK], "previous": saved["locked"]}
    ref = (
        pd.read_parquet(pool.OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    maiden = ref.op.eq(0).to_numpy()
    use = maiden & active(ref)
    ev = z[z.race_date.ge("2018")].reset_index(drop=True)
    pd.testing.assert_frame_equal(ev[n.K], ref.loc[maiden, n.K].reset_index(drop=True))
    for name, cols in [("locked", BASE), ("previous", OLD)]:
        np.testing.assert_array_equal(
            h.paid(ev[cols].to_numpy(float), ev.small.to_numpy()), arrays[name][maiden]
        )
    parts, folds = {}, {}
    cols = ["race_id", "small", *BASE, *OLD, *FULL]
    assert not any("odds" in name for name in cols)
    for day, start, end, learn, test in inp.old.folds(z):
        models = train(learn)
        feed = test.loc[active(test), cols]
        pred = predict(feed, models, True)
        check = predict(feed.assign(**h.t.h.PROBE), models)
        for key, arr in pred.items():
            np.testing.assert_array_equal(check[key], arr)
            parts.setdefault(key, []).append(arr)
        folds[day] = dict(
            start=start,
            cutoff=end,
            last=learn.race_date.max(),
            first=test.race_date.min(),
            rows=len(learn),
            races=learn.race_id.nunique(),
            models=models,
        )
        print(day, len(pred), flush=True)
    for key, parts_k in parts.items():
        a = arrays["locked"].copy()
        a[use] = np.vstack(parts_k)
        np.testing.assert_array_equal(a[~use], arrays["locked"][~use])
        arrays[key] = a
    np.savez(OUT / "predictions.npz", **arrays)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                plan=PLAN,
                code=c.file_sha(__file__),
                joint=c.file_sha(joint.__file__),
                folds=folds,
                sha=c.file_sha(OUT / "predictions.npz"),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
