"""Re-fit the locked hurdle mix and compare continuation and growth on third starts."""

from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from . import hurdle_replay as r

c, n, t, m, tr = r.c, r.n, r.t, r.m, r.tr
OUT = r.OUT.with_name("rolling-hurdle-sustain-v1")
BASE = tr.inp.BASE
GROW = [
    "speed_trend",
    "par_trend",
    "adj_change",
    "margin_change",
    "kick_change",
    "finish_support",
    "joint",
    "discord",
]
REPEAT = [
    "worst",
    "spread",
    "both_fast",
    "support",
    "speed_recent",
    "par_recent",
    "adj_last",
    "margin_last",
    "kick_last",
    "same_venue",
    "trip_shift",
    "field_idm_gap",
    "joint",
    "discord",
]
DESIGNS = {
    "fixed": BASE,
    "growth": GROW,
    "augmented": BASE + GROW[2:],
    "repeat": BASE + ["worst", "spread", "both_fast", "support", "joint", "discord"],
}
MODES = [*DESIGNS, "sustain", "agreement", "hybrid", "sustain_place", "growth_place"]
PLAN = dict(
    ref=c.file_sha(r.__file__),
    features=DESIGNS,
    continuation=REPEAT,
    arms=MODES,
    ages="2018-26 Jan/Jul refit both populations and promotion, 3y through D-8, D-7 past runs. Recompute promotion multipliers from prior OOF including 2016-17 initial history. No odds.",
    frozen="Lower 75%, all 25%. Maiden near redistribution of 3 outcomes, promotion near win with original OOF scaling. Each variant also stops promotion.",
    sustain="Preceding maiden jump above field median. Logistic fit for third start beating median again incl DNF as failure. Multiply positive score by probability. Agreement keeps positive score when both trends positive, halves otherwise including missing trend. Apply gates only to lower IDM with fast last jump.",
    growth="Maiden third start: shared rank offsets fit on two-start growth alone, base plus growth, repeat and hybrid (augmented gated by persistence). Place-only controls keep existing win/top2.",
    gate="Require all four errors lower than incumbent separately 2018, 2019-21, 2022-23, 2024+. Compare to frozen, 2022-25, 2024-25, excluding 2026H2 and latest year. Previously used dates. No activation.",
)


def panel():
    proof = c.sealed(c.read(r.OUT / "report.json"), "report_sha")
    assert proof["code"] == PLAN["ref"] and proof["odds_invariant"]
    assert proof["inputs"] == c.file_sha(tr.OUT / "panel.parquet")
    for k in ["both", "promotion"]:
        assert proof["files"][k] == c.file_sha(r.OUT / (k + ".parquet"))
    z = pd.read_parquet(tr.OUT / "panel.parquet")
    z["joint"] = np.minimum(z.speed_trend, z.par_trend)
    z["discord"] = (z.speed_trend - z.par_trend).abs()
    return z


def target(z):
    return z.jump_starts.eq(2) & z.op.eq(0) & z.speed_recent.gt(0)


def continuation(train):
    sample = train[target(train)]
    assert len(sample) > 0 and sample.next_fast.notna().all()
    fit = tr.spec(sample, REPEAT)
    x = n.matrix(sample, fit)
    y = sample.next_fast.to_numpy(float)
    prior = y.mean()
    assert 0 < prior < 1
    pen = np.r_[0.0, np.full(x.shape[1] - 1, n.L2)]

    def eq(b):
        p = expit(x @ b)
        return x.T @ (p - y) / len(y) + pen * b, x.T @ (
            (p * (1 - p))[:, None] * x
        ) / len(y) + np.diag(pen)

    opt = root(eq, np.r_[logit(prior), np.zeros(x.shape[1] - 1)], jac=True, method="lm")
    assert opt.success and abs(opt.fun).max() < 1e-8
    return dict(**fit, beta=opt.x.tolist(), prior=float(prior))


def train(z):
    fits = {"prob": continuation(z)}
    for pop in ["lower", "all"]:
        active = m.prev.eligible(z, pop)
        maiden = z[active & z.op.eq(0)]
        fits[pop] = {k: tr.shared(maiden, cols) for k, cols in DESIGNS.items()}
        fits[pop]["promoted"] = tr.shared(z[active & z.promoted.eq(1)], BASE)
    return fits


def forecasts(feed, fits):
    assert not set(feed) & set(n.EVENTS + ["top3", "next_fast"])
    raw = feed[n.H].to_numpy(float)
    sizes, _, _ = m.structure(feed, "all")
    small = np.repeat(sizes < 8, sizes)
    base = raw.copy()
    base[small, 2] = base[small, 1]
    fast = target(feed).to_numpy()
    prob = np.ones(len(feed))
    prob[fast] = expit(n.matrix(feed[fast], fits["prob"]) @ fits["prob"]["beta"])
    gate = fast & m.prev.eligible(feed, "lower").to_numpy()
    agree = np.where(feed.joint.gt(0), 1.0, 0.5)
    mix = {}
    for pop, weight in [("lower", 0.75), ("all", 0.25)]:
        a = m.prev.eligible(feed, pop).to_numpy()
        maiden = a & feed.op.eq(0).to_numpy()
        promo = a & feed.promoted.eq(1).to_numpy()
        active = maiden | promo

        def score(mask, fit):
            return m.design(feed, mask, fit) @ fit["beta"]

        op = score(promo, fits[pop]["promoted"])
        models = {k: score(maiden, fits[pop][k]) for k in DESIGNS}
        for k, src, factor in [
            ("sustain", "fixed", prob),
            ("agreement", "fixed", agree),
            ("hybrid", "augmented", prob),
        ]:
            signal = models[src]
            models[k] = signal * np.where(gate & (signal[:, 0] > 0), factor, 1)[:, None]
        for k, signal in models.items():
            trial = n.balance(raw, signal + op, feed.race_id)
            trial[small, 2] = trial[small, 1]
            trial = tr.compatible(base, trial, sizes)
            trial = tr.allocate(base, trial, sizes, active, "near")
            changed = r.balance(base, trial, active, sizes, "both")
            if k == "fixed":
                mix["op"] = mix.get("op", 0) + weight * trial
            mix[k] = mix.get(k, 0) + weight * changed
    for src in ["sustain", "growth"]:
        fixed = mix["fixed"]
        new = fixed.copy()
        new[~small, 2] = mix[src][~small, 2]
        mix[src + "_place"] = m.ordered(fixed, new, sizes)[0]
    return base, mix, prob


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert PLAN == c.read(OUT / "plan.json")
    z = panel()
    pins = {}
    _, hist = m.prev.inp.data(pins)
    # The realized third-start clock is a label only. Never pass this to forecast.
    clock = hist[n.K + ["clock_edge", "done"]].copy()
    clock["next_fast"] = (
        clock.clock_edge.gt(0)
        .astype(float)
        .where(clock.clock_edge.notna() | clock.done.eq(0), np.nan)
    )
    z = z.join(clock.set_index(n.K)[["next_fast"]], on=n.K, validate="one_to_one")
    assert z.loc[target(z), "next_fast"].notna().all()
    past = []
    parts, folds, aux = {}, {}, []
    cols = list(dict.fromkeys(r.COLS + REPEAT + GROW))
    assert not any("odds" in key for key in cols)
    stamps = z.race_date.map(t.h.study.prior._anchor)
    for day in [date(y, mo, 1) for y in range(2016, 2027) for mo in [1, 7]]:
        start = str(day.replace(year=day.year - 3))
        end = str(day - timedelta(days=8))
        learn = z[z.race_date.between(start, end)]
        test = z[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= end < test.race_date.min()
        fits = train(learn)
        fold = folds[str(day)] = dict(
            start=start, cutoff=end, last=learn.race_date.max(), fits=fits
        )
        feed = test[cols]
        base, mix, prob = forecasts(feed, fits)
        _, probe, pr = forecasts(feed.assign(**t.h.PROBE), fits)
        np.testing.assert_array_equal(prob, pr)
        for k, v in mix.items():
            np.testing.assert_array_equal(v, probe[k])
        sizes, active, _ = m.structure(feed, "all")
        race_op = feed.op.groupby(feed.race_id).transform("max").fillna(-1).to_numpy()
        maiden = race_op == 0
        promo = feed.promoted.eq(1).groupby(feed.race_id).transform("any").to_numpy()
        assert not (maiden & promo).any()
        if day.year >= 2018:
            history = pd.concat(past, ignore_index=True)
            history = history[history.race_date.between(start, end)]
            factors = r.fit_scale(history)
            fold["promo_scale"] = factors
            adjusted = r.scale(
                base,
                mix["op"],
                sizes,
                race_op,
                {"promotion": factors, "maiden": [1] * 3},
                "promotion",
            )
            block = test[n.K + n.EVENTS].copy()
            block[["base_" + key for key in n.EVENTS]] = base
            mask = target(test)
            aux.append(
                test.loc[mask, n.K + ["next_fast"]].assign(
                    estimate=prob[mask], prior=fits["prob"]["prior"]
                )
            )
            for key in MODES:
                for stop in [False, True]:
                    a = np.where(maiden[:, None], mix[key], base if stop else adjusted)
                    r.validate(base, a, sizes, ~(maiden | promo))
                    b = block.copy()
                    b[["new_" + k for k in n.EVENTS]] = a
                    parts.setdefault(key + ("_stop" if stop else ""), []).append(b)
        log = test[["race_id", "race_date", *n.EVENTS]].copy()
        log[["b0", "b1", "b2"]] = base
        log[["d0", "d1", "d2"]] = mix["op"] - base
        past.append(log.assign(large=np.repeat(sizes >= 8, sizes))[promo])
        print(day, flush=True)
    ref = pd.read_parquet(r.OUT / "both.parquet")
    opref = pd.read_parquet(r.OUT / "promotion.parquet")
    fields = (
        z.op.eq(0)
        .groupby(z.race_id)
        .transform("any")[z.race_date.ge("2018")]
        .to_numpy()
    )
    new_cols = ["new_" + k for k in n.EVENTS]
    pd.testing.assert_frame_equal(
        ref.drop(columns=new_cols), opref.drop(columns=new_cols), check_exact=True
    )
    ref.loc[~fields, new_cols] = opref.loc[~fields, new_cols].to_numpy()
    files = {}
    for name, blocks in {**parts, "continuation": aux}.items():
        df = pd.concat(blocks, ignore_index=True)
        if name == "fixed":
            pd.testing.assert_frame_equal(
                df[n.K + n.EVENTS],
                ref[n.K + n.EVENTS],
                check_dtype=False,
                check_exact=True,
            )
            np.testing.assert_allclose(
                df[new_cols + ["base_" + k for k in n.EVENTS]],
                ref[new_cols + ["base_" + k for k in n.EVENTS]],
                rtol=0,
                atol=1e-12,
            )
        path = OUT / (name + ".parquet")
        df.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                plan=PLAN,
                pins=pins,
                code=c.file_sha(__file__),
                prior=c.file_sha(r.OUT / "report.json"),
                features=cols,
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
