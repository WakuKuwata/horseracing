"""Prequential class gates and per-group partial pooling for two jump starts."""

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from . import hurdle_shrink as sh

h, inp, n, c, pool, prev = sh.h, sh.inp, sh.n, sh.c, sh.pool, sh.prev
OUT = sh.OUT.with_name("rolling-hurdle-gate-v1")
FIX, WEAK, FREE = "share_fixed", "limit_two_12", "scale_two"
GROUPS = ("maiden", "open", "promo", "veteran")
POLICY = dict(
    parent="17f6d661fd471fe13d0377a20340e75e815115ec0661d2088433aa8a402e2f56",
    lock="refit_limit_two_12",
    previous="locked",
    calendar="OOF from 2016; evaluate 2018 onward. 3 years ended Jan/Jul minus 8 days. No race-day odds.",
    maiden="Fix maiden two term to global or joint fit. OP remains exactly locked.",
    mild="Maiden lambda .03 or .06 with locked OP; .03,.06,.12 with original OP before regularization.",
    gates="Last 2,3,4 distinct nonoverlapping half-years: consensus of shared residual direction, within-half improvement in mean Brier, or both. Default share on missing support. Alternate weak and unpenalized common-scale class fits.",
    adaptive="OOF three-target Brier slope from share to class, clipped to [0,1], weighted n/(n+20/60/120); interpolate score vectors prior to field balancing. Class vs maiden/promo/veteran. Weak/full endpoints.",
    extra="Each version retrains two specialist models on own prequential inputs. 25% probability mix.",
    decision="Lower winner NLL, top2 Brier, paid place Brier, fixed market macro vs incumbent AND lock in each of 2018,2019-21,2022-23,2024+. Also report previous, latest 12mo, 2022-25, exclude 2026H1. Historical re-use, no production write.",
)


def fit_mild(z, glob, lam):
    spec, dx, offset, w, ix, target = sh.class_design(z, glob, "two")

    def loss(beta):
        a = offset + dx @ beta
        diff = beta[ix] - target
        g = 0.12 * beta - dx.T @ (w * expit(-a))
        g[ix] += lam * diff
        return w @ np.logaddexp(0, -a) + 0.06 * (beta @ beta) + 0.5 * lam * (
            diff @ diff
        ), g

    beta, grad = pool.optimize(loss, np.zeros(dx.shape[1]))
    return sh.pack(z, spec, beta, grad)


def train(z):
    glob = h.global_rank(z)
    subs = [z[z.op.eq(k)] for k in (0, 1)]
    shared = sh.joint(subs, glob)
    fits = dict(common={"base": glob})
    for j, group in enumerate(GROUPS[:2]):
        sub = subs[j]
        models = sh.local_models(sub, glob, "two")
        fits[group] = {k: models[k] for k in (FIX, WEAK, FREE)}
        fits[group].update(base=h.global_rank(sub), share_joint=shared[j])
        for lam in [0.03, 0.06]:
            fits[group]["mild" + str(round(lam * 100))] = fit_mild(sub, glob, lam)
    return fits


def beta(fit):
    return fit["beta"][1 + fit["scaler"]["features"].index("two")][0]


def evidence(rows, key):
    if not len(rows):
        return dict(count=0, slope=0.0, residual=0.0, gain=0.0)
    y = rows[n.EVENTS].to_numpy(float)
    small = rows.small.to_numpy(bool)
    a, b = [h.paid(rows[prev.columns(k)].to_numpy(float), small) for k in [FIX, key]]
    err = y - a
    dx = b - a
    den = (dx * dx).sum()
    slope = 0 if den < 1e-18 else float(np.clip((dx * err).sum() / den, 0, 1))
    return dict(
        count=len(y),
        slope=slope,
        residual=float(err.mean()),
        gain=float((err**2 - (y - b) ** 2).mean()),
    )


def strategies(past, fits, day):
    # Restrict to the immediately preceding calendar halves, including empty groups.
    cutoff = pd.Timestamp(day)
    dates = [str((cutoff - pd.DateOffset(months=6 * j)).date()) for j in range(1, 5)]
    configs = {}
    log = []
    for group in GROUPS:
        if past.empty:
            sub = past
        elif group in GROUPS[:2]:
            sub = past[past.op.eq(int(group == "open"))]
        else:
            sub = past[prev.group(past, group)]
        cls = group if group == "maiden" else "open"
        for tag, key in [("weak", WEAK), ("free", FREE)]:
            delta = beta(fits[cls][key]) - beta(fits["common"]["base"])
            agg = evidence(sub, key)

            def add(name, alpha):
                configs.setdefault(name, {})[group] = (key, float(alpha))

            if group in GROUPS[:2]:
                halves = [
                    evidence(sub[sub.half.eq(dt)] if len(sub) else sub, key)
                    for dt in dates
                ]
                for count in [2, 3, 4]:
                    recent = halves[:count]
                    same = all(
                        x["count"] > 0 and x["residual"] * delta > 0 for x in recent
                    )
                    gain = all(x["count"] > 0 and x["gain"] > 0 for x in recent)
                    for rule, allow in [
                        ("sign", same),
                        ("gain", gain),
                        ("both", same and gain),
                    ]:
                        add(f"gate_{rule}_{count}_{tag}", float(allow))
                for dt, item in zip(dates, halves, strict=True):
                    log.append(
                        dict(
                            day=day,
                            group=group,
                            key=key,
                            period=dt,
                            delta=delta,
                            **item,
                        )
                    )
            for prior in [20, 60, 120]:
                alpha = agg["slope"] * agg["count"] / (agg["count"] + prior)
                if group in GROUPS[:2]:
                    add(f"auto_{prior}_{tag}", alpha)
                if group != "open":
                    add(f"triple_{prior}_{tag}", alpha)
            log.append(
                dict(day=day, group=group, key=key, period="window", delta=delta, **agg)
            )
    return configs, log


def forecasts(feed, fits, configs):
    assert not set(feed) & set(inp.LABEL + ["place"])
    static = sh.rankings(feed, fits)
    op = feed.op.to_numpy(bool)
    two = feed.jump_starts.eq(2).to_numpy()
    out = {"locked": static[WEAK], "previous": static["base"]}
    for label, k in [
        ("maiden_fixed", FIX),
        ("maiden_joint", "share_joint"),
        ("mild_03_lock", "mild3"),
        ("mild_06_lock", "mild6"),
        ("mild_03_prior", "mild3"),
        ("mild_06_prior", "mild6"),
        ("mild_12_prior", WEAK),
    ]:
        out[label] = np.where(
            op[:, None],
            out["previous" if label.endswith("_prior") else "locked"],
            static[k],
        )
    raw = feed[inp.RANK].to_numpy(float)
    global_s = h.tilt(feed, fits["common"]["base"], two)
    local = {
        k: np.where(
            op[:, None],
            h.tilt(feed, fits["open"][k], two),
            h.tilt(feed, fits["maiden"][k], two),
        )
        for k in (FIX, WEAK, FREE)
    }
    masks = dict(
        maiden=two & ~op,
        open=two & op,
        promo=prev.group(feed, "promo"),
        veteran=prev.group(feed, "veteran"),
    )
    for label, config in configs.items():
        assert set(config) == (
            {"maiden", "promo", "veteran"}
            if label.startswith("triple")
            else {"maiden", "open"}
        )
        if label.startswith("gate"):
            for group in config:
                assert config[group][1] in (0, 1)

            def select(group):
                key, alpha = config[group]
                return static[key if alpha else FIX]

            out[label] = np.where(op[:, None], select("open"), select("maiden"))
        else:
            score = local[FIX].copy()
            for group, (key, alpha) in config.items():
                sel = masks[group]
                score[sel] += alpha * (local[key][sel] - local[FIX][sel])
            out[label] = raw + 0.5 * (
                n.balance(raw, 0.5 * global_s + 0.5 * score, feed.race_id) - raw
            )
    return static, out


def correct(feed, ranks, specialists):
    sizes, two, _ = h.b.m.structure(feed, "all")
    first = sizes.cumsum() - sizes
    off = ~np.repeat(np.logical_or.reduceat(two, first), sizes)
    small = np.repeat(sizes < 8, sizes)
    op = feed.op.to_numpy(bool)
    out = {}
    for key, mid in ranks.items():
        score = sum(
            h.tilt(feed, specialists[key][g], prev.group(feed, g))
            for g in ["promo", "veteran"]
        )
        p = h.paid(mid, small)
        adj = h.paid(n.balance(mid, score, feed.race_id), small)
        a = p + 0.25 * (adj - p)
        out[key] = a
        np.testing.assert_array_equal(a[off], out["locked"][off])
        np.testing.assert_array_equal(a[small, 1], a[small, 2])
        np.testing.assert_allclose(
            np.add.reduceat(a - out["locked"], first, axis=0), 0, rtol=0, atol=1e-10
        )
        assert (np.diff(a, axis=1) >= 0).all() and a.min() > 0 and a.max() < 1
        if key.startswith(("maiden", "mild")):
            np.testing.assert_array_equal(
                a[op], out["previous" if key.endswith("_prior") else "locked"][op]
            )
    return out


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", POLICY)
    assert c.read(OUT / "plan.json") == POLICY
    parent = c.sealed(c.read(sh.OUT / "report.json"), "report_sha")
    assert parent["report_sha"] == POLICY["parent"] and parent["code"] == c.file_sha(
        sh.__file__
    )
    assert (
        parent["sha"] == c.file_sha(sh.OUT / "predictions.npz")
        and parent["odds_invariant"]
    )
    meta = c.sealed(c.read(pool.OUT / "inputs.json"), "input_sha")
    assert meta["sha"] == c.file_sha(pool.OUT / "panel.parquet")
    z = prev.panel(meta)
    hist, parts, folds, logs = [], {}, {}, []
    for day, start, end, learn, test in inp.old.folds(z, 2016):
        fits = train(learn)
        if hist:
            archive = pd.concat(hist, ignore_index=True)
            past = archive[archive.race_date.between(start, end)]
            assert past.race_date.max() <= end < test.race_date.min()
        else:
            past = pd.DataFrame()
        config, log = strategies(past, fits, day)
        logs.extend(log)
        fold = dict(
            start=start,
            cutoff=end,
            last=learn.race_date.max(),
            fits=fits,
            config=config,
        )
        feed = test[h.FEED]
        probe = feed.assign(**h.t.h.PROBE)
        assert not any("odds" in k for k in feed)
        static, ranks = forecasts(feed, fits, config)
        other, check = forecasts(probe, fits, config)
        for k, a in {**static, **ranks}.items():
            np.testing.assert_array_equal(a, {**other, **check}[k])
        if day >= "2018":
            extra = sh.specialists(past, ranks)
            fold.update(
                extra=extra,
                first_oof=past.race_date.min(),
                last_oof=past.race_date.max(),
            )
            results = correct(feed, ranks, extra)
            repeat = correct(probe, check, extra)
            for k, a in results.items():
                np.testing.assert_array_equal(a, repeat[k])
                parts.setdefault(k, []).append(a)
        item = test.loc[
            test.jump_starts.eq(2),
            n.K
            + [
                "jump_starts",
                "op",
                "promoted",
                "small",
                "place",
                *inp.LABEL,
                *prev.BASIC,
            ],
        ].copy()
        item["half"] = day
        arrays = {**{k: static[k] for k in [FIX, WEAK, FREE]}, **ranks}
        arr = pd.DataFrame(
            np.hstack(list(arrays.values())),
            index=test.index,
            columns=[col for k in arrays for col in prev.columns(k)],
        )
        hist.append(item.join(arr))
        folds[day] = fold
        print(day, len(ranks), flush=True)
    outputs = {k: np.vstack(v) for k, v in parts.items()}
    with np.load(sh.OUT / "predictions.npz") as saved:
        for name in ["locked", "previous"]:
            np.testing.assert_array_equal(
                outputs[name], saved[POLICY["lock" if name == "locked" else "previous"]]
            )
        for name, k in [
            ("maiden_fixed", "refit_share_fixed"),
            ("maiden_joint", "refit_share_joint"),
        ]:
            maiden = z[z.race_date.ge("2018")].op.eq(0).to_numpy()
            np.testing.assert_array_equal(outputs[name][maiden], saved[k][maiden])
    np.savez(OUT / "predictions.npz", **outputs)
    pd.concat(hist, ignore_index=True).to_parquet(OUT / "history.parquet", index=False)
    pd.DataFrame(logs).to_csv(OUT / "evidence.csv", index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                plan=POLICY,
                folds=folds,
                code=c.file_sha(__file__),
                sha=c.file_sha(OUT / "predictions.npz"),
                history=c.file_sha(OUT / "history.parquet"),
                evidence=c.file_sha(OUT / "evidence.csv"),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
