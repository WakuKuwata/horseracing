"""Class-specific jump replays with rolling, out-of-fold calibration."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_guard as prior

h, n, inp, c, pool = prior.h, prior.n, prior.inp, prior.c, prior.pool
OUT = prior.OUT.with_name("rolling-hurdle-class-v1")
BASIC = [
    "idm_gap",
    "opp_step",
    "best_step",
    "open_form",
    "last_margin",
    "last_clock",
    "closing",
    "log_rest",
]
WIN = ["last_margin", "last_clock", "closing", "last_late"]
RIVALS = ["opp_step", "best_step", "form_step", "proven_step"]
CROSS = {a + "_by_" + b: (a, b) for a in WIN for b in RIVALS}
DESIGNS = dict(
    split=BASIC,
    main=list(dict.fromkeys(BASIC + WIN + RIVALS)),
    margin=list(dict.fromkeys(BASIC + WIN + RIVALS)) + list(CROSS)[:4],
    style=list(dict.fromkeys(BASIC + WIN + RIVALS)) + list(CROSS),
)
PLAN = dict(
    parent="03e25f85e1306487c273e70eb02011ab7ba286ceef9ce8dead00b82273333275",
    lock="class_both_50",
    previous="locked",
    timing="D-7 JRDB panel. Jan/Jul 3 years through D-8. 2016-17 warm-up on available data. Evaluate 2018 onwards. No current win/place odds.",
    diagnosis="2026H1 vs previous ranking_full_50: race class, exposure, winners and transfers",
    weights="Class-specific rolling OOF Brier of three events after balancing across the entire field; separately also winners NLL + top2/place Brier by event. Piecewise linear probability mix at global/lock/class or anchor/lock/double. Grid step .05, raw and half-shrunk to center, both/maiden/open.",
    specialists="Keep lock; fit separate ridge residuals on OOF two-start promoted vs open veterans. Shared and multinomial. Apply jointly and separately at 25%,50%. Compare interactions on promoted against matching main effects.",
    features=DESIGNS,
    gate="Strict improvement of winner NLL, top2, paid place Brier, frozen market group macro vs incumbent and lock on each of 2018/2019-21/2022-23/2024+. Inspect full, 2022-25, 2026H1, last 12 months, two-start cohorts. Reused history, no deployment.",
)
COLS = ["general", "lock", "custom", "anchor", "double"]


def columns(key):
    return [key + "_" + str(j) for j in range(3)]


def panel(meta):
    z = pd.read_parquet(pool.OUT / "panel.parquet")
    pins = {}
    hist = inp.opp.sources(pins)
    assert pins == meta["pins"]
    q = z[z.jump_starts.eq(2) & z.op.eq(1)]
    take, valid, _ = h.t.i.memory(q, hist, 2)
    assert valid.all() and (take("op")[:, 1] == 0).all()
    np.testing.assert_array_equal(take("op")[:, 0], 1 - q.promoted)
    assert (take("finish_order")[q.promoted.eq(1), 0] == 1).all()
    for k, (a, b) in CROSS.items():
        z[k] = z[a] * z[b]
    z["small"] = z.groupby("race_id").race_id.transform("size").lt(8)
    return z


def ranks(feed, fits):
    two = feed.jump_starts.eq(2).to_numpy()
    raw = feed[inp.RANK].to_numpy(float)
    g, o, m = [h.tilt(feed, fits[key], two) for key in ("global", "open", "maiden")]
    cls = np.where(feed.op.to_numpy(bool)[:, None], o, m)

    def adjusted(x):
        return raw + 0.5 * (n.balance(raw, x, feed.race_id) - raw)

    lock = adjusted(0.5 * g + 0.5 * cls)
    return dict(
        general=adjusted(g),
        lock=lock,
        custom=adjusted(cls),
        anchor=raw,
        double=n.balance(raw, 0.5 * g + 0.5 * cls, feed.race_id),
    )


def slopes(past):
    # Score on complete fields, including the runners paying for redistribution.
    result = {}
    for op in [0, 1]:
        z = past[past.op.eq(op)]
        y = z[n.EVENTS].to_numpy(float)
        small = z.small.to_numpy()

        def get(k):
            return h.paid(z[columns(k)].to_numpy(float), small)

        mid = get("lock")
        for kind, left, right in [
            ("class", "general", "custom"),
            ("strength", "anchor", "double"),
        ]:
            grid = np.arange(-10, 11) / 10
            delta = np.stack([get(left) - mid, get(right) - mid])
            pred = mid + np.abs(grid[:, None, None]) * delta[(grid > 0).astype(int)]
            brier = ((pred - y) ** 2).mean(1)
            loss = brier.copy()
            loss[:, 0] = -np.log(pred[:, y[:, 0] == 1, 0]).mean(1)

            def best(a):
                return float(
                    grid[min(range(len(grid)), key=lambda i: (a[i], abs(grid[i])))]
                )

            result[kind + str(op)] = dict(
                joint=[best(brier.mean(1))] * 3,
                heads=[best(x) for x in loss.T],
                races=z.race_id.nunique(),
                two=int(z.jump_starts.eq(2).sum()),
            )
    return result


def group(z, name):
    return (
        z.jump_starts.eq(2) & z.op.eq(1) & z.promoted.eq(int(name == "promo"))
    ).to_numpy()


def specialists(past):
    allfits = {}
    for name in ["promo", "veteran"]:
        q = past.loc[group(past, name)].copy()
        q[inp.RANK] = q[columns("lock")].to_numpy()
        assert len(q) > 0
        for key, cols in DESIGNS.items():
            if name == "veteran" and key != "split":
                continue
            spec = h.spec(q, cols)
            for kind in ["shared", "multi"]:
                allfits[f"{name}_{key}_{kind}"] = dict(
                    scaler=spec, **pool.fit(q, n.matrix(q, spec), kind)
                )
    return allfits


def predict(z, fits, rates, extra):
    assert not set(z) & set(n.EVENTS + ["top3"])
    sizes, two, _ = h.b.m.structure(z, "all")
    first = sizes.cumsum() - sizes
    small = np.repeat(sizes < 8, sizes)
    d = ranks(z, fits)
    mid = d["lock"]
    p = h.paid(mid, small)
    out = {"locked": p, "previous": h.paid(d["general"], small)}
    for kind, left, right in [
        ("class", "general", "custom"),
        ("strength", "anchor", "double"),
    ]:
        for method in ["joint", "heads"]:
            vals = np.array([rates[kind + str(j)][method] for j in [0, 1]])[
                z.op.to_numpy(int)
            ]
            step = np.where(vals < 0, d[left] - mid, d[right] - mid) * abs(vals)
            step = h.paid(step, small)
            # One common factor per race retains each head total and monotonicity.
            gap = np.diff(p, axis=1)
            shrink = -np.diff(step, axis=1)
            cap = np.divide(
                0.999 * gap, shrink, out=np.ones_like(gap), where=shrink > 0
            )
            mul = np.repeat(
                np.minimum.reduceat(np.minimum(1, cap.min(1)), first), sizes
            )
            for side, sel in [
                ("both", np.ones(len(z), bool)),
                ("maiden", z.op.eq(0).to_numpy()),
                ("open", z.op.eq(1).to_numpy()),
            ]:
                for pct in [50, 100]:
                    out[f"{method}_{kind}_{side}_{pct}"] = (
                        p + step * (mul * sel * pct / 100)[:, None]
                    )
    for kind in ["shared", "multi"]:

        def signal(name, key="split"):
            return h.tilt(z, extra[f"{name}_{key}_{kind}"], group(z, name))

        a, b = signal("promo"), signal("veteran")

        def add(label, score):
            u = h.paid(n.balance(mid, score, z.race_id), small)
            for pct in [25, 50]:
                out[f"{label}_{kind}_{pct}"] = p + pct / 100 * (u - p)

        for label, v in [
            ("split_promo", a),
            ("split_veteran", b),
            ("split_both", a + b),
        ]:
            add(label, v)
        for key in ["main", "margin", "style"]:
            add(f"cross_{key}", signal("promo", key))
    off = ~np.repeat(np.logical_or.reduceat(two, first), sizes)
    for name, arr in out.items():
        np.testing.assert_array_equal(arr[off], p[off])
        np.testing.assert_array_equal(arr[small, 1], arr[small, 2])
        np.testing.assert_allclose(
            np.add.reduceat(arr - p, first, axis=0), 0, rtol=0, atol=1e-10
        )
        assert (np.diff(arr, axis=1) >= 0).all() and arr.min() > 0 and arr.max() < 1
        if name.startswith(("cross", "split")) or "_open_" in name:
            np.testing.assert_array_equal(arr[z.op.eq(0)], p[z.op.eq(0)])
    return d, out


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    parent = c.sealed(c.read(prior.OUT / "report.json"), "report_sha")
    assert parent["report_sha"] == PLAN["parent"] and parent["sha"] == c.file_sha(
        prior.OUT / "predictions.npz"
    )
    assert parent["fits_code"] == c.file_sha(h.__file__) and parent["odds_invariant"]
    info = c.sealed(c.read(pool.OUT / "report.json"), "report_sha")
    meta = c.sealed(c.read(pool.OUT / "inputs.json"), "input_sha")
    assert (
        parent["parent"] == info["report_sha"] and info["inputs"] == meta["input_sha"]
    )
    assert meta["sha"] == c.file_sha(pool.OUT / "panel.parquet")
    z = panel(meta)
    hist, parts, folds = [], {}, {}
    for day, start, end, learn, test in inp.old.folds(z, 2016):
        fits = {
            "global": h.global_rank(learn),
            "open": h.global_rank(learn[learn.op.eq(1)]),
            "maiden": h.global_rank(learn[learn.op.eq(0)]),
        }
        fold = dict(start=start, cutoff=end, last=learn.race_date.max(), fits=fits)
        feed = test[h.FEED + list(CROSS)]
        assert not any("odds" in k for k in feed)
        probe = feed.assign(**h.t.h.PROBE)
        if day >= "2018":
            archived = pd.concat(hist, ignore_index=True)
            past = archived[archived.race_date.between(start, end)]
            assert past.race_date.max() <= end < test.race_date.min()
            rates = slopes(past)
            extra = specialists(past)
            d, out = predict(feed, fits, rates, extra)
            other, check = predict(probe, fits, rates, extra)
            for name, arr in out.items():
                np.testing.assert_array_equal(arr, check[name])
                parts.setdefault(name, []).append(arr)
            fold.update(
                rates=rates,
                extra=extra,
                first_oof=past.race_date.min(),
                last_oof=past.race_date.max(),
            )
        else:
            d, other = ranks(feed, fits), ranks(probe, fits)
        item = test[
            n.K
            + ["jump_starts", "small", *inp.LABEL, "place", *inp.SETS["full"], *CROSS]
        ].copy()
        for key in COLS:
            np.testing.assert_array_equal(d[key], other[key])
            item[columns(key)] = d[key]
        hist.append(item)
        folds[day] = fold
        print(day, flush=True)
    arrays = {k: np.vstack(v) for k, v in parts.items()}
    with np.load(prior.OUT / "predictions.npz") as ref:
        for name in ["locked", "previous"]:
            np.testing.assert_array_equal(
                arrays[name], ref[PLAN["lock" if name == "locked" else "previous"]]
            )
    np.savez(OUT / "predictions.npz", **arrays)
    pd.concat(hist, ignore_index=True).to_parquet(OUT / "history.parquet", index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                plan=PLAN,
                folds=folds,
                sha=c.file_sha(OUT / "predictions.npz"),
                history=c.file_sha(OUT / "history.parquet"),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()
