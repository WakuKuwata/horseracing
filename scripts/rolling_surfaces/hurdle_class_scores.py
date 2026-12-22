"""Score sealed class replays; diagnose class and experience contributions."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_class as model
from . import hurdle_guard_scores as sc
from .hurdle_sustain_robustness import leave_one_out

OUT, c, n, inp, h = model.OUT, model.c, model.n, model.inp, model.h
KEYS = sc.KEYS
PERIODS = [*sc.PERIODS, "2026H1", "2026H2"]


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (sc.s.DOCS / ("hurdle-class-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def load():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(model.__file__) and proof[
        "plan"
    ] == model.PLAN == c.read(OUT / "plan.json")
    assert proof["sha"] == c.file_sha(OUT / "predictions.npz") and proof[
        "history"
    ] == c.file_sha(OUT / "history.parquet")
    parent, prices, frozen = sc.load()
    assert parent["report_sha"] == model.PLAN["parent"] and proof["odds_invariant"]
    return proof, prices, frozen


def score(p, y, m):
    return np.column_stack(
        [
            -np.log(p[:, y[:, 0] == 1, 0]).mean(1),
            ((p[:, :, 1:] - y[:, 1:]) ** 2).mean(1),
            sc.market_scores.calibration(p, y, m),
        ]
    )


def groups(z):
    return dict(
        two=z.jump_starts.eq(2).to_numpy(),
        maiden=(z.op.eq(0) & z.jump_starts.eq(2)).to_numpy(),
        open=(z.op.eq(1) & z.jump_starts.eq(2)).to_numpy(),
        promo=model.group(z, "promo"),
        veteran=model.group(z, "veteran"),
    )


def diagnostic(z, proof, marks, locked, previous):
    # Post-hoc attribution only. Replace the standardized two-start term, not its correlated inputs.
    rows, byrace = [], []
    for stamp, part in z.groupby(z.race_date.map(h.t.h.study.prior._anchor)):
        day = str(stamp)
        fits = proof["folds"][day]["fits"]
        idx = part.index.to_numpy()
        raw = part[inp.RANK].to_numpy(float)
        two = part.jump_starts.eq(2).to_numpy()
        op = part.op.to_numpy(bool)
        small = part.groupby("race_id").race_date.transform("size").lt(8).to_numpy()

        def component(fit):
            spec = fit["scaler"]
            j = spec["features"].index("two") + 1
            x = n.matrix(part, spec)[:, j] * two
            return x[:, None] * np.array(fit["beta"])[j]

        def diff(fn):
            return 0.5 * (
                np.where(op[:, None], fn(fits["open"]), fn(fits["maiden"]))
                - fn(fits["global"])
            )

        full = diff(lambda fit: h.tilt(part, fit, two))
        term = diff(component)
        alt = h.tilt(part, fits["global"], two) + full - term
        counter = h.paid(raw + 0.5 * (n.balance(raw, alt, part.race_id) - raw), small)
        old = previous[idx]
        y = part[n.EVENTS].to_numpy(float)
        m = marks[idx]
        period = day[:4] + ("H1" if day[5:7] == "01" else "H2")
        for name, p in [("locked", locked[idx]), ("neutral_two", counter)]:
            loss = (y - p) ** 2 - (y - old) ** 2
            loss[:, 0] = np.log(old[:, 0] / p[:, 0]) * y[:, 0]
            effect = loss / [y[:, 0].sum(), len(y), len(y)]
            masks = groups(part)
            masks.update(
                all=np.ones(len(part), bool),
                maiden_field=~op,
                open_field=op,
                maiden_other=~op & ~two,
                open_other=op & ~two,
            )
            for key, sel in masks.items():
                if not sel.any():
                    continue
                row = dict(
                    period=period,
                    model=name,
                    group=key,
                    races=part.race_id[sel].nunique(),
                    rows=sel.sum(),
                    market_races=part.race_id[sel & (m != "absent")].nunique(),
                    term=term[sel, 0].mean(),
                    tilt=full[sel, 0].mean(),
                )
                for j, k in enumerate(n.EVENTS):
                    row.update(
                        {
                            k + "_contribution": effect[sel, j].sum(),
                            k + "_previous": old[sel, j].sum(),
                            k + "_new": p[sel, j].sum(),
                            k + "_truth": y[sel, j].sum(),
                            k + "_up": (p[sel, j] > old[sel, j]).sum(),
                            k + "_hits_down": (
                                (p[sel, j] < old[sel, j]) & (y[sel, j] == 1)
                            ).sum(),
                        }
                    )
                if key.endswith("_field") or key == "all":
                    scores = score(np.stack([old[sel], p[sel]]), y[sel], m[sel])
                    for k, v in zip(KEYS, scores[1] - scores[0], strict=True):
                        row["delta_" + k] = v
                rows.append(row)
            if period == "2026H1":
                r = part[["race_date", "race_id", "op", "two"]].copy()
                r[n.EVENTS] = effect
                r = r.groupby(["race_date", "race_id", "op"], as_index=False).sum()
                byrace.append(r.assign(model=name))
    return rows, pd.concat(byrace, ignore_index=True)


def without_first_half(frame):
    # Supplementary sensitivity only. The four decision windows remain unchanged.
    for first in ["2022", "2024"]:
        mask = frame.race_date.ge(first) & ~frame.race_date.between(
            "2026", "2026-06-30"
        )
        yield first + "_except_2026H1", frame.loc[mask]


def sensitivity(names, probs, ref, prices, frozen, metrics):
    samples = {}
    rows = []
    _, market = sc.s.rs.cohorts_for(ref, prices, frozen, True)
    for name in names:
        frame = ref.copy()
        frame[sc.b.NEW] = probs[name]
        _, q = sc.s.rs.cohorts_for(frame, prices, frozen, True)
        pd.testing.assert_frame_equal(
            market[n.K + ["market_group"]], q[n.K + ["market_group"]]
        )
        frame[inp.BASE] = probs["locked"]
        for k in n.EVENTS:
            q["control_corrected_" + k] = market["candidate_corrected_" + k]
        for period, x in sc.periods(frame):
            if period not in [
                "main",
                "2022-25",
                "all",
                "latest_year",
                "since_2022",
                "through_h1",
            ]:
                continue
            y = q[q.race_id.isin(x.race_id)]
            if period not in samples:
                samples[period] = sc.history.samples(x, y)
            delta = sc.s.measures(x, y)
            src = metrics.loc[(name, period)]
            np.testing.assert_allclose(
                [delta[k] for k in KEYS],
                [src["delta_" + k] for k in KEYS],
                rtol=0,
                atol=1e-12,
            )
            ex = leave_one_out(x, y)
            passed = ex[KEYS].lt(-1e-12).all(axis=1)
            changed = x.loc[
                np.max(abs(x[sc.b.NEW].to_numpy() - x[inp.BASE].to_numpy()), axis=1)
                > 1e-12,
                "race_id",
            ].unique()
            rows.append(
                dict(
                    model=name,
                    period=period,
                    **delta,
                    **sc.history.intervals(x, y, samples[period]),
                    affected=len(changed),
                    loo_pass=passed.sum(),
                    affected_pass=passed[ex.race_id.isin(changed)].sum(),
                )
            )
    return rows


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = load()
    z = sc.panel()
    ref = pd.read_parquet(sc.podium.OUT / "anchor.parquet")
    pd.testing.assert_frame_equal(
        ref[n.K + n.EVENTS + inp.BASE], z[n.K + n.EVENTS + inp.BASE]
    )
    with np.load(OUT / "predictions.npz") as data:
        probs = {
            "incumbent": z[inp.BASE].to_numpy(float),
            "locked": data["locked"],
            "previous": data["previous"],
            **{
                k: data[k]
                for k in sorted(data.files)
                if k not in ("locked", "previous")
            },
        }
    ref[sc.b.NEW] = probs["locked"]
    _, market = sc.s.rs.cohorts_for(ref, prices, frozen, True)
    marks = (
        z[n.K]
        .merge(
            market[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one"
        )
        .market_group.fillna("absent")
        .to_numpy()
    )
    diagnosis, byrace = diagnostic(z, proof, marks, probs["locked"], probs["previous"])
    names = list(probs)
    arr = np.stack(list(probs.values()))
    masks = groups(z)
    summary, focus, detail = [], [], []
    for period, a in [*sc.periods(ref), *without_first_half(ref)]:
        idx = a.index.to_numpy()
        y = a[n.EVENTS].to_numpy(float)
        p, m = arr[:, idx], marks[idx]
        losses = score(p, y, m)
        for j, name in enumerate(names[1:], 1):
            change = np.max(abs(p[j] - p[1]), axis=1) > 1e-12
            r = dict(
                model=name,
                method=name.split("_")[0],
                period=period,
                rows=len(a),
                races=a.race_id.nunique(),
                market_races=a.race_id[m != "absent"].nunique(),
                affected=a.race_id[change].nunique(),
            )
            for k, key in enumerate(KEYS):
                r[key + "_new"] = losses[j, k]
                r[key + "_base"] = losses[0, k]
                for t, prefix in enumerate(["", "delta_", "old_"]):
                    r[prefix + key] = losses[j, k] - losses[t, k]
            summary.append(r)
        if period in PERIODS:
            for label, sel in masks.items():
                f = sel[idx]
                if f.any():
                    focus.extend(
                        sc.prev.subset(names, period, label, p[:, f], y[f], m[f])
                    )
            for group in sc.market_scores.GROUPS:
                sel = m == group
                for j, name in enumerate(names):
                    for k, key in enumerate(n.EVENTS):
                        val = p[j, sel, k].mean()
                        actual = y[sel, k].mean()
                        detail.append(
                            dict(
                                model=name,
                                period=period,
                                group=group,
                                metric=key,
                                rows=sel.sum(),
                                forecast=val,
                                actual=actual,
                                error_pp=100 * abs(val - actual),
                            )
                        )
    d = pd.DataFrame(summary)
    old = pd.read_csv(sc.OUT / "metrics.csv")
    for name, other in [
        ("locked", model.PLAN["lock"]),
        ("previous", model.PLAN["previous"]),
    ]:
        expected = old[old.model.eq(other)].set_index("period")
        np.testing.assert_allclose(
            d[d.model.eq(name)].set_index("period").loc[expected.index, KEYS],
            expected[KEYS],
            atol=1e-12,
            rtol=0,
        )
    decision = sc.summary(d)
    rates = [
        dict(day=day, source=key, **info)
        for day, fold in proof["folds"].items()
        for key, info in fold.get("rates", {}).items()
    ]
    files = {
        k: save(k, v)
        for k, v in dict(
            metrics=d,
            decisions=decision,
            focus=focus,
            market=detail,
            rates=rates,
            diagnosis=diagnosis,
            races=byrace,
        ).items()
    }
    print(
        decision.groupby("method")[
            [
                "base_blocks",
                "locked_prob_blocks",
                "locked_blocks",
                "locked_all",
                "locked_main",
                "locked_2022-25",
                "locked_latest_year",
                "eligible",
            ]
        ]
        .sum()
        .to_string(),
        flush=True,
    )
    check = decision[
        decision.locked_all
        | decision.locked_main
        | decision["locked_2022-25"]
        | decision.eligible
    ].model.tolist()
    check = sorted(
        set(
            check
            + [
                "joint_class_both_50",
                "heads_class_both_50",
                "split_both_shared_25",
                "cross_style_shared_25",
            ]
        )
        - {"previous", "locked"}
    )
    files["sensitivity"] = save(
        "sensitivity",
        sensitivity(
            check, probs, ref, prices, frozen, d.set_index(["model", "period"])
        ),
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(code=c.file_sha(__file__), files=files, report=proof["report_sha"]),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
