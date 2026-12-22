"""Compare sealed forecasts on all cards, frozen groups, and guarded runners."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_guard as model
from . import hurdle_pool_scores as prev
from . import hurdle_promotion_scores as market_scores
from . import hurdle_podium_scores as podium

OUT, b, c, n, s = model.OUT, model.b, model.c, model.n, prev.s
KEYS, PERIODS, history = prev.KEYS, [*prev.PERIODS, "since_2022"], prev.history


def periods(frame):
    yield from history.prior.periods(frame)
    yield "since_2022", frame[frame.race_date.ge("2022")]


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (s.DOCS / ("hurdle-guard-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def load():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(model.__file__) and proof[
        "fits_code"
    ] == c.file_sha(model.h.__file__)
    assert proof["plan"] == model.h.PLAN == c.read(OUT / "plan.json")
    assert proof["sha"] == c.file_sha(OUT / "predictions.npz") and proof[
        "history"
    ] == c.file_sha(OUT / "history.parquet")
    parent, prices, frozen = prev.load()
    assert parent["report_sha"] == proof["parent"] and proof["odds_invariant"]
    return proof, prices, frozen


def panel():
    return (
        pd.read_parquet(prev.OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )


def subsets(z):
    two = z.jump_starts.eq(2)
    target = two & z.promoted.eq(1) & z.middle.eq(1)
    race = target.groupby(z.race_id).transform("any")
    return {
        k: v.to_numpy()
        for k, v in dict(
            two=two,
            protected=target,
            peers=two & race & ~target,
            others=race & ~two,
            remaining=two & ~target,
            maiden=two & z.op.eq(0),
            open=two & z.op.eq(1),
            target_card=race,
        ).items()
    }


def summary(d):
    verdict = d[["model", "method"]].drop_duplicates().set_index("model")
    required = list(s.SCOPES)
    for prefix, label in [("", "base"), ("delta_", "locked"), ("old_", "previous")]:
        for cols, tag in [(KEYS, ""), (KEYS[:3], "prob_")]:
            valid = d[[prefix + k for k in cols]].lt(-1e-12).all(axis=1)
            tab = d.assign(valid=valid).pivot(
                index="model", columns="period", values="valid"
            )[PERIODS]
            tab["blocks"] = tab[required].all(axis=1)
            verdict = verdict.join(tab.add_prefix(label + "_" + tag))
    verdict["eligible"] = verdict.base_blocks & verdict.locked_blocks
    return verdict.reset_index()


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = load()
    z = panel()
    ref = pd.read_parquet(podium.OUT / "anchor.parquet")
    pd.testing.assert_frame_equal(
        ref[n.K + n.EVENTS + model.inp.BASE], z[n.K + n.EVENTS + model.inp.BASE]
    )
    _, market = s.rs.cohorts_for(ref, prices, frozen, True)
    marks = (
        z[n.K]
        .merge(
            market[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one"
        )
        .market_group.fillna("absent")
        .to_numpy()
    )
    with np.load(OUT / "predictions.npz") as pred:
        names = [
            "incumbent",
            "locked",
            "previous",
            *sorted(set(pred.files) - {"locked", "previous"}),
        ]
        prob = np.stack(
            [z[model.inp.BASE].to_numpy(float), *(pred[key] for key in names[1:])]
        )
    np.testing.assert_array_equal(prob[2], ref[b.NEW])
    groups = subsets(z)
    rows, focus, detail = [], [], []
    for period, a in periods(ref):
        idx = a.index.to_numpy()
        f = prob[:, idx]
        y = a[n.EVENTS].to_numpy(float)
        m = marks[idx]
        metrics = np.column_stack(
            [
                -np.log(f[:, y[:, 0] == 1, 0]).mean(1),
                ((f[:, :, 1:] - y[:, 1:]) ** 2).mean(1),
                market_scores.calibration(f, y, m),
            ]
        )
        if period in PERIODS:
            for label, mask in groups.items():
                sel = mask[idx]
                if sel.any():
                    focus.extend(
                        prev.subset(names, period, label, f[:, sel], y[sel], m[sel])
                    )
            for g in market_scores.GROUPS:
                sel = m == g
                actual = y[sel].mean(0)
                means = f[:, sel].mean(1)
                for j, name in enumerate(names):
                    for k, metric in enumerate(n.EVENTS):
                        detail.append(
                            dict(
                                period=period,
                                model=name,
                                group=g,
                                metric=metric,
                                rows=sel.sum(),
                                actual=actual[k],
                                forecast=means[j, k],
                                error_pp=100 * abs(means[j, k] - actual[k]),
                            )
                        )
        counts = dict(
            rows=len(a),
            races=a.race_id.nunique(),
            market_races=a.loc[m != "absent", "race_id"].nunique(),
        )
        for j, name in enumerate(names[1:], 1):
            change = np.max(abs(f[j] - f[1]), axis=1) > 1e-12
            raw = (
                name.rsplit("_", 1)[0] if name.endswith(("_field", "_peers")) else name
            )
            r = 1 if name.startswith("restore") else names.index(raw)
            row = dict(
                model=name,
                period=period,
                method=name.split("_")[0],
                **counts,
                affected=a.loc[change, "race_id"].nunique(),
                protected_changed=int((change & groups["protected"][idx]).sum()),
                unprotected=names[r],
            )
            for k, key in enumerate(KEYS):
                row[key] = metrics[j, k] - metrics[0, k]
                row["delta_" + key] = metrics[j, k] - metrics[1, k]
                row["old_" + key] = metrics[j, k] - metrics[2, k]
                row["guard_" + key] = metrics[j, k] - metrics[r, k]
                row[key + "_new"] = metrics[j, k]
                row[key + "_base"] = metrics[0, k]
            rows.append(row)
    d = pd.DataFrame(rows)
    prior = pd.read_csv(prev.OUT / "metrics.csv")
    for name, old in [("locked", model.h.LOCK), ("previous", "anchor")]:
        expected = prior[prior.model.eq(old)].set_index("period")
        np.testing.assert_allclose(
            d[d.model.eq(name)].set_index("period").loc[expected.index, KEYS],
            expected[KEYS],
            atol=1e-12,
            rtol=0,
        )
    verdict = summary(d)
    rates = [
        dict(day=day, experience=exp, **info)
        for day, fold in proof["folds"].items()
        if "rates" in fold
        for exp, info in fold["rates"].items()
    ]
    files = {
        k: save(k, v)
        for k, v in dict(
            metrics=d, focus=focus, market=detail, decisions=verdict, rates=rates
        ).items()
    }
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(files=files, code=c.file_sha(__file__), report=proof["report_sha"]),
            "evaluation_sha",
        ),
    )
    print(
        verdict.groupby("method")[
            [
                "base_blocks",
                "locked_all",
                "locked_main",
                "locked_2022-25",
                "locked_latest_year",
                "locked_prob_blocks",
                "locked_blocks",
                "eligible",
            ]
        ]
        .sum()
        .to_string()
    )
    print(
        verdict[
            verdict.locked_all & verdict["locked_2022-25"] & verdict.locked_main
        ].model.tolist()
    )


if __name__ == "__main__":
    run()
