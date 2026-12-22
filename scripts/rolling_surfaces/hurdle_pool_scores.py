"""Score sealed all-experience forecasts against both controls and matched two-only fits."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_pool as model
from . import hurdle_podium_scores as prev

OUT, b, c, n, s = model.OUT, model.b, model.c, model.n, prev.s
KEYS, PERIODS, history = prev.KEYS, prev.PERIODS, prev.history


def save(key, rows):
    path = OUT / (key + ".csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    (s.DOCS / ("hurdle-pool-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def load():
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    meta = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert report["code"] == c.file_sha(model.__file__) and report["odds_invariant"]
    assert report["inputs"] == meta["input_sha"] and meta[
        "plan"
    ] == model.inp.PLAN == c.read(OUT / "plan.json")
    assert meta["code"] == c.file_sha(model.inp.__file__) and meta["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    assert report["sha"] == c.file_sha(OUT / "predictions.npz")
    parent, prices, frozen = prev.load()
    assert meta["previous"] == parent["input_sha"]
    return report, prices, frozen


def decide(d):
    out = d[["model", "method"]].drop_duplicates().set_index("model")
    for prefix, label in [("", "base"), ("delta_", "anchor"), ("matched_", "two")]:
        cols = [prefix + k for k in KEYS]
        passed = d[cols].lt(-1e-12).all(axis=1)
        pivot = d.assign(passed=passed).pivot(
            index="model", columns="period", values="passed"
        )[PERIODS]
        pivot["blocks"] = pivot[list(s.SCOPES)].all(axis=1)
        out = out.join(pivot.add_prefix(label + "_"))
    out["eligible"] = out.anchor_blocks & out.base_blocks
    return out.reset_index()


def reference(name):
    if name == "anchor":
        return name
    method, features, weight = name.rsplit("_", 2)
    kind = "shared" if method.endswith("shared") else "multi"
    return f"two_{kind}_{features}_{weight}"


def subset(names, period, label, f, y, m):
    losses = ((f - y) ** 2).mean(1)
    total = f.sum(1)
    truth = y.sum(0)
    gaps = prev.prev.calibration(f, y, m)
    for j, name in enumerate(names):
        row = dict(
            model=name,
            period=period,
            group=label,
            rows=len(y),
            higher=(m == "model_higher").sum(),
            lower=(m == "model_lower").sum(),
            market_pp=gaps[j],
            delta_market_pp=gaps[j] - gaps[1],
        )
        for k, key in enumerate(n.EVENTS):
            row["actual_" + key] = truth[k]
            row["expected_" + key] = total[j, k]
            row["brier_" + key] = losses[j, k]
            row["delta_" + key] = losses[j, k] - losses[1, k]
        yield row


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = load()
    z = (
        pd.read_parquet(OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    ref = pd.read_parquet(prev.OUT / "anchor.parquet")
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
        names = ["incumbent", "anchor", *sorted(set(pred.files) - {"anchor"})]
        prob = np.stack(
            [z[model.inp.BASE].to_numpy(float), *(pred[key] for key in names[1:])]
        )
    np.testing.assert_array_equal(prob[1], ref[b.NEW].to_numpy())
    two = z.jump_starts.eq(2).to_numpy()
    op = z.promoted.eq(1).to_numpy()
    mid = z.middle.eq(1).to_numpy()
    groups = dict(
        two=two, promo=op & two, mid=mid & two, intersection=op & two & mid, rivals=~two
    )
    rows, focus, details = [], [], []
    for period, a in history.prior.periods(ref):
        idx = a.index.to_numpy()
        f = prob[:, idx]
        y = a[n.EVENTS].to_numpy(float)
        m = marks[idx]
        metrics = np.column_stack(
            [
                -np.log(f[:, y[:, 0] == 1, 0]).mean(1),
                ((f[:, :, 1:] - y[:, 1:]) ** 2).mean(1),
                prev.prev.calibration(f, y, m),
            ]
        )
        if period in PERIODS:
            for label, mask in groups.items():
                sel = mask[idx]
                focus.extend(subset(names, period, label, f[:, sel], y[sel], m[sel]))
            for g in prev.prev.GROUPS:
                sel = m == g
                actual = y[sel].mean(0)
                means = f[:, sel].mean(1)
                for j, name in enumerate(names):
                    for k, metric in enumerate(n.EVENTS):
                        details.append(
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
            matched = reference(name)
            r = names.index(matched)
            method = name.rsplit("_", 2)[0]
            row = dict(
                model=name, period=period, method=method, reference=matched, **counts
            )
            for k, key in enumerate(KEYS):
                row[key] = metrics[j, k] - metrics[0, k]
                row["delta_" + key] = metrics[j, k] - metrics[1, k]
                row["matched_" + key] = metrics[j, k] - metrics[r, k]
                row[key + "_new"] = metrics[j, k]
                row[key + "_base"] = metrics[0, k]
            rows.append(row)
    d = pd.DataFrame(rows)
    old = (
        pd.read_csv(prev.OUT / "metrics.csv")
        .query("model=='anchor'")
        .set_index("period")
    )
    np.testing.assert_allclose(
        d[d.model.eq("anchor")].set_index("period").loc[old.index, KEYS],
        old[KEYS],
        atol=1e-12,
        rtol=0,
    )
    verdict = decide(d)
    files = {
        key: save(key, data)
        for key, data in dict(
            metrics=d, focus=focus, market=details, decisions=verdict
        ).items()
    }
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(files=files, code=c.file_sha(__file__), training=proof["report_sha"]),
            "evaluation_sha",
        ),
    )
    print(
        verdict.groupby("method")[
            [
                "anchor_all",
                "anchor_2022-25",
                "anchor_main",
                "anchor_latest_year",
                "anchor_blocks",
                "eligible",
            ]
        ]
        .sum()
        .to_string()
    )
    print(
        verdict[
            verdict.anchor_all & verdict["anchor_2022-25"] & verdict.anchor_main
        ].model.tolist()
    )


if __name__ == "__main__":
    run()
