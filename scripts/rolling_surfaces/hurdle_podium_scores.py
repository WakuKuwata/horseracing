"""Sealed out-of-time comparison versus both intersection and live-equivalent."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_podium as model
from . import hurdle_promotion_scores as prev

OUT, b, c, n, s = model.OUT, model.b, model.c, model.n, prev.s
KEYS = prev.KEYS
PERIODS = prev.prev.PERIODS
history = prev.prev.old


def save(key, rows):
    path = OUT / (key + ".csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    (s.DOCS / ("hurdle-podium-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def load():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    meta = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["code"] == c.file_sha(model.__file__) and proof["odds_invariant"]
    assert proof["input_sha"] == meta["input_sha"] and meta[
        "plan"
    ] == model.inp.PLAN == c.read(OUT / "plan.json")
    assert meta["code"] == c.file_sha(model.inp.__file__) and meta["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    assert all(
        sha == c.file_sha(OUT / (key + ".parquet"))
        for key, sha in proof["files"].items()
    )
    parent = c.sealed(c.read(prev.OUT / "audit.json"), "audit_sha")
    assert meta["parent"] == parent["audit_sha"] and parent["files"][
        "sensitivity"
    ] == c.file_sha(prev.OUT / "sensitivity.csv")
    _, prices, frozen = prev.load()
    return proof, prices, frozen


def summary(df):
    d = df.copy()
    d["vs_base"] = d[KEYS].lt(-1e-12).all(axis=1)
    d["vs_anchor"] = (
        (d.delta_top2.lt(-1e-12) | d.held)
        & d.delta_place.lt(-1e-12)
        & d.delta_market_pp.lt(-1e-12)
    )
    combined = d[["model", "held"]].drop_duplicates().set_index("model")
    for key in ["vs_base", "vs_anchor"]:
        tab = d.pivot(index="model", columns="period", values=key)[PERIODS]
        tab["blocks"] = tab[list(s.SCOPES)].all(axis=1)
        combined = combined.join(tab.add_prefix(key + "_"))
    combined["eligible"] = combined.vs_base_blocks & combined.vs_anchor_blocks
    return combined.reset_index()


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = load()
    z = (
        pd.read_parquet(OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    ref = pd.read_parquet(OUT / "anchor.parquet")
    pd.testing.assert_frame_equal(ref[n.K], z[n.K])
    groups = model.inp.active(z)
    sizes, first, large = model.layout(z)
    selected = groups["target"]
    groups["two"] = z.jump_starts.eq(2).to_numpy()
    groups["drop"] = selected & large & z["drop"].gt(0).to_numpy()
    groups["rivals"] = (
        np.repeat(np.logical_or.reduceat(selected, first), sizes) & ~selected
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
    names = ["incumbent", "anchor", *sorted(set(proof["files"]) - {"anchor"})]
    prob = [ref[model.inp.BASE].to_numpy(float)]
    for name in names[1:]:
        frame = pd.read_parquet(OUT / (name + ".parquet"))
        pd.testing.assert_frame_equal(
            frame.drop(columns=b.NEW), ref.drop(columns=b.NEW), check_exact=True
        )
        prob.append(frame[b.NEW].to_numpy(float))
    prob = np.stack(prob)
    held = (prob[:, :, 1] == prob[1, :, 1]).all(axis=1)
    rows, cohorts, detail = [], [], []
    for period, a in history.prior.periods(ref):
        idx = a.index.to_numpy()
        f = prob[:, idx]
        y = a[n.EVENTS].to_numpy(float)
        m = marks[idx]
        loss = np.column_stack(
            [
                -np.log(f[:, y[:, 0] == 1, 0]).mean(1),
                ((f[:, :, 1:] - y[:, 1:]) ** 2).mean(1),
                prev.calibration(f, y, m),
            ]
        )
        if period in PERIODS:
            cohorts.extend(prev.focus_rows(names, period, groups, idx, f, y, m))
            for label in prev.GROUPS:
                sel = m == label
                expected = f[:, sel].mean(1)
                truth = y[sel].mean(0)
                for j, name in enumerate(names):
                    for k, metric in enumerate(n.EVENTS):
                        detail.append(
                            dict(
                                model=name,
                                period=period,
                                group=label,
                                metric=metric,
                                rows=sel.sum(),
                                actual=truth[k],
                                forecast=expected[j, k],
                                error_pp=100 * abs(expected[j, k] - truth[k]),
                            )
                        )
        counts = dict(
            races=a.race_id.nunique(),
            market_races=a.loc[m != "absent", "race_id"].nunique(),
            rows=len(a),
        )
        for j, name in enumerate(names[1:], 1):
            changed = np.max(abs(f[j] - f[1]), axis=1) > 1e-12
            row = dict(
                model=name,
                period=period,
                held=held[j],
                **counts,
                affected=a.loc[changed, "race_id"].nunique(),
                target_changed=int((changed & selected[idx]).sum()),
            )
            for k, key in enumerate(KEYS):
                row[key] = loss[j, k] - loss[0, k]
                row["delta_" + key] = loss[j, k] - loss[1, k]
                row[key + "_new"] = loss[j, k]
                row[key + "_base"] = loss[0, k]
            rows.append(row)
    d = pd.DataFrame(rows)
    assert d.delta_win.eq(0).all()
    comparison = (
        pd.read_csv(prev.OUT / "sensitivity.csv")
        .query("model=='intersection' and control=='incumbent'")
        .set_index("period")
    )
    np.testing.assert_allclose(
        d[d.model.eq("anchor")].set_index("period").loc[comparison.index, KEYS],
        comparison[KEYS],
        atol=1e-12,
        rtol=0,
    )
    verdict = summary(d)
    files = {
        name: save(name, out)
        for name, out in dict(
            metrics=d, focus=cohorts, market=detail, decisions=verdict
        ).items()
    }
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(code=c.file_sha(__file__), training=proof["report_sha"], files=files),
            "evaluation_sha",
        ),
    )
    print(verdict.loc[verdict.model.ne("anchor")].drop(columns="model").sum())
    print(
        verdict[
            verdict.vs_anchor_all
            & verdict.vs_anchor_main
            & verdict["vs_anchor_2022-25"]
        ].model.tolist()
    )


if __name__ == "__main__":
    run()
