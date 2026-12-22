"""Measure the whole field and the prioritized cohorts after prediction is sealed."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_promotion as model
from . import hurdle_second_scores as prev

OUT, b, c, n, s = model.OUT, model.b, model.c, model.n, prev.s
KEYS = prev.KEYS
GROUPS = ["model_higher", "model_lower"]


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (s.DOCS / ("hurdle-promotion-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def load():
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    inputs = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert report["inputs"] == inputs["input_sha"] and inputs[
        "plan"
    ] == model.inp.PLAN == c.read(OUT / "plan.json")
    assert inputs["code"] == c.file_sha(model.inp.__file__) and inputs[
        "sha"
    ] == c.file_sha(OUT / "panel.parquet")
    assert report["code"] == c.file_sha(model.__file__) and report["odds_invariant"]
    assert all(
        c.file_sha(OUT / (k + ".parquet")) == h for k, h in report["files"].items()
    )
    old, prices, frozen = prev.load()
    assert inputs["source"] == old["report_sha"]
    return report, prices, frozen


def subgroup(card):
    groups = model.groups(card)
    two = card.jump_starts.eq(2).to_numpy()
    fixed = pd.read_parquet(b.OUT / "fixed.parquet")
    pd.testing.assert_frame_equal(fixed[n.K], card[n.K])
    up = (fixed.new_place > fixed.base_place + 1e-12).to_numpy()
    pm = groups["promo"] & groups["mid"]
    return dict(
        two=two,
        promo=groups["promo"],
        mid=groups["mid"],
        unique=groups["unique"],
        tied=groups["tied"],
        promo_mid=pm,
        promo_mid_up=pm & up,
        mid_up=groups["mid"] & up & (groups["promo"] | card.op.eq(0).to_numpy()),
        other=~two,
        focus=groups["focus"],
    )


def calibration(f, y, marks):
    terms = []
    for g in GROUPS:
        sel = marks == g
        if not sel.any():
            return np.full(len(f), np.nan)
        terms.append(np.abs(f[:, sel].mean(1) - y[sel].mean(0)))
    return 100 * np.mean(terms, axis=(0, 2))


def focus_rows(names, period, subsets, indices, values, y, marks):
    for label, mask in subsets.items():
        sel = mask[indices]
        if not sel.any():
            continue
        a = values[:, sel, :]
        actual = y[sel]
        totals = a.sum(1)
        br = ((a - actual) ** 2).mean(1)
        score = calibration(a, actual, marks[sel])
        for j, name in enumerate(names):
            yield dict(
                model=name,
                period=period,
                group=label,
                rows=sel.sum(),
                actual_win=actual[:, 0].sum(),
                actual_top2=actual[:, 1].sum(),
                actual_place=actual[:, 2].sum(),
                expected_win=totals[j, 0],
                expected_top2=totals[j, 1],
                expected_place=totals[j, 2],
                higher=(marks[sel] == GROUPS[0]).sum(),
                lower=(marks[sel] == GROUPS[1]).sum(),
                market_pp=score[j],
                win_brier=br[j, 0],
                top2_brier=br[j, 1],
                place_brier=br[j, 2],
                delta_top2=br[j, 1] - br[1, 1],
                delta_place=br[j, 2] - br[1, 2],
                delta_abs_top2=abs(totals[j, 1] - actual[:, 1].sum())
                - abs(totals[1, 1] - actual[:, 1].sum()),
            )


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = load()
    card = (
        pd.read_parquet(OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    sub = subgroup(card)
    lock = pd.read_parquet(OUT / "fifth.parquet")
    _, market = s.rs.cohorts_for(lock, prices, frozen, True)
    marks = (
        lock[n.K]
        .merge(
            market[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one"
        )
        .market_group.fillna("absent")
        .to_numpy()
    )
    names = ["incumbent", "fifth", *sorted(set(proof["files"]) - {"fifth"})]
    prob = [lock[model.inp.BASE].to_numpy(float)]
    for name in names[1:]:
        z = pd.read_parquet(OUT / (name + ".parquet"))
        pd.testing.assert_frame_equal(
            z.drop(columns=b.NEW), lock.drop(columns=b.NEW), check_exact=True
        )
        prob.append(z[b.NEW].to_numpy(float))
    prob = np.stack(prob)
    rows, focus, details = [], [], []
    for period, a in prev.old.prior.periods(lock):
        idx = a.index.to_numpy()
        f = prob[:, idx]
        y = a[n.EVENTS].to_numpy(float)
        m = marks[idx]
        win = -np.log(f[:, y[:, 0] == 1, 0]).mean(1)
        loss = np.column_stack(
            [win, ((f[:, :, 1:] - y[:, 1:]) ** 2).mean(1), calibration(f, y, m)]
        )
        if period in prev.PERIODS:
            focus.extend(focus_rows(names, period, sub, idx, f, y, m))
            for g in GROUPS:
                sel = m == g
                means = f[:, sel].mean(1)
                actual = y[sel].mean(0)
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
        for j, name in enumerate(names[1:], 1):
            row = dict(
                model=name,
                period=period,
                races=a.race_id.nunique(),
                rows=len(a),
                market_races=a.loc[m != "absent", "race_id"].nunique(),
            )
            for k, key in enumerate(KEYS):
                row[key] = loss[j, k] - loss[0, k]
                row["delta_" + key] = loss[j, k] - loss[1, k]
                row[key + "_new"] = loss[j, k]
                row[key + "_base"] = loss[0, k]
            rows.append(row)
    d = pd.DataFrame(rows)
    assert d.delta_win.eq(0).all()
    old = pd.read_csv(b.OUT / "metrics.csv")
    expected = old[old.model.eq(model.inp.LOCK)].set_index("period")
    np.testing.assert_allclose(
        d[d.model.eq("fifth")].set_index("period").loc[expected.index, KEYS],
        expected[KEYS],
        rtol=0,
        atol=1e-12,
    )
    verdict = prev.summary(d)
    g = pd.DataFrame(focus)
    for period in ["all", "2022-25", "main", "through_h1"]:
        for label in ["mid", "promo", "promo_mid"]:
            z = g[g.period.eq(period) & g.group.eq(label)].set_index("model")
            passed = z[["delta_top2", "delta_abs_top2"]].lt(-1e-12).all(axis=1)
            verdict[label + "_" + period] = verdict.model.map(passed)
    files = {
        key: save(key, frame)
        for key, frame in dict(
            metrics=d, focus=g, market=details, decisions=verdict
        ).items()
    }
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(report=proof["report_sha"], code=c.file_sha(__file__), files=files),
            "evaluation_sha",
        ),
    )
    print(verdict.drop(columns="model").select_dtypes("bool").sum())
    print(
        verdict[
            verdict.gain_all & verdict["gain_2022-25"] & verdict.gain_main
        ].model.tolist()
    )


if __name__ == "__main__":
    run()
