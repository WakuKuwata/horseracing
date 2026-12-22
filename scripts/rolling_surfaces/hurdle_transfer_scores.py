"""Post-forecast market evaluation and attribution with frozen matched cohorts."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_transfer as model
from . import hurdle_clock_scores as prev

OUT, c, n, t, rs = model.OUT, model.c, model.n, model.t, prev.rs
DOCS = c.ROOT / "docs/research"
KEYS = n.EVENTS + ["market_pp"]


def attribution(name, scope, z, card, market):
    pop = name.split("_")[0]
    active = model.m.prev.eligible(card, pop)
    touched = active.groupby(card.race_id).transform("any")
    masks = dict(
        target=active,
        rivals=~active & touched,
        maiden=active & card.op.eq(0),
        open=active & card.op.eq(1),
        promoted=active & card.promoted.eq(1),
    )
    marked = market.merge(
        card[n.K].assign(active=active, touched=touched), on=n.K, validate="one_to_one"
    )
    for label, mask in masks.items():
        a = z[mask]
        won = a.win.eq(1)
        row = dict(
            model=name,
            scope=scope,
            group=label,
            races=a.race_id.nunique(),
            runners=len(a),
            wins=won.sum(),
            base_win=a.base_win.sum(),
            new_win=a.new_win.sum(),
            nll_contribution=np.log(a.base_win[won] / a.new_win[won]).sum()
            / z.race_id.nunique(),
        )
        for key in n.EVENTS:
            row[key + "_brier"] = (
                (a["new_" + key] - a[key]) ** 2 - (a["base_" + key] - a[key]) ** 2
            ).mean()
        if label in ("target", "rivals"):
            for tag in ["higher", "lower"]:
                g = marked[
                    marked.touched
                    & marked.active.eq(label == "target")
                    & marked.market_group.eq("model_" + tag)
                ]
                row[tag + "_n"] = len(g)
                row[tag + "_pp"] = (
                    np.mean(
                        [
                            abs((g["candidate_corrected_" + k] - g[k]).mean())
                            - abs((g["control_corrected_" + k] - g[k]).mean())
                            for k in n.EVENTS
                        ]
                    )
                    * 100
                )
        yield row


@threadpool_limits.wrap(limits=1)
def run():
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert report["odds_invariant"] and report["code"] == c.file_sha(model.__file__)
    assert report["inputs"] == c.file_sha(OUT / "inputs.json")
    inputs = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert inputs["sha"] == c.file_sha(OUT / "panel.parquet")
    assert inputs["plan"] == model.inp.PLAN == c.read(OUT / "plan.json")
    assert all(
        c.file_sha(OUT / (name + ".parquet")) == v
        for name, v in report["files"].items()
    )
    old = c.sealed(c.read(prev.OUT / "evaluation.json"), "evaluation_sha")
    paths = [t.OUT / "archive-market.parquet", prev.prior.market.OUT / "market.parquet"]
    assert old["prices"] == [c.file_sha(p) for p in paths]
    prices = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    panel = pd.read_parquet(OUT / "panel.parquet")
    weights = []
    for day, fold in report["folds"].items():
        if day < "2018":
            continue
        for pop in model.inp.POP:
            fits = fold[pop]["fits"]
            weights.append(
                dict(
                    day=day,
                    cutoff=fold["cutoff"],
                    population=pop,
                    maiden=fits["class0"]["rows"],
                    open=fits["class1"]["rows"],
                    **fold[pop]["weights"],
                )
            )
    records, segments, groups, decisions = [], [], [], []
    for name in report["files"]:
        rows = pd.read_parquet(OUT / (name + ".parquet"))
        summary = dict(model=name)
        for scope, (start, end) in prev.prior.SCOPES.items():
            z = rows[rows.race_date.between(start, end, inclusive="left")].reset_index(
                drop=True
            )
            card = panel[
                panel.race_date.between(start, end, inclusive="left")
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                z[n.K + n.EVENTS], card[n.K + n.EVENTS], check_exact=True
            )
            np.testing.assert_allclose(
                z[["base_" + k for k in n.EVENTS]],
                t.hv.paid(card, card[n.H].to_numpy(float)),
                atol=1e-12,
                rtol=0,
            )
            frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
            x, y = rs.cohorts_for(z, prices, frozen, True)
            parts = list(attribution(name, scope, z, card, y))
            segments.extend(parts)
            for period, b in rs.slices(x):
                if period == "2022-23":
                    continue
                a = z.loc[b.index]
                market = y[y.race_id.isin(a.race_id)]
                differences = rs.vs.losses(a, "base_", "new_") + [
                    rs.vs.group_loss(market)
                ]
                row = dict(
                    model=name,
                    scope=scope,
                    period=period,
                    first=a.race_date.min(),
                    last=a.race_date.max(),
                    races=a.race_id.nunique(),
                    runners=len(a),
                    market_races=market.race_id.nunique(),
                    **dict(zip(KEYS, differences, strict=True)),
                )
                if period in ("all", "latest_year"):
                    detail = rs.score.summary(b, market, ["corrected"])
                    gap = detail["market"]["corrected"]
                    vals = detail["proper"]["corrected"]
                    for k, v in zip(KEYS, differences, strict=True):
                        if k == "market_pp":
                            baseline = 100 * gap["control"]
                            change = 100 * gap["absolute_error_macro_delta"]
                            ci = (
                                np.array(gap["absolute_error_macro_paired_day_95"])
                                * 100
                            )
                        else:
                            baseline = vals[k]["control"]
                            change = vals[k]["candidate_minus_control"]
                            ci = vals[k]["paired_day_95"]
                        np.testing.assert_allclose(v, change, atol=1e-12, rtol=0)
                        row[k + "_base"] = baseline
                        row[k + "_new"] = baseline + change
                        row[k + "_low"], row[k + "_high"] = ci
                    for label in ["model_higher", "model_lower"]:
                        for k, v in gap["groups"][label]["heads"].items():
                            groups.append(
                                dict(
                                    model=name,
                                    scope=scope,
                                    period=period,
                                    group=label,
                                    metric=k,
                                    rows=market.market_group.eq(label).sum(),
                                    actual=v["actual"],
                                    base=v["control"],
                                    new=v["candidate"],
                                    delta_pp=v["absolute_calibration_error_delta"]
                                    * 100,
                                )
                            )
                    if period == "all":
                        np.testing.assert_allclose(
                            sum(d["nll_contribution"] for d in parts[:2]),
                            differences[0],
                            atol=1e-12,
                            rtol=0,
                        )
                        summary[scope] = max(differences) < 0
                        if scope == "main":
                            summary.update({k: row[k] for k in KEYS})
                    else:
                        summary["latest"] = max(differences) < 0
                records.append(row)
        summary["eligible"] = all(summary[k] for k in prev.prior.SCOPES)
        decisions.append(summary)
        print(
            name, [round(summary[k], 8) for k in KEYS], summary["eligible"], flush=True
        )
    files = {}
    for key, data in dict(
        metrics=records,
        decisions=decisions,
        weights=weights,
        segments=segments,
        market=groups,
    ).items():
        path = OUT / (key + ".csv")
        pd.DataFrame(data).to_csv(path, index=False)
        (DOCS / ("hurdle-transfer-" + key + ".csv")).write_bytes(path.read_bytes())
        files[key] = c.file_sha(path)
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                training=c.file_sha(OUT / "report.json"),
                prices=old["prices"],
                files=files,
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
