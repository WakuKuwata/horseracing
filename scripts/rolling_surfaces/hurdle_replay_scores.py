"""Score sealed forecasts, including comparisons to the frozen 75/25 mixture."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_replay as model
from . import hurdle_transfer_scores as old

OUT, n, c, rs, t = model.OUT, model.n, model.c, old.rs, model.t
KEYS = old.KEYS
SCOPES = old.prev.prior.SCOPES
DOCS = old.DOCS


def load():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(model.__file__) and proof["odds_invariant"]
    assert proof["plan"] == model.PLAN == c.read(OUT / "plan.json")
    assert proof["inputs"] == c.file_sha(model.tr.OUT / "panel.parquet")
    assert all(
        c.file_sha(OUT / (name + ".parquet")) == v for name, v in proof["files"].items()
    )
    ev = c.sealed(c.read(model.tr.OUT / "evaluation.json"), "evaluation_sha")
    paths = [
        t.OUT / "archive-market.parquet",
        old.prev.prior.market.OUT / "market.parquet",
    ]
    assert ev["prices"] == [c.file_sha(path) for path in paths]
    prices = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    frozen = pd.concat(
        [pd.read_parquet(t.OUT / (scope + "-groups.parquet")) for scope in SCOPES],
        ignore_index=True,
    )
    return proof, prices, frozen


def periods(rows):
    yield "all", rows
    for scope, (start, end) in {
        **SCOPES,
        "2024-25": ("2024", "2026"),
        "through_h1": ("2024", "2026-07"),
        "latest_year": ("2025-11-02", "2027"),
    }.items():
        yield scope, rows[rows.race_date.between(start, end, inclusive="left")]
    y = rows.race_date.str[:4]
    yield from rows.groupby(y)
    yield from rows.groupby(y + np.where(rows.race_date.str[5:7] < "07", "H1", "H2"))


def measures(z, market):
    delta = rs.vs.losses(z, "base_", "new_")
    gap = (
        rs.vs.group_loss(market)
        if market.market_group.isin(["model_higher", "model_lower"])
        .groupby(market.market_group)
        .any()
        .sum()
        == 2
        else np.nan
    )
    return dict(
        races=z.race_id.nunique(),
        rows=len(z),
        market_races=market.race_id.nunique(),
        **dict(zip(KEYS, delta + [gap], strict=True)),
    )


def save(name, data):
    df = pd.DataFrame(data)
    path = OUT / (name + ".csv")
    df.to_csv(path, index=False)
    (DOCS / ("hurdle-replay-" + name + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = load()
    fixed = pd.read_parquet(OUT / "fixed.parquet")
    data, weights, market_details = [], [], []
    for day, fold in proof["folds"].items():
        if day < "2018":
            continue
        for mode, classes in fold["weights"].items():
            for group, factors in classes.items():
                weights.append(
                    dict(
                        day=day,
                        cutoff=fold["cutoff"],
                        mode=mode,
                        group=group,
                        races=fold["races"][group],
                        **dict(zip(n.EVENTS, factors, strict=True)),
                    )
                )
    for name in model.ARMS:
        rows = pd.read_parquet(OUT / (name + ".parquet"))
        cols = ["new_" + k for k in n.EVENTS]
        pd.testing.assert_frame_equal(
            rows.drop(columns=cols), fixed.drop(columns=cols), check_exact=True
        )
        x, y = rs.cohorts_for(rows, prices, frozen, True)
        for period, z in periods(rows):
            market = y[y.race_id.isin(z.race_id)]
            row = dict(model=name, period=period, **measures(z, market))
            if period in [
                *SCOPES,
                "all",
                "latest_year",
                "2026H2",
                "through_h1",
                "2024-25",
            ]:
                detail = rs.score.summary(x.loc[z.index], market, ["corrected"])
                gap = detail["market"]["corrected"]
                for k in KEYS:
                    if k == "market_pp":
                        baseline = gap["control"] * 100
                        ci = np.array(gap["absolute_error_macro_paired_day_95"]) * 100
                        diff = gap["absolute_error_macro_delta"] * 100
                    else:
                        stat = detail["proper"]["corrected"][k]
                        baseline = stat["control"]
                        ci = stat["paired_day_95"]
                        diff = stat["candidate_minus_control"]
                    np.testing.assert_allclose(row[k], diff, rtol=0, atol=1e-12)
                    row[k + "_low"], row[k + "_high"] = ci
                    row[k + "_base"] = baseline
                    row[k + "_new"] = baseline + diff
                for label in ["model_higher", "model_lower"]:
                    for k, v in gap["groups"][label]["heads"].items():
                        market_details.append(
                            dict(
                                model=name,
                                period=period,
                                group=label,
                                metric=k,
                                rows=market.market_group.eq(label).sum(),
                                actual=v["actual"],
                                base=v["control"],
                                new=v["candidate"],
                                delta_pp=v["absolute_calibration_error_delta"] * 100,
                            )
                        )
            data.append(row)
        print(name, flush=True)
    scores = pd.DataFrame(data)
    base = scores[scores.model.eq("fixed")].set_index("period")
    prior = pd.read_csv(DOCS / "hurdle-transfer-blend.csv").query("model=='blend_25'")
    for row in prior.itertuples():
        p = row.scope if row.period == "all" else row.period
        np.testing.assert_allclose(
            base.loc[p, KEYS].to_numpy(float),
            [getattr(row, k) for k in KEYS],
            rtol=0,
            atol=1e-12,
        )
    for k in KEYS:
        scores["vs_fixed_" + k] = scores[k] - scores.period.map(base[k])
    scores["passed"] = scores[KEYS].lt(-1e-12).all(axis=1)
    decision = scores.pivot(index="model", columns="period", values="passed")[
        [*SCOPES, "all", "2024-25", "through_h1", "latest_year", "2026H2"]
    ]
    decision["eligible"] = decision[list(SCOPES)].all(axis=1)
    decision = decision.join(
        scores[scores.period.eq("main")].set_index("model")[KEYS]
    ).reset_index()
    print(decision.to_string(index=False))
    files = {
        key: save(key, df)
        for key, df in dict(
            metrics=scores, decisions=decision, weights=weights, market=market_details
        ).items()
    }
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                report=c.file_sha(OUT / "report.json"),
                files=files,
                production_changed=False,
            ),
            "scores_sha",
        ),
    )


if __name__ == "__main__":
    run()
