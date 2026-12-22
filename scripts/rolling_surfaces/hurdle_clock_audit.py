"""Recalculate all pooled metrics and separate target wins from lost field mass."""

import numpy as np
import pandas as pd
from . import hurdle_clock_scores as score

OUT, c, n = score.OUT, score.c, score.n
DOCS = c.ROOT / "docs/research"


def run():
    ev = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    extra = c.sealed(c.read(OUT / "conditional-fit.json"), "fit_sha")
    assert ev["training"] == c.file_sha(OUT / "report.json")
    assert extra["inputs"] == c.file_sha(OUT / "panel.parquet")
    paths = [
        score.t.OUT / "archive-market.parquet",
        score.prior.market.OUT / "market.parquet",
    ]
    assert [c.file_sha(p) for p in paths] == ev["prices"]
    market = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    inv = 1 / market.odds10_win
    market["market"] = inv / inv.groupby(market.race_id).transform("sum")
    panel = pd.read_parquet(OUT / "panel.parquet")
    assert ev["files"]["metrics"] == c.file_sha(DOCS / "hurdle-clock-metrics.csv")
    metrics = (
        pd.concat(
            [
                pd.read_csv(DOCS / f"hurdle-clock-{s}.csv")
                for s in ["metrics", "conditional"]
            ]
        )
        .query("period=='all'")
        .set_index(["model", "scope", "metric"])
    )
    baseline = pd.read_parquet(OUT / "all_shared.parquet")
    keys = n.K + n.EVENTS + ["base_" + k for k in n.EVENTS]
    rows = []
    for name, sha in {**report["files"], **extra["files"]}.items():
        path = OUT / (name + ".parquet")
        assert c.file_sha(path) == sha
        proj = pd.read_parquet(path)
        pd.testing.assert_frame_equal(proj[keys], baseline[keys], check_exact=True)
        proj = proj.merge(
            panel[n.K + ["jump_starts", "idm"]],
            on=n.K,
            validate="one_to_one",
            how="left",
        )
        proj["target"] = score.model.prev.eligible(proj, name.split("_")[0])
        proj["affected"] = proj.groupby("race_id").target.transform("any")
        for scope, (start, stop) in score.prior.SCOPES.items():
            z = proj.loc[proj.race_date.between(start, stop, inclusive="left")].copy()
            z["contribution"] = (
                np.where(z.win.eq(1), np.log(z.base_win / z.new_win), 0) / z.win.sum()
            )
            q = z.merge(market[n.K + ["market"]], on=n.K, validate="one_to_one")
            assert (
                q.race_id.nunique() == metrics.at[(name, scope, "win"), "market_races"]
            )
            q["higher"] = q.base_win > 1.5 * q.market
            q["lower"] = q.base_win < q.market * (2 / 3)
            deltas = {"win": z.contribution.sum()}
            for k in ["top2", "place"]:
                deltas[k] = (
                    (z["new_" + k] - z[k]) ** 2 - (z["base_" + k] - z[k]) ** 2
                ).mean()

            def gap(data):
                return (
                    np.mean(
                        [
                            abs((data["new_" + k] - data[k]).mean())
                            - abs((data["base_" + k] - data[k]).mean())
                            for k in n.EVENTS
                        ]
                    )
                    * 100
                )

            deltas["market_pp"] = (gap(q[q.higher]) + gap(q[q.lower])) / 2
            for k, v in deltas.items():
                np.testing.assert_allclose(
                    v, metrics.at[(name, scope, k), "delta"], rtol=0, atol=1e-12
                )
            for label, mask in [
                ("target", z.target),
                ("rivals", z.affected & ~z.target),
            ]:
                a = z[mask]
                g = q[q.target.eq(label == "target") & q.affected]
                record = dict(
                    model=name,
                    scope=scope,
                    group=label,
                    runners=len(a),
                    wins=a.win.sum(),
                    predicted_wins=a.new_win.sum(),
                    base_wins=a.base_win.sum(),
                    nll_contribution=a.contribution.sum(),
                )
                for k in n.EVENTS:
                    record[k + "_brier"] = (
                        (a["new_" + k] - a[k]) ** 2 - (a["base_" + k] - a[k]) ** 2
                    ).mean()
                for group in ["higher", "lower"]:
                    part = g[g[group]]
                    record[group + "_n"] = len(part)
                    record[group + "_pp"] = gap(part)
                rows.append(record)
    assert len(rows) * 2 == len(metrics) == 416
    pd.DataFrame(rows).to_csv(DOCS / "hurdle-clock-attribution.csv", index=False)
    print(len(metrics), "pooled deltas verified")


if __name__ == "__main__":
    run()
