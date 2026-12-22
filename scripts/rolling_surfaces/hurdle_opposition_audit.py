"""Independently reproduce pooled performance and market calibration components."""

from pathlib import Path
import numpy as np
import pandas as pd

from . import hurdle_opposition_scores as score

OUT, c, n = score.OUT, score.c, score.n


def run():
    evaluation = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    assert evaluation["training"] == c.file_sha(OUT / "report.json")
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    for key, sha in evaluation["files"].items():
        assert sha == c.file_sha(OUT / (key + ".csv"))
    metrics = (
        pd.read_csv(OUT / "metrics.csv")
        .query("period=='all'")
        .set_index(["model", "scope", "metric"])
    )
    paths = [
        score.t.OUT / "archive-market.parquet",
        score.prior.market.OUT / "market.parquet",
    ]
    assert [c.file_sha(path) for path in paths] == evaluation["prices"]
    market = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    probs = 1 / market.odds10_win
    market["market"] = probs / probs.groupby(market.race_id).transform("sum")
    decomposition = []
    for name, sha in report["files"].items():
        path = OUT / (name + ".parquet")
        assert c.file_sha(path) == sha
        predictions = pd.read_parquet(path)
        for scope, (start, stop) in score.prior.SCOPES.items():
            z = predictions.loc[
                predictions.race_date.between(start, stop, inclusive="left")
            ]
            y = z.merge(market[n.K + ["market"]], on=n.K, validate="one_to_one")
            assert (
                y.race_id.nunique() == metrics.loc[(name, scope, "win"), "market_races"]
            )
            assert len(y) == metrics.loc[(name, scope, "win"), "market_runners"]
            differences = []
            for key in n.EVENTS:

                def loss(prefix):
                    pred = z[prefix + "_" + key]
                    if key == "win":
                        return -np.log(pred[z.win.eq(1)]).mean()
                    return ((pred - z[key].astype(float)) ** 2).mean()

                np.testing.assert_allclose(
                    loss("new") - loss("base"),
                    metrics.loc[(name, scope, key), "delta"],
                    rtol=0,
                    atol=1e-12,
                )
                for label, sel in [
                    ("higher", y.market.lt(y.base_win * 2 / 3)),
                    ("lower", y.market.gt(y.base_win * 1.5)),
                ]:
                    rows = y.loc[sel]
                    b, a, actual = [
                        rows[tag + key].mean() for tag in ("base_", "new_", "")
                    ]
                    change = 100 * (abs(a - actual) - abs(b - actual))
                    decomposition.append(
                        dict(
                            scope=scope,
                            model=name,
                            group=label,
                            metric=key,
                            rows=len(rows),
                            actual=actual,
                            base=b,
                            candidate=a,
                            abs_change_pp=change,
                        )
                    )
                    differences.append(change)
            np.testing.assert_allclose(
                np.mean(differences),
                metrics.loc[(name, scope, "market_pp"), "delta"],
                rtol=0,
                atol=1e-12,
            )
    target = Path(c.ROOT) / "docs/research/hurdle-opposition-market.csv"
    pd.DataFrame(decomposition).to_csv(target, index=False)
    print(len(metrics), "verified metrics,", len(decomposition), "market components")


if __name__ == "__main__":
    run()
