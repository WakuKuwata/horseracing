"""Post-hoc equal blend of the two age corrections with compact retention."""

import pandas as pd
from . import recheck_scores as rs
from .retention_inputs import BASE, EVENTS, K, LIVE, OUT, c, v


def run():
    parent = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert (
        parent["training"] == c.file_sha(OUT / "report.json")
        and proof["odds_invariant"]
    )
    assert proof["predictions"] == c.file_sha(OUT / "predictions.parquet")
    data = pd.read_parquet(OUT / "predictions.parquet")
    for key in EVENTS:
        data["equal_" + key] = (
            data["age_simple_" + key] + data["history_simple_" + key]
        ) / 2
    path = OUT / "equal.parquet"
    data[K + ["equal_" + k for k in EVENTS]].to_parquet(path, index=False)
    prices, cohorts, sha = rs.tables()
    assert (
        sha == parent["prices"]
        and c.file_sha(v.OUT / "opp3.parquet") == parent["exposure"]
    )
    marked = pd.read_parquet(v.OUT / "opp3.parquet")
    stats = {}
    tables = {"metrics": [], "age_groups": [], "windows": []}
    for live, part in data.groupby(data.race_date.ge("2025-01-01")):
        scope = "fixed" if live else "dated"
        part = part.reset_index(drop=True)
        for ctrl, cols in [("current", LIVE), ("podium", BASE)]:
            z = part[K + EVENTS].copy()
            z[LIVE] = part[cols].to_numpy()
            z[BASE] = part[["equal_" + k for k in EVENTS]].to_numpy()
            meta = dict(scope=scope, model="equal", control=ctrl)
            frozen = cohorts[scope]
            stats[scope + "_" + ctrl], recs = rs.measure(
                "equal", z, prices, frozen, ctrl == "current"
            )
            tables["metrics"].append(pd.DataFrame(recs).assign(**meta))
            if live:
                _, market = rs.cohorts_for(z, prices, frozen, ctrl == "current")
                tables["windows"].append(
                    pd.DataFrame(rs.vs.sliced(z, market)).assign(**meta)
                )
                tables["age_groups"].append(
                    pd.DataFrame(rs.subgroups(z, part[K + ["age"]], marked)).assign(
                        **meta
                    )
                )
    files = {}
    for label, values in tables.items():
        p = OUT / ("equal_" + label + ".csv")
        pd.concat(values, ignore_index=True).to_csv(p, index=False)
        files[label] = c.file_sha(p)
    c.write(
        OUT / "equal.json",
        c.seal(
            dict(
                scores=stats,
                files=files,
                post_hoc=True,
                code=c.file_sha(__file__),
                parent=c.file_sha(OUT / "evaluation.json"),
                predictions=c.file_sha(path),
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
