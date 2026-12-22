"""Join market only after forecasts are sealed. Always freeze groups on production."""

import pandas as pd
from . import recheck_scores as rs
from .retention_inputs import BASE, EVENTS, K, LIVE, OUT, PLAN, ROOT, c, v


def score():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    source = OUT / "predictions.parquet"
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    assert (
        proof["predictions"] == c.file_sha(source)
        and proof["plan"] == c.file_sha(PLAN)
        and proof["odds_invariant"]
    )
    data = pd.read_parquet(source)
    path = v.OUT / "opp3.parquet"
    assert c.file_sha(path) == c.read(rs.cr.prior.OUT / "report.json")["source"]
    exposed = pd.read_parquet(path)
    prices, cohorts, sha = rs.tables()
    metrics, older, windows, details = [], [], [], {}
    for scope, part in data.groupby(data.race_date.ge("2025-01-01")):
        ref = "fixed" if scope else "dated"
        frozen = cohorts[ref]
        part = part.reset_index(drop=True)
        for model in ["podium", *proof["arms"]]:
            for control, cols in [("current", LIVE), ("podium", BASE)]:
                if control == model:
                    continue
                trial = BASE if model == "podium" else [model + "_" + k for k in EVENTS]
                rows = part[K + EVENTS].copy()
                rows[LIVE] = part[cols].to_numpy()
                rows[BASE] = part[trial].to_numpy()
                label = ref + "_" + control + "_" + model
                stats, records = rs.measure(
                    model, rows, prices, frozen, control == "current"
                )
                details[label] = stats
                meta = dict(scope=ref, control=control, model=model)
                metrics.append(pd.DataFrame(records).assign(**meta))
                if scope:
                    _, market = rs.cohorts_for(
                        rows, prices, frozen, control == "current"
                    )
                    windows.append(
                        pd.DataFrame(rs.vs.sliced(rows, market)).assign(**meta)
                    )
                    older.append(
                        pd.DataFrame(
                            rs.subgroups(rows, part[K + ["age"]], exposed)
                        ).assign(**meta)
                    )
    files = {}
    for name, parts in dict(metrics=metrics, age_groups=older, windows=windows).items():
        file = OUT / (name + ".csv")
        pd.concat(parts, ignore_index=True).to_csv(file, index=False)
        files[name] = c.file_sha(file)
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                scores=details,
                files=files,
                training=c.file_sha(OUT / "report.json"),
                prices=sha,
                exposure=c.file_sha(path),
                code=c.file_sha(__file__),
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    score()
