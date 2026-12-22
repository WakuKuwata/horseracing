"""Post hoc attribution only. Switch off one experience group's direct adjustments."""

from copy import deepcopy
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_experience as exp
from .hurdle_novice_scores import segments
from .hurdle_experience_scores import OUT, c, n, rs

MODEL = "split_growth_byrank"


@threadpool_limits.wrap(limits=1)
def run():
    scores = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    assert scores["training"] == c.file_sha(OUT / "report.json")
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(exp.__file__)
    inputs = c.sealed(c.read(n.OUT / "inputs.json"), "input_sha")
    assert inputs["sha"] == c.file_sha(n.OUT / "panel.parquet")
    z = pd.read_parquet(n.OUT / "panel.parquet")
    stamps = z.race_date.map(exp.h.study.prior._anchor).astype(str)
    forecasts = {"both": [], "only_one": [], "only_two": []}
    with patch.object(exp, "ARMS", {MODEL: exp.ARMS[MODEL]}):
        for day, fold in sorted(proof["folds"].items()):
            test = z.loc[stamps.eq(day)].reset_index(drop=True)
            feed = test[["race_id", "jump_starts", "idm", *n.H, *n.FEATURES]]
            for name, disabled in [
                ("both", None),
                ("only_one", "2"),
                ("only_two", "1"),
            ]:
                models = deepcopy(fold["models"])
                if disabled:
                    models[disabled]["factor"] = [0.0] * 4
                pred = dict(exp.predict(feed, models))[MODEL]
                np.testing.assert_array_equal(
                    pred, dict(exp.predict(feed.assign(**exp.h.PROBE), models))[MODEL]
                )
                block = test[n.K + n.EVENTS].copy()
                for tag, v in [("base", test[n.H].to_numpy(float)), ("new", pred)]:
                    block[[tag + "_" + k for k in n.EVENTS]] = exp.w.hv.paid(test, v)
                forecasts[name].append(block)
    results = {
        name: pd.concat(parts, ignore_index=True) for name, parts in forecasts.items()
    }
    path = OUT / (MODEL + ".parquet")
    assert proof["files"][MODEL] == c.file_sha(path)
    pd.testing.assert_frame_equal(
        results["both"], pd.read_parquet(path), check_exact=True, check_dtype=False
    )
    path = rs.score.OUT / "market/market.parquet"
    assert scores["prices"] == c.file_sha(path)
    prices = pd.read_parquet(path)
    output, cuts = [], []
    profile = z.loc[
        z.race_date.ge("2022"), n.K + ["jump_starts", "target"]
    ].reset_index(drop=True)
    for scope in ["main", "early"]:
        path = exp.h.OUT / (scope + "-groups.parquet")
        assert scores["cohorts"][scope] == c.file_sha(path)
        mask = profile.race_date.ge("2024").eq(scope == "main")
        ref = profile.loc[mask].reset_index(drop=True)
        for name, predictions in results.items():
            rows = predictions.loc[mask].reset_index(drop=True)
            pd.testing.assert_frame_equal(rows[n.K], ref[n.K], check_exact=True)
            breakdown = segments(rows.join(ref[["jump_starts", "target"]]))
            cuts.append(pd.DataFrame(breakdown).assign(scope=scope, model=name))
            _, records = rs.measure(name, rows, prices, pd.read_parquet(path), True)
            output.append(pd.DataFrame(records).assign(scope=scope))
    pd.concat(output, ignore_index=True).to_csv(
        c.ROOT / "docs/research/hurdle-experience-attribution.csv", index=False
    )
    pd.concat(cuts, ignore_index=True).to_csv(
        OUT / "attribution-groups.csv", index=False
    )


if __name__ == "__main__":
    run()
