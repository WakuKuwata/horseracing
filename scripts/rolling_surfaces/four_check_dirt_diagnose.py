"""Trace signed 10% win-only predictions through the archived correction chain."""

from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import four_check_dirt as study
from .four_check_dirt import K, OUT, by_year, c, d, g, prior, ri, w


def trace(
    year,
    arm,
    values,
    models,
    source,
    raw,
    rows,
    cards,
    opponent,
    formal,
    features,
    target,
    expected,
):
    trace = rows[K].copy()
    revised = d.revised
    forecast = w.forecast
    streams = iter(("base", "conversion"))
    later = {}

    def record(panel, *args):
        prefix = next(streams)
        result = revised(panel, *args)
        trace[prefix + "_v7"] = panel.p[:, 0]
        for layer, p in result.items():
            trace[prefix + "_" + layer] = p[:, 0]
        return result

    def downstream(feed, params):
        np.testing.assert_array_equal(feed[K], expected[K])
        for name in ("v30", "v32"):
            later[name] = feed[name + "_win"].to_numpy(float)
        return forecast(feed, params)

    with patch.object(d, "revised", record), patch.object(w, "forecast", downstream):
        out, _ = study.replay(
            year,
            arm,
            values,
            models,
            source,
            raw,
            rows,
            cards,
            opponent,
            formal,
            features,
            target,
        )
    np.testing.assert_array_equal(out, expected[out.columns])
    trace = trace.sort_values(K).reset_index(drop=True)
    np.testing.assert_array_equal(trace[K], expected[K])
    trace.insert(len(K), "raw", out[arm + "_raw_win"])
    trace = trace.assign(**later, v33=out[arm + "_final_win"])
    return trace.loc[out.win.eq(1)].drop(columns=K[1:]).set_index("race_date")


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def main():
    first = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    lower = c.sealed(c.read(prior.OUT / "replay/history.json"), "history_sha")
    last = c.sealed(c.read(w.OUT / "predictions.json"), "pred_sha")
    source = prior.replay.prepare(False)
    base, hist = ri.cv.source()
    cards, _, stock, opponent, formal = d.load()
    witness = w.source(False)
    summaries = []
    hashes = {}
    for year in ("2024", "2025"):
        path = OUT / (year + ".parquet")
        receipt = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
        assert receipt["sha"] == c.file_sha(path) and receipt["code"] == c.file_sha(
            study.__file__
        )
        hashes[year] = receipt["pred_sha"]
        data = pd.read_parquet(path)
        target = by_year(witness, year)
        raw = by_year(base, year)
        rows = by_year(stock, year)
        features = ri.cv.features(raw, hist).to_numpy()
        tape, stages = study.stages(year, raw, target)
        assert stages == receipt["stages"]
        values, _ = study.blend(tape, raw)
        models = dict(
            conversion=first["folds"],
            layers=d.fixed(2024) if year == "2024" else d.deployed(),
            v32=lower["folds"],
            v33=last["models"],
        )
        loss = {}
        for arm in ("control", "locked"):
            loss[arm] = -np.log(
                trace(
                    year,
                    arm,
                    values[arm],
                    models,
                    source,
                    raw,
                    rows,
                    cards,
                    opponent,
                    formal,
                    features,
                    target,
                    data,
                )
            )
        delta = loss["locked"] - loss["control"]
        assert np.isfinite(delta).all().all() and len(delta) == data.race_id.nunique()
        summaries.append(delta)
        print(year, delta.mean().to_dict(), flush=True)
    all_rows = pd.concat(summaries)
    half = all_rows.index.str[:4] + np.where(all_rows.index.str[5:7] < "07", "H1", "H2")
    result = all_rows.groupby(half).mean()
    result.loc["all"] = all_rows.mean()
    result.to_csv(OUT / "win-stages.csv", index_label="period")
    c.write(
        OUT / "win-stages.json",
        c.seal(
            dict(
                source=hashes,
                code=c.file_sha(__file__),
                sha=c.file_sha(OUT / "win-stages.csv"),
            ),
            "trace_sha",
        ),
    )
    print(result.to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
