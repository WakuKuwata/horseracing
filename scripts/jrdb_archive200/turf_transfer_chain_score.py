"""Compare post-stack scores and fixed-market calibration without price-driven fitting."""

import json
import runpy
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np
from .turf_transfer_chain import t, a, OUT, PLAN, KEYS, STEPS, save

SCORER = runpy.run_path(str(t.archive.SCORER))
HEADS = ("win", "top2", "top3")
PAIRS = (
    ("control", "fixed"),
    ("control", "refit"),
    ("control", "cadence"),
    ("cadence", "refit"),
    ("fixed", "refit"),
)


def pair(path, start, end, left, right):
    mapping = {
        f"{stage}_{source}_{h}_probability": f"{dest}_{stage}_{h}"
        for stage in STEPS
        for source, dest in ((left, "control"), (right, "candidate"))
        for h in HEADS
    }
    rows = SCORER["load_pair"](path, start, end, mapping, STEPS)
    depth = rows.groupby(KEYS[:2]).place.transform("sum")
    for stage in STEPS:
        for arm in ("control", "candidate"):
            name = f"{arm}_{stage}_"
            rows[name + "place"] = rows[name + "top2"].where(
                depth.eq(2), rows[name + "top3"]
            )
    return rows


def summary(frame, market, stages):
    out = dict(
        proper=SCORER["proper_scores"](frame, stages),
        market=SCORER["market_scores"](market, ["corrected"]),
    )
    m = out["market"]["corrected"]
    for arm in ("control", "candidate"):
        m[arm] = float(
            np.mean(
                [
                    abs(m["groups"][g]["heads"][e][arm + "_residual"])
                    for g in ("model_higher", "model_lower")
                    for e in t.EVENTS
                ]
            )
        )
    assert abs(m["candidate"] - m["control"] - m["absolute_error_macro_delta"]) < 1e-12
    return out


def main():
    plan = json.loads(PLAN.read_text())
    result = {"production_changed": False, "scorer": a.c.file_sha(t.archive.SCORER)}
    for label, (start, end, n, h) in plan["windows"].items():
        path = OUT / f"{label}.parquet"
        receipt = json.loads((OUT / f"{label}.json").read_text())
        assert receipt["sha"] == a.c.file_sha(path)
        assert receipt["pins"][str(PLAN.resolve())] == a.c.file_sha(PLAN.resolve())
        rows = pair(path, start, end, "control", "fixed")
        assert (
            rows.race_id.nunique() == n
            and len(rows) == h
            and rows.race_date.str[:7].nunique() >= 12
        )
        with TemporaryDirectory() as temp:
            prices, source = SCORER["market_panel"](
                rows,
                {"surface": "turf", "from": start, "until_exclusive": end},
                Path(temp) / "control.parquet",
                "corrected",
            )
        marked = prices[[*KEYS, "market_group"]]
        out = dict(
            n=n,
            heads=h,
            days=int(rows.race_date.nunique()),
            market_races=int(prices.race_id.nunique()),
            market_heads=len(prices),
            receipt=source,
            sha=receipt["sha"],
        )
        for left, right in PAIRS:
            sample = pair(path, start, end, left, right)
            pd.testing.assert_frame_equal(sample[KEYS], rows[KEYS], check_exact=True)
            market = sample.merge(marked, on=KEYS, validate="one_to_one")
            scores = summary(
                sample, market, STEPS if left == "control" else ["corrected"]
            )
            scores["halves"] = {
                s: SCORER["proper_scores"](v, ["corrected"])["corrected"]
                for s, v in sample.groupby("training_anchor")
            }
            if label == "production_recipe" and left == "control":
                scores["years"] = {}
                for year, v in sample.groupby(sample.race_date.str[:4]):
                    subset = market[market.race_date.str.startswith(year)]
                    scores["years"][year] = dict(
                        n=int(v.race_id.nunique()),
                        market_races=int(subset.race_id.nunique()),
                        **summary(v, subset, ["corrected"]),
                    )
            out[right + "_vs_" + left] = scores
            print(label, right, "vs", left, flush=True)
        result[label] = out
        save("evaluation.json", result)


if __name__ == "__main__":
    main()
