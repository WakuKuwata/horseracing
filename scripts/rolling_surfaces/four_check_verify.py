"""Verify that routing current turf scores through arm 4 is an identity operation."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import four_check_turf_replay_base as base
from .four_check_inputs import OUT, DATES, c
from .dirt_direct import score
from .gap_fit_turf import K, e
from .four_check_score import PLAN, DOC, ARMS, entry, YEARS


@threadpool_limits.wrap(limits=1)
def main():
    pins = {}
    _, data, _, _ = base.sources(pins)
    diagnostics = {}
    for stamp in DATES:
        start = pd.Timestamp(stamp)
        end = str((start + pd.DateOffset(months=6)).date())
        cutoff = str((start - pd.Timedelta(days=8)).date())
        trees, _, _ = base.models(stamp, cutoff, pins)
        rows = data[data.race_date.between(stamp, end, inclusive="left")].reset_index(
            drop=True
        )
        for name, (booster, spec) in trees.items():
            original = e.flat._predict(booster, rows, spec)[e.long.HEADS].to_numpy(
                float
            )
            feed = rows[K + ["field_size"]].copy()
            for j in (1, 2):
                feed[f"logit{j + 1}"] = score(booster, spec, rows, j)
            via_candidate = base.marginal(feed, original)
            error = float(np.max(np.abs(via_candidate - original)))
            assert error < 1e-10
            path = base.OUT / "logits" / stamp / (name + ".txt")
            new = c.read(path.with_suffix(".meta.json"))
            assert new["numeric"] == spec["numeric"] + ["cha_last_index"]
            assert new["categorical"] == spec["categorical"]
            diagnostics[stamp + "_" + name] = error
    for surface, arms in ARMS.items():
        receipt = c.sealed(c.read(OUT / (surface + "-scores.json")), "score_sha")
        assert receipt["protocol"] == c.file_sha(PLAN)
        assert receipt["scores"] == c.file_sha(DOC / ("four-check-" + surface + ".csv"))
        assert receipt["code"] == c.file_sha(
            Path(__file__).with_name("four_check_score.py")
        )
        for year in YEARS:
            path = OUT / surface / (year + ".parquet")
            proof = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
            assert (
                receipt["inputs"][year] == proof["pred_sha"]
                and c.file_sha(path) == proof["sha"]
            )
        for arm in arms:
            item = entry(arm)
            assert item["result"]["metrics"] == receipt["decisions"][arm]["metrics"]
    print(
        "Ledger, predictions, scores and conditional reconstruction verified",
        max(diagnostics.values()),
    )


if __name__ == "__main__":
    main()
