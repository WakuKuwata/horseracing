"""Describe the frozen hurdle experiment at each intermediate stage, without selecting a new arm."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.rolling_surfaces import hurdle as h

c = h.c


@threadpool_limits.wrap(limits=1)
def run():
    report = c.sealed(c.read(h.OUT / "report.json"), "report_sha")
    inputs = c.sealed(c.read(h.OUT / "inputs.json"), "input_sha")
    c.require(
        report["inputs_sha"] == inputs["input_sha"]
        and report["script_sha"] == c.file_sha(h.__file__)
        and all(c.file_sha(h.OUT / n) == sha for n, sha in inputs["files"].items()),
        "HURDLE_STAGE_BINDING",
    )
    rows = pd.read_parquet(h.OUT / "cards.parquet")
    data = dict(np.load(h.OUT / "projection.npz"))
    proj = h.Projection(rows, data, inputs["bridge"])
    _, _, frozen, _ = h.s.graph._frozen({})
    stamps = rows.race_date.map(h.study.prior._anchor)
    blocks = []
    with patch.object(h.early.research, "_form", proj.form):
        for stamp in h.ANCHORS:
            if stamp.year < 2024:
                continue
            mask = stamps.eq(stamp).to_numpy()
            card = rows.loc[mask].reset_index(drop=True)
            raw = data["raw"][mask]
            fit = report["folds"][str(stamp)]["parameters"]
            theta = [np.asarray(fit[n]) for n in h.NAMES]
            theta[4] = (theta[4], fit["v5_support"])
            block = card[[*h.KEYS, "win", "top2", "place"]].copy()
            depth = card.groupby("race_id").place.transform("sum")
            for arm, parameters in [("new", theta), ("base", frozen)]:
                output, _, _ = h.replay(card, raw, parameters, proj)
                for stage, values in output.items():
                    key = f"{stage}_{arm}"
                    block[f"{key}_win"] = values[:, 0]
                    block[f"{key}_top2"] = values[:, 1]
                    block[f"{key}_place"] = np.where(
                        depth.eq(2), values[:, 1], values[:, 2]
                    )
            blocks.append(block)
    combined = pd.concat(blocks, ignore_index=True)
    final = pd.read_parquet(h.OUT / "predictions.parquet")
    for name in final:
        col = name if name in combined else f"v7_{name}"
        np.testing.assert_array_equal(combined[col].to_numpy(), final[name].to_numpy())
    result = {}
    for stage in h.r.STAGES:
        x = {}
        for label in ("win", "top2", "place"):
            old = combined[f"{stage}_base_{label}"]
            new = combined[f"{stage}_new_{label}"]
            y = combined[label]
            if label == "win":
                x[label] = float(np.log(old[y.eq(1)] / new[y.eq(1)]).mean())
            else:
                x[label] = float(((new - y) ** 2 - (old - y) ** 2).mean())
        result[stage] = x
        print(stage, x)
    c.write(
        h.OUT / "stages.json",
        dict(
            report_sha=report["report_sha"],
            stage_delta=result,
            scope="2024-01-01..2026-11-01. Cumulative differences, not an ablation.",
        ),
    )


if __name__ == "__main__":
    run()
