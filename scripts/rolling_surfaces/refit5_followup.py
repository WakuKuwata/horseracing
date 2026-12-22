"""Locked follow-up plus pooled 2023-25 turf diagnostics."""

import argparse
from unittest.mock import patch
import numpy as np
import pandas as pd
from .refit5_score import (
    ledger,
    c,
    previous,
    PAST,
    K,
    EVENTS,
    LAYERS,
    OUT,
    DOC,
    cols,
    PLAN,
    LONG,
    YEARS,
    read,
    score,
)

EXTRA = PLAN.with_name("refit5_extra_protocol.json")


def run(close):
    spec = c.read(EXTRA)
    [rec] = [v for v in ledger.read()["entries"] if v["id"] == spec["id"]]
    assert rec["protocol"] == c.file_sha(EXTRA) and rec["frozen_before_scoring"]
    blocks = []
    proofs = {}
    for year in ("2024", "2025"):
        name = f"turf/{year}.parquet"
        frame = read(OUT / name, proofs)
        old = read(PAST / name, proofs)
        np.testing.assert_array_equal(frame[K + EVENTS], old[K + EVENTS])
        labels = pd.read_parquet(
            LONG / f"year={year}/labels.parquet", columns=K + EVENTS
        )
        truth = frame[K].merge(labels, on=K, validate="one_to_one")
        np.testing.assert_array_equal(frame[K + EVENTS], truth[K + EVENTS])
        frame[EVENTS] = frame[EVENTS].astype(float)
        group = frame.groupby("race_id")
        small = group.win.transform("size").lt(8)
        assert (
            not frame.duplicated(K).any() and frame.race_date.str.startswith(year).all()
        )
        for layer in LAYERS:
            for tag in ("control", "direct"):
                fields = cols(tag + "_" + layer)
                np.testing.assert_allclose(
                    frame[fields], old[fields], atol=1e-10, rtol=0
                )
            fields = cols("joint_" + layer)
            p = frame[fields].to_numpy(float)
            assert (
                np.isfinite(p).all()
                and p.min() > 0
                and p.max() < 1
                and np.diff(p, axis=1).min() >= -1e-10
            )
            np.testing.assert_allclose(
                group[fields].sum(), group[EVENTS].sum(), atol=1e-9, rtol=0
            )
            np.testing.assert_allclose(
                p[small], frame.loc[small, cols("control_" + layer)], rtol=0, atol=1e-10
            )
        np.testing.assert_array_equal(
            frame[cols("joint_raw")[1:]], frame[cols("direct_raw")[1:]]
        )
        blocks.append(frame)
    q = pd.concat(blocks, ignore_index=True)
    assert len(q) == 41648 and q.race_id.nunique() == 3103
    primary = read(OUT / "turf/2023.parquet", proofs)
    assert set(primary.race_id).isdisjoint(q.race_id)
    with patch.dict(YEARS, {"turf": ["2024", "2025"]}):
        table = score(q, "turf")
    data = table[
        (table.arm == "joint")
        & (table.reference == "control")
        & table.period.isin(["pooled", "2024", "2025"])
    ]
    metrics = {
        f"{r.period}_{r.layer}_{r.event}": [r.delta, r.low, r.high]
        for r in data.itertuples()
    }
    assert len(metrics) == 18
    verdict = "IMPROVES" if data.delta.lt(0).all() else "NOT_CONFIRMED"
    diag = pd.concat([primary, q], ignore_index=True)
    with (
        patch.object(previous, "YEARS", []),
        patch.object(previous, "ARMS", {"turf": {"direct": None, "joint": "direct"}}),
    ):
        pooled = previous.compare(diag, "turf").assign(period="2023-25")
    all_rows = pd.concat([table, pooled], ignore_index=True)
    path = DOC / "refit5-turf-followup.csv"
    all_rows.to_csv(path, index=False, float_format="%.15g")
    print(
        all_rows[(all_rows.reference == "control") & ~all_rows.period.str.contains("H")]
        .pivot(index=["arm", "period", "layer"], columns="event", values="delta")[
            EVENTS
        ]
        .to_string(float_format="%.9f")
    )
    if rec["result"]:
        assert (
            rec["result"]["verdict"] == verdict and rec["result"]["metrics"] == metrics
        )
    elif close:
        decision = (
            "追加年でも全項目改善。既読期間のため保留。"
            if verdict == "IMPROVES"
            else "追加年で全項目の改善は再現せず。見送り。"
        )
        ledger.close(rec["id"], verdict, metrics, decision)
    receipt = dict(
        code=c.file_sha(__file__),
        protocol=c.file_sha(EXTRA),
        inputs=proofs,
        scores=c.file_sha(path),
        verdict=verdict,
        metrics=metrics,
    )
    c.write(OUT / "followup.json", c.seal(receipt, "score_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--close", action="store_true")
    run(parser.parse_args().close)
