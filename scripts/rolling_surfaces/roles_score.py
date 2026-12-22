"""Score locked turf follow-up and dirt interventions using paired day samples."""

import argparse
from unittest.mock import patch
import numpy as np
import pandas as pd
from .refit5_score import (
    ledger,
    c,
    previous,
    K,
    EVENTS,
    LAYERS,
    DOC,
    cols,
    AR,
    LONG,
    read,
)
from .roles_dirt import PLAN, ARMS, OUT as DIRT

OUT = DIRT.parent
P = c.read(PLAN)
OPTIONS = {
    "turf": {"joint": "direct", "direct": None},
    "dirt": {
        "standard": None,
        "once": "standard",
        "residual": "standard",
        "exclusive": "retrained",
        "retrained": "standard",
    },
}
YEARS = {"turf": ["2026"], "dirt": ["2024", "2025"]}


def entry(surface, arm):
    [r] = [v for v in ledger.read()["entries"] if v["id"] == P["id"] + "-" + arm]
    assert (
        r["periods"] == P[surface]
        and r["protocol"] == c.file_sha(PLAN)
        and r["frozen_before_scoring"]
    )
    return r


def load(surface):
    proof = {}
    path = (
        DIRT / "predictions.parquet" if surface == "dirt" else OUT / "turf/2026.parquet"
    )
    rec = c.read(path.with_suffix(".json"))
    assert rec["protocol"] == c.file_sha(PLAN) and rec["code"] == c.file_sha(
        PLAN.with_name("roles_" + surface + ".py")
    )
    z = read(path, proof)
    source = AR / "market-progress-v1/adopted.parquet"
    assert c.sealed(c.read(source.with_name("report.json")), "report_sha")[
        "predictions"
    ] == c.file_sha(source)
    [period] = P[surface]
    ref = pd.read_parquet(
        source,
        filters=[
            ("surface", "=", surface),
            ("race_date", ">=", period["from"]),
            ("race_date", "<", period["until"]),
        ],
    ).sort_values(K)
    np.testing.assert_array_equal(z[K + EVENTS], ref[K + EVENTS])
    np.testing.assert_allclose(
        z[cols("control_final")], ref[cols("new")], rtol=0, atol=1e-10
    )
    labels = pd.concat(
        [
            pd.read_parquet(LONG / f"year={yr}/labels.parquet", columns=K + EVENTS)
            for yr in YEARS[surface]
        ]
    )
    np.testing.assert_array_equal(
        z[K + EVENTS], z[K].merge(labels, on=K, validate="1:1")[K + EVENTS]
    )
    if surface == "turf":
        inventory = c.sealed(c.read(OUT / "inventory.json"), "inventory_sha")
        proof["inventory"] = inventory["inventory_sha"]
        assert inventory["candidate_only_followup"]["runners"] == len(z) == 18361
    z[EVENTS] = z[EVENTS].astype(float)
    counts = z.groupby("race_id").win.transform("size")
    small = counts.lt(8)
    totals = z.groupby("race_id")[EVENTS].sum()
    for layer in LAYERS:
        ctrl = z[cols("control_" + layer)].to_numpy(float)
        for arm in ["control", *OPTIONS[surface]]:
            fields = cols(arm + "_" + layer)
            p = z[fields].to_numpy(float)
            assert np.isfinite(p).all() and p.min() > 0 and p.max() <= 1 + 1e-10
            assert np.diff(p, axis=1).min() >= -1e-10
            np.testing.assert_allclose(
                z.groupby("race_id")[fields].sum(), totals, atol=1e-8, rtol=0
            )
            np.testing.assert_allclose(p[small], ctrl[small], rtol=0, atol=1e-10)
            np.testing.assert_allclose(p[small, 1], p[small, 2], rtol=0, atol=1e-10)
            if arm == "direct":
                np.testing.assert_array_equal(p[:, 0], ctrl[:, 0])
            if layer == "raw" and arm == "joint":
                np.testing.assert_array_equal(p[:, 1:], z[cols("direct_raw")[1:]])
            if layer == "raw" and arm in ("once", "exclusive", "retrained"):
                np.testing.assert_array_equal(p, z[cols("standard_raw")])
    return z, proof


def score(surface, close):
    entries = {a: entry(surface, a) for a in (ARMS if surface == "dirt" else ["joint"])}
    z, proof = load(surface)
    with (
        patch.object(previous, "YEARS", YEARS[surface]),
        patch.object(previous, "ARMS", OPTIONS),
    ):
        table = previous.compare(z, surface)
        if surface == "turf":
            table = table[table.period.ne("pooled")]
            hist = pd.concat(
                [
                    read(AR / f"refit5-v1/turf/{yr}.parquet", proof)
                    for yr in (2023, 2024, 2025)
                ]
                + [z],
                ignore_index=True,
            )
            assert not hist.duplicated(K).any()
            with patch.object(previous, "YEARS", []):
                pooled = previous.compare(hist, surface).assign(
                    period="2023-to-2026-11-01"
                )
            table = pd.concat([table, pooled], ignore_index=True)
    dest = DOC / f"roles-{surface}.csv"
    table.to_csv(dest, index=False, float_format="%.15g")
    print(
        table[~table.period.str.contains("H")]
        .pivot(
            index=["arm", "reference", "period", "layer"],
            columns="event",
            values="delta",
        )[EVENTS]
        .to_string(float_format="%.9f")
    )
    results = {}
    for arm, item in entries.items():
        t = table[
            table.reference.eq("control")
            & table.arm.eq(arm)
            & table.period.isin(YEARS[surface] + ["pooled"])
        ]
        assert len(t) == (6 if surface == "turf" else 18)
        passed = bool(t.delta.lt(0).all())
        metrics = {
            f"{r.period}_{r.layer}_{r.event}": [r.delta, r.low, r.high]
            for r in t.itertuples()
        }
        verdict = "IMPROVES" if passed else "NOT_CONFIRMED"
        decision = (
            "⑤の補足のみ。未評価の1年以上がなく、独立した採用条件は未達。"
            if surface == "turf"
            else "既読期間のため保留。"
            if passed
            else "年別・通算の全6項目改善がそろわず見送り。"
        )
        results[arm] = dict(metrics=metrics, passed=passed, decision=decision)
        if item["result"]:
            assert (
                item["result"]["metrics"] == metrics
                and item["result"]["verdict"] == verdict
            )
        elif close:
            ledger.close(item["id"], verdict, metrics, decision)
    receipt = dict(
        protocol=c.file_sha(PLAN),
        inputs=proof,
        code=c.file_sha(__file__),
        scores=c.file_sha(dest),
        results=results,
    )
    c.write(OUT / (surface + "-scores.json"), c.seal(receipt, "score_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("surface", nargs="+", choices=list(YEARS))
    parser.add_argument("--close", action="store_true")
    args = parser.parse_args()
    for surface in args.surface:
        score(surface, args.close)
