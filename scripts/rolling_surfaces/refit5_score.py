"""Paired day-bootstrap scores with explicit fixed-head and sensitivity checks."""

from pathlib import Path
from unittest.mock import patch
import argparse
import numpy as np
import pandas as pd
from scripts import validation_ledger as ledger
from . import four_check_score as previous
from .four_check_score import K, EVENTS, LAYERS, cols, DOC, LONG, c, AR
from .refit5_upper import OUT as DIRT, PLAN, PAST

P = c.read(PLAN)
OUT = DIRT.parent
ARMS = {
    "dirt": {"full": "locked", "swap": "locked", "podium": "locked"},
    "turf": {"direct": None, "joint": "direct"},
}
YEARS = {"dirt": ["2024", "2025"], "turf": ["2023", "2022"]}


def entry(surface, name):
    [rec] = [a for a in ledger.read()["entries"] if a["id"] == P["id"] + "-" + name]
    assert rec["protocol"] == c.file_sha(PLAN) and rec["question"] == P[name]
    assert rec["periods"] == P[surface] and rec["frozen_before_scoring"]
    return rec


def read(path, receipts, signature="pred_sha"):
    r = c.sealed(c.read(path.with_suffix(".json")), signature)
    assert r["odds_invariant"] and r["sha"] == c.file_sha(path)
    receipts[str(path)] = r[signature]
    return pd.read_parquet(path).sort_values(K).reset_index(drop=True)


def load(surface):
    receipts = {}
    frames = []
    for yr in YEARS[surface]:
        if surface == "turf":
            path = OUT / surface / (yr + ".parquet")
            z = read(path, receipts)
            ref = read(AR / "gap-five-v1/one" / path.name, receipts, "report_sha")
            witness = K + EVENTS + cols("control_raw") + cols("control_final")
            np.testing.assert_array_equal(z[witness], ref[witness])
            for other in YEARS["dirt"]:
                old = pd.read_parquet(
                    PAST / f"turf/{other}.parquet", columns=["race_date", "race_id"]
                )
                assert all(set(z[col]).isdisjoint(old[col]) for col in old)
        else:
            z = read(PAST / f"dirt/{yr}.parquet", receipts)
        assert z.race_date.str.startswith(yr).all() and not z.duplicated(K).any()
        labels = pd.read_parquet(LONG / f"year={yr}/labels.parquet", columns=K + EVENTS)
        truth = z[K].merge(labels, on=K, validate="one_to_one")
        np.testing.assert_array_equal(z[K + EVENTS], truth[K + EVENTS])
        frames.append(z)
    q = pd.concat(frames).sort_values(K).reset_index(drop=True)
    if surface == "dirt":
        for name in [*ARMS[surface], "matched", "frozen"]:
            path = DIRT / (name + ".parquet")
            r = c.read(path.with_suffix(".json"))
            assert r["protocol"] == c.file_sha(PLAN) and r["code"] == c.file_sha(
                Path(__file__).with_name("refit5_lower.py")
            )
            x = read(path, receipts)
            np.testing.assert_array_equal(x[K + EVENTS], q[K + EVENTS])
            fields = cols(name + "_raw") + cols(name + "_final")
            q[fields] = x[fields]
            np.testing.assert_array_equal(
                x[cols(name + "_raw")],
                q[cols(("control" if name == "matched" else "locked") + "_raw")],
            )
    q[EVENTS] = q[EVENTS].astype(float)
    small = q.groupby("race_id").win.transform("size").lt(8)
    totals = q.groupby("race_id")[EVENTS].sum()
    assert (len(totals), len(q)) == {"turf": (3142, 42037), "dirt": (3109, 44215)}[
        surface
    ]
    for layer in LAYERS:
        base = q[cols("control_" + layer)].to_numpy(float)
        for name in [
            "control",
            *ARMS[surface],
            *(["locked", "matched", "frozen"] if surface == "dirt" else []),
        ]:
            fields = cols(name + "_" + layer)
            p = q[fields].to_numpy(float)
            assert np.isfinite(p).all() and p.min() > 0 and p.max() <= 1 + 1e-10
            assert np.diff(p, axis=1).min() >= -1e-10
            np.testing.assert_allclose(
                q.groupby("race_id")[fields].sum(), totals, atol=1e-8, rtol=0
            )
            np.testing.assert_allclose(p[small], base[small], atol=1e-10, rtol=0)
            np.testing.assert_allclose(p[small, 1], p[small, 2], atol=1e-10, rtol=0)
            if name == "direct":
                np.testing.assert_array_equal(p[:, 0], base[:, 0])
            if layer == "raw" and surface == "dirt":
                np.testing.assert_array_equal(p[:, 1:], base[:, 1:])
            if layer == "raw" and name == "joint":
                np.testing.assert_array_equal(p[:, 1:], q[cols("direct_raw")[1:]])
    return q, receipts


def score(q, surface):
    with (
        patch.object(previous, "YEARS", YEARS[surface]),
        patch.object(previous, "ARMS", ARMS),
    ):
        table = previous.compare(q, surface)
        if surface == "dirt":
            with patch.object(
                previous, "ARMS", {"dirt": {"full": "matched", "matched": None}}
            ):
                diag = previous.compare(q, surface)
            table = pd.concat(
                [table, diag[diag.arm.eq("matched") | diag.reference.eq("matched")]],
                ignore_index=True,
            )
            with patch.object(
                previous,
                "ARMS",
                {"dirt": {**dict.fromkeys(ARMS[surface], "frozen"), "frozen": None}},
            ):
                paired = previous.compare(q, surface)
            table = pd.concat(
                [
                    table,
                    paired[paired.arm.eq("frozen") | paired.reference.eq("frozen")],
                ],
                ignore_index=True,
            )
    return table


def judge(table, surface, arm):
    data = table[
        table.reference.eq("control")
        & table.arm.eq(arm)
        & table.period.isin(["pooled", *YEARS[surface]])
    ]
    metrics = {
        f"{r.period}_{r.layer}_{r.event}": [r.delta, r.low, r.high]
        for r in data.itertuples()
    }
    assert len(metrics) == 18
    primary = data if surface == "dirt" else data[data.period.eq("2023")]
    fixed = (
        (primary.layer.eq("raw") & primary.event.ne("win"))
        if surface == "dirt"
        else (primary.event.eq("win") & (arm == "direct"))
    )
    assert primary[fixed].delta.eq(0).all()
    strict = bool(primary.delta.lt(0).all())
    targeted = bool(primary[~fixed].delta.lt(0).all())
    decision = (
        "全6指標が改善。既読期間のため独立確認まで保留。"
        if strict
        else "固定以外の全項目改善。固定項目を含む全6指標の改善に至らず保留。"
        if targeted
        else "主判定期間に対象指標の改善がそろわず見送り。"
    )
    return dict(strict=strict, targeted=targeted, decision=decision, metrics=metrics)


def run(surface, close):
    entries = {arm: entry(surface, arm) for arm in ARMS[surface]}
    q, inputs = load(surface)
    table = score(q, surface)
    path = DOC / ("refit5-" + surface + ".csv")
    table.to_csv(path, index=False, float_format="%.15g")
    print(
        table[table.period.isin(["pooled", *YEARS[surface]])]
        .pivot(
            index=["arm", "reference", "period", "layer"],
            columns="event",
            values="delta",
        )[EVENTS]
        .to_string(float_format="%.9f")
    )
    results = {}
    for arm, item in entries.items():
        r = results[arm] = judge(table, surface, arm)
        verdict = "IMPROVES" if r["strict"] else "NOT_CONFIRMED"
        print(arm, r["decision"])
        if item["result"]:
            assert (
                item["result"]["metrics"] == r["metrics"]
                and item["result"]["verdict"] == verdict
            )
        elif close:
            ledger.close(item["id"], verdict, r["metrics"], r["decision"])
    receipt = dict(
        code=c.file_sha(__file__),
        protocol=c.file_sha(PLAN),
        inputs=inputs,
        scores=c.file_sha(path),
        results=results,
    )
    c.write(OUT / (surface + "-scores.json"), c.seal(receipt, "score_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("surface", choices=list(ARMS), nargs="+")
    parser.add_argument("--close", action="store_true")
    args = parser.parse_args()
    for surface in args.surface:
        run(surface, args.close)
