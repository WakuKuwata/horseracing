"""Compare dated forecasts to the incumbent and matched experimental controls."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scripts import validation_ledger as ledger
from . import gap_fit_score as prev
from .gap_fit_score import K, DOC, c, EVENTS, cols, LAYERS
from .gap_five_inputs import OUT

PLAN = Path(__file__).with_name("gap_five_protocol.json")
ARMS = {
    "one": "plain",
    "two": "pair",
    "three": "last",
    "four": "four_plain",
    "five": "five_plain",
}


def entry(name):
    eid = c.read(PLAN)["id"] + "-" + name
    [item] = [v for v in ledger.read()["entries"] if v["id"] == eid]
    assert item["protocol"] == c.file_sha(PLAN) and item["frozen_before_scoring"]
    return item


def load(name, year):
    entry(name)
    surface = "dirt" if name in ("four", "five") else "turf"
    path = OUT / ("dirt" if surface == "dirt" else name) / (year + ".parquet")
    rec = c.read(path.with_suffix(".json"))
    info = c.sealed(rec, "pred_sha" if "pred_sha" in rec else "report_sha")
    assert c.file_sha(path) == info["sha"] and info["odds_invariant"]
    data = pd.read_parquet(path).sort_values(K).reset_index(drop=True)
    ref = prev.load(surface, year)
    np.testing.assert_array_equal(data[K + EVENTS], ref[K + EVENTS])
    data[EVENTS] = data[EVENTS].astype(float)
    tags = ["control", name]
    extra = ARMS[name]
    if name in ("two", "three"):
        if year == "2023":
            for layer in LAYERS:
                keys = cols(extra + "_" + layer)
                data[keys] = ref[keys]
            tags.append(extra)
    else:
        tags.append(extra)
    n = data.groupby("race_id").win.transform("size")
    for layer in LAYERS:
        base = cols("control_" + layer)
        np.testing.assert_allclose(data[base], ref[base], atol=1e-10, rtol=0)
        for tag in tags:
            names = cols(tag + "_" + layer)
            p = data[names].to_numpy(float)
            assert np.isfinite(p).all() and p.min() > 0 and p.max() <= 1 + 1e-10
            assert np.min(np.diff(p, axis=1)) >= -1e-10
            np.testing.assert_allclose(p[n.lt(8), 1], p[n.lt(8), 2], atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                data.groupby("race_id")[names].sum(),
                data.groupby("race_id")[EVENTS].sum(),
                atol=1e-8,
                rtol=0,
            )
            if name in ("one", "five"):
                np.testing.assert_array_equal(p[:, 0], ref[base[0]])
            if name == "four" and layer == "raw":
                np.testing.assert_array_equal(p[:, 1:], ref[base[1:]])
    return data, tags, path


def compare(year, arm):
    z, tags, path = load(arm, year)
    out = []
    for period, frame in [
        ("year", z),
        ("H1", z[z.race_date.str[5:7].lt("07")]),
        ("H2", z[z.race_date.str[5:7].ge("07")]),
    ]:
        q = frame.reset_index(drop=True)
        n = q.race_date.nunique()
        weights = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(20231222).multinomial(
                    n, np.full(n, 1.0 / n), size=4000
                ),
            ]
        )
        for layer in LAYERS:
            a = arm + "_" + layer
            pred = prev.metrics(weights @ prev.daily(q, a))
            for alt in tags:
                if alt == arm:
                    continue
                b = alt + "_" + layer
                current = prev.metrics(weights @ prev.daily(q, b))
                diff = pred - current
                low, high = np.quantile(diff[1:], [0.025, 0.975], axis=0)
                for i, e in enumerate(EVENTS):
                    shift = (q[a + "_" + e] - q[b + "_" + e]).abs()
                    out.append(
                        dict(
                            arm=arm,
                            year=year,
                            period=period,
                            layer=layer,
                            reference=alt,
                            event=e,
                            days=n,
                            races=q.race_id.nunique(),
                            runners=len(q),
                            baseline=current[0, i],
                            candidate=pred[0, i],
                            delta=diff[0, i],
                            low=low[i],
                            high=high[i],
                            changed=int(shift.gt(0).sum()),
                            max_move=shift.max(),
                        )
                    )
    return pd.DataFrame(out), c.file_sha(path)


def evaluate(name, close=False):
    tables = []
    receipts = {}
    for year in ("2023", "2022"):
        table, sha = compare(year, name)
        receipts[year] = sha
        tables.append(table)
    scores = pd.concat(tables, ignore_index=True)
    selected = scores.query("reference=='control' and period=='year'")
    results = {
        f"{r.year}_{r.layer}_{r.event}": [r.delta, r.low, r.high]
        for r in selected.itertuples()
    }
    assert len(results) == 12
    print(
        name,
        scores[scores.period.eq("year")]
        .pivot(index=["year", "reference", "layer"], columns="event", values="delta")[
            EVENTS
        ]
        .to_string(float_format="%.9f"),
    )
    path = DOC / ("gap-five-" + name + ".csv")
    scores.to_csv(path, index=False, float_format="%.14g")
    targeted = (
        selected.event.ne("win")
        if name in ("one", "five")
        else selected.event.eq("win")
        if name == "four"
        else selected.event.notna()
    )
    passed = bool(
        selected.loc[targeted, "delta"].lt(0).all()
        and selected.loc[~targeted, "delta"].le(0).all()
    )
    strict = bool(selected.delta.lt(0).all())
    verdict = "IMPROVES" if strict else "NOT_CONFIRMED"
    label = (
        "6項目の改善を確認。既読期間のため追加確認まで保留。"
        if strict
        else "全6指標の改善は未達。"
    )
    if not strict:
        label += (
            "固定項目を除く目標は達成。追加検証まで保留。"
            if passed
            else "各年の対象指標改善・他指標維持が揃わず見送り。"
        )
    receipt = dict(
        predictions=receipts,
        code=c.file_sha(Path(__file__)),
        protocol=c.file_sha(PLAN),
        scores=c.file_sha(path),
        strict=strict,
        targeted=passed,
        metrics=results,
    )
    c.write(OUT / (name + "-scores.json"), c.seal(receipt, "score_sha"))
    if close:
        item = entry(name)
        if item["result"] is None:
            ledger.close(item["id"], verdict, results, label)
        else:
            assert (
                item["result"]["metrics"] == results
                and item["result"]["verdict"] == verdict
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", nargs="+", choices=list(ARMS))
    parser.add_argument("--close", action="store_true")
    args = parser.parse_args()
    for name in args.arm:
        evaluate(name, args.close)
