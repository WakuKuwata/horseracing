"""Paired, date-clustered checks of the four pre-registered proposals."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import validation_ledger as ledger
from .gap_fit_score import AR, LONG, K, EVENTS, LAYERS, DOC, c, cols, daily, metrics
from .four_check_inputs import OUT

PLAN = Path(__file__).with_name("four_check_protocol.json")
P = c.read(PLAN)
ARMS = {
    "dirt": {"locked": "plain", "combo": "locked"},
    "turf": {"expert": None, "direct": None},
}
YEARS = ["2024", "2025"]


def entry(arm):
    [item] = [v for v in ledger.read()["entries"] if v["id"] == P["id"] + "-" + arm]
    assert item["protocol"] == c.file_sha(PLAN) and item["frozen_before_scoring"]
    assert item["periods"] == P["periods"] and item["question"] == P[arm]
    return item


def load(surface):
    source = AR / "market-progress-v1/adopted.parquet"
    assert c.sealed(c.read(source.with_name("report.json")), "report_sha")[
        "predictions"
    ] == c.file_sha(source)
    past = pd.read_parquet(
        source,
        filters=[
            ("surface", "=", surface),
            ("race_date", ">=", "2024-01-01"),
            ("race_date", "<", "2026-01-01"),
        ],
    ).sort_values(K)
    inputs = {}
    parts = []
    for year in YEARS:
        path = OUT / surface / (year + ".parquet")
        rec = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
        assert rec["sha"] == c.file_sha(path) and rec["odds_invariant"]
        inputs[year] = rec["pred_sha"]
        z = pd.read_parquet(path)
        assert z.race_date.str.startswith(year).all()
        labels = pd.read_parquet(
            LONG / f"year={year}/labels.parquet", columns=K + EVENTS
        )
        truth = z[K].merge(labels, on=K, validate="1:1")
        np.testing.assert_array_equal(truth[K + EVENTS], z[K + EVENTS])
        parts.append(z)
    z = pd.concat(parts).sort_values(K).reset_index(drop=True)
    np.testing.assert_array_equal(z[K + EVENTS], past[K + EVENTS])
    np.testing.assert_allclose(
        z[cols("control_final")], past[cols("new")], atol=1e-10, rtol=0
    )
    z[EVENTS] = z[EVENTS].astype(float)
    assert z.race_date.nunique() == 213 and not z.duplicated(K).any()
    prev = "dirt" if surface == "dirt" else "one"
    for yr in ["2022", "2023"]:
        seen = pd.read_parquet(
            AR / f"gap-five-v1/{prev}/{yr}.parquet", columns=["race_date", "race_id"]
        )
        for name in seen:
            assert set(z[name]).isdisjoint(seen[name])
    small = z.groupby("race_id").win.transform("size").lt(8)
    totals = z.groupby("race_id")[EVENTS].sum()
    for layer in LAYERS:
        base = z[cols("control_" + layer)].to_numpy(float)
        for arm in [
            "control",
            *ARMS[surface],
            *(["plain"] if surface == "dirt" else []),
        ]:
            fields = cols(arm + "_" + layer)
            p = z[fields].to_numpy(float)
            assert np.isfinite(p).all() and p.min() > 0 and p.max() <= 1 + 1e-10
            assert np.diff(p, axis=1).min() >= -1e-10
            np.testing.assert_allclose(
                z.groupby("race_id")[fields].sum(), totals, atol=1e-8, rtol=0
            )
            np.testing.assert_allclose(p[small, 1], p[small, 2], atol=1e-10, rtol=0)
            np.testing.assert_allclose(p[small], base[small], atol=1e-10, rtol=0)
            if arm == "direct":
                np.testing.assert_array_equal(p[:, 0], base[:, 0])
            if layer == "raw":
                if arm in ("locked", "plain", "expert"):
                    np.testing.assert_array_equal(p[:, 1:], base[:, 1:])
                if arm == "combo":
                    np.testing.assert_array_equal(p[:, 0], z.locked_raw_win)
    return z, inputs


def compare(z, surface):
    spans = {"pooled": z}
    for year in YEARS:
        q = z[z.race_date.str.startswith(year)]
        spans[year] = q
        first = q.race_date.str[5:7].lt("07")
        spans[year + "H1"] = q[first]
        spans[year + "H2"] = q[~first]
    rows = []
    for span, q in spans.items():
        q = q.reset_index(drop=True)
        n = q.race_date.nunique()
        weights = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(20231222).multinomial(
                    n, np.full(n, 1 / n), size=4000
                ),
            ]
        )
        for layer in LAYERS:
            cache = {}
            for arm, other in ARMS[surface].items():
                for ref in ["control", other] if other else ["control"]:
                    a = arm + "_" + layer
                    b = ref + "_" + layer
                    for key in (a, b):
                        if key not in cache:
                            cache[key] = metrics(weights @ daily(q, key))
                    diff = cache[a] - cache[b]
                    lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
                    for i, event in enumerate(EVENTS):
                        shift = (q[a + "_" + event] - q[b + "_" + event]).abs()
                        rows.append(
                            dict(
                                surface=surface,
                                arm=arm,
                                reference=ref,
                                period=span,
                                layer=layer,
                                event=event,
                                days=n,
                                races=q.race_id.nunique(),
                                runners=len(q),
                                baseline=cache[b][0, i],
                                candidate=cache[a][0, i],
                                delta=diff[0, i],
                                low=lo[i],
                                high=hi[i],
                                changed=int(shift.gt(1e-12).sum()),
                                max_move=shift.max(),
                            )
                        )
    return pd.DataFrame(rows)


def judge(arm, table):
    primary = table[
        table.period.isin(YEARS + ["pooled"])
        & table.reference.eq("control")
        & table.arm.eq(arm)
    ]
    results = {
        f"{r.period}_{r.layer}_{r.event}": [r.delta, r.low, r.high]
        for r in primary.itertuples()
    }
    assert len(results) == 18
    targets = {
        "locked": ["win"],
        "expert": ["win"],
        "direct": ["top2", "place"],
        "combo": EVENTS,
    }
    target = primary.event.isin(targets[arm])
    passed = bool(
        primary.loc[target, "delta"].lt(0).all() and primary.delta.le(0).all()
    )
    strict = bool(primary.delta.lt(0).all())
    label = (
        "全6項目改善。既読期間のため保留。"
        if strict
        else "固定項目を除く目標達成。全6項目の改善はなく保留。"
        if passed
        else "年別と通算で対象指標の改善と他指標の維持がそろわず見送り。"
    )
    return dict(strict=strict, targeted=passed, metrics=results, decision=label)


def evaluate(surface, close):
    items = {arm: entry(arm) for arm in ARMS[surface]}
    z, inputs = load(surface)
    table = compare(z, surface)
    path = DOC / f"four-check-{surface}.csv"
    table.to_csv(path, index=False, float_format="%.14g")
    print(
        table[table.period.isin(YEARS + ["pooled"])]
        .pivot(
            index=["arm", "reference", "period", "layer"],
            columns="event",
            values="delta",
        )[EVENTS]
        .to_string(float_format="%.9f")
    )
    decisions = {}
    for arm, item in items.items():
        result = judge(arm, table)
        decisions[arm] = result
        print(arm, result["decision"])
        verdict = "IMPROVES" if result["strict"] else "NOT_CONFIRMED"
        if item["result"]:
            assert (
                item["result"]["metrics"] == result["metrics"]
                and item["result"]["verdict"] == verdict
            )
        elif close:
            ledger.close(item["id"], verdict, result["metrics"], result["decision"])
    receipt = dict(
        inputs=inputs,
        protocol=c.file_sha(PLAN),
        scores=c.file_sha(path),
        code=c.file_sha(__file__),
        decisions=decisions,
    )
    c.write(OUT / f"{surface}-scores.json", c.seal(receipt, "score_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("surface", nargs="+", choices=list(ARMS))
    parser.add_argument("--close", action="store_true")
    args = parser.parse_args()
    for surface in args.surface:
        evaluate(surface, args.close)
