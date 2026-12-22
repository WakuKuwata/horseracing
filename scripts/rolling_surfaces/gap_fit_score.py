"""Score the two pre-registered 2023 comparisons, including all other runners."""

import argparse
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scripts import validation_ledger as ledger
from .gap_fit_inputs import K, OUT, LONG, AR, c

DOC = c.ROOT / "docs/research"
PROTOCOL = Path(__file__).with_name("gap_fit_protocol.json")
P = c.read(PROTOCOL)
EVENTS = ["win", "top2", "place"]
LAYERS = ["raw", "final"]
TRUTH = {
    "turf": AR / "turf-three-year-2023-v1/predictions.parquet",
    "dirt": AR / "rolling-dirt-end5-v1/history/predictions.parquet",
}
COUNTS = {"turf": (1590, 21314), "dirt": (1561, 22372)}


def plan(year):
    return PROTOCOL if year == "2023" else PROTOCOL.with_name("gap_fit_confirm.json")


def arms(surface, year):
    return ["both", *P[surface]["diagnostic"]] if year == "2023" else ["both"]


def location(surface, year):
    return surface if year == "2023" else surface + year


def entry(surface, year="2023"):
    protocol = plan(year)
    params = c.read(protocol)
    eid = params["id"] + "-" + surface
    [item] = [v for v in ledger.read()["entries"] if v["id"] == eid]
    assert item["protocol"] == hashlib.sha256(protocol.read_bytes()).hexdigest()
    assert item["periods"] == [params["evaluation"]] and item["frozen_before_scoring"]
    return item


def cols(tag):
    return [tag + "_" + k for k in EVENTS]


def load(surface, year="2023"):
    entry(surface, year)
    path = OUT / location(surface, year) / "predictions.parquet"
    data = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert data["sha"] == c.file_sha(OUT / "inputs.parquet")
    if surface == "dirt":
        receipt = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
        assert receipt["sha"] == c.file_sha(path)
    else:
        receipt = c.sealed(c.read(path.with_name("report.json")), "report_sha")
        assert receipt["predictions"] == c.file_sha(path)
    assert receipt["odds_invariant"]
    counts = (
        COUNTS if year == "2023" else {"turf": (1552, 20723), "dirt": (1612, 22650)}
    )
    ref_path = (
        TRUTH[surface]
        if year == "2023" or surface == "dirt"
        else AR / "turf-layers-v1/2022.parquet"
    )
    z = pd.read_parquet(path).sort_values(K).reset_index(drop=True)
    assert not z.duplicated(K).any()
    assert (
        z.race_date.str.startswith(year + "-").all()
        and z.race_date.nunique() == {"2023": 107, "2022": 108}[year]
    )
    assert (z.race_id.nunique(), len(z)) == counts[surface]
    ref = pd.read_parquet(
        ref_path,
        columns=K + EVENTS,
        filters=[
            ("race_date", "<", str(int(year) + 1) + "-01-01"),
            ("race_date", ">=", year + "-01-01"),
        ],
    )
    for other in [
        ref,
        pd.read_parquet(LONG / f"year={year}/labels.parquet", columns=K + EVENTS),
    ]:
        match = z[K].merge(other, on=K, validate="one_to_one")
        np.testing.assert_array_equal(match[K], z[K])
        np.testing.assert_array_equal(
            match[EVENTS].to_numpy(float), z[EVENTS].to_numpy(float)
        )
    source = AR / "market-progress-v1/adopted.parquet"
    assert c.sealed(c.read(source.with_name("report.json")), "report_sha")[
        "predictions"
    ] == c.file_sha(source)
    past = pd.read_parquet(source, columns=["race_date", "race_id"])
    assert not set(z.race_date) & set(past.race_date) and not set(z.race_id) & set(
        past.race_id
    )
    assert (
        past.race_date.min() == P["selection"][0]
        and past.race_date.max() == P["selection"][1]
    )
    z[EVENTS] = z[EVENTS].astype(float)
    by = z.groupby("race_id")
    n = by.win.transform("size")
    np.testing.assert_array_equal(
        by[EVENTS].sum(),
        np.column_stack(
            [np.ones(len(by)), np.full(len(by), 2), np.where(by.size() < 8, 2, 3)]
        ),
    )
    for arm in ["control", *arms(surface, year)]:
        for layer in LAYERS:
            targets = cols(arm + "_" + layer)
            probs = z[targets].to_numpy(float)
            assert (
                np.isfinite(probs).all()
                and (probs >= 0).all()
                and (probs <= 1 + 1e-10).all()
            )
            assert (np.diff(probs, axis=1) >= -1e-9).all() and (probs[:, 0] > 0).all()
            np.testing.assert_allclose(
                probs[n.lt(8), 1], probs[n.lt(8), 2], atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                by[targets].sum(), by[EVENTS].sum(), atol=1e-8, rtol=0
            )
    return z


def daily(z, tag):
    pred = z[cols(tag)].to_numpy(float)
    y = z[EVENTS].to_numpy(float)
    loss = (pred - y) ** 2
    loss[:, 0] = -y[:, 0] * np.log(pred[:, 0])
    return (
        pd.DataFrame(np.c_[loss, y[:, 0], np.ones(len(y))])
        .groupby(z.race_date)
        .sum()
        .to_numpy()
    )


def metrics(aggregate):
    return aggregate[:, :3] / aggregate[:, [3, 4, 4]]


def summarize(z, surface, year="2023"):
    rows = []
    for span, mask in [
        (year, z.race_date.str.startswith(year)),
        ("H1", z.race_date < year + "-07-01"),
        ("H2", z.race_date >= year + "-07-01"),
    ]:
        t = z.loc[mask].reset_index(drop=True)
        n = t.race_date.nunique()
        weights = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(20231222).multinomial(
                    n, np.full(n, 1.0 / n), size=4000
                ),
            ]
        )
        for layer in LAYERS:
            base = "control_" + layer
            current = metrics(weights @ daily(t, base))
            for arm in arms(surface, year):
                tag = arm + "_" + layer
                new = metrics(weights @ daily(t, tag))
                delta = new - current
                low, high = np.quantile(delta[1:], [0.025, 0.975], axis=0)
                for i, e in enumerate(EVENTS):
                    inc = t[tag + "_" + e] - t[base + "_" + e]
                    rows.append(
                        dict(
                            surface=surface,
                            period=span,
                            days=n,
                            races=t.race_id.nunique(),
                            runners=len(t),
                            arm=arm,
                            layer=layer,
                            event=e,
                            baseline=current[0, i],
                            candidate=new[0, i],
                            delta=delta[0, i],
                            low=low[i],
                            high=high[i],
                            changed=int(inc.abs().gt(1e-12).sum()),
                            mean_abs_move=inc.abs().mean(),
                        )
                    )
    return pd.DataFrame(rows)


def groups(z, surface):
    extra = pd.read_parquet(OUT / "inputs.parquet")
    x = z.merge(extra, on=K, validate="one_to_one", how="left", indicator=True)
    assert x.pop("_merge").eq("both").all()
    if surface == "turf":
        x["paired"] = x.cha_paired_result.fillna(-1)
        x["last"] = (
            pd.cut(
                x.cha_last_index,
                [-np.inf, 19, 24, np.inf],
                labels=["low", "mid", "high"],
            )
            .astype("str")
            .fillna("missing")
        )
        groups = [["paired"], ["last"], ["paired", "last"]]
    else:
        x["entry"] = x.nyukyu_nth.clip(upper=4).fillna(-1)
        x["slope"] = x.cyb_course_slope.fillna(-1)
        groups = [["entry"], ["slope"], ["entry", "slope"]]
    rows = []
    for keys in groups:
        for key, t in x.groupby(keys, dropna=False):
            for layer in LAYERS:
                for e in EVENTS:
                    p = t["control_" + layer + "_" + e]
                    q = t["both_" + layer + "_" + e]
                    rows.append(
                        dict(
                            surface=surface,
                            feature="+".join(keys),
                            level="/".join(map(str, key)),
                            runners=len(t),
                            races=t.race_id.nunique(),
                            layer=layer,
                            event=e,
                            observed=t[e].mean(),
                            control=p.mean(),
                            candidate=q.mean(),
                            control_error=t[e].mean() - p.mean(),
                            candidate_error=t[e].mean() - q.mean(),
                        )
                    )
    return pd.DataFrame(rows)


def run(surface, close, year):
    z = load(surface, year)
    dest = location(surface, year)
    table = summarize(z, surface, year)
    seg = groups(z, surface)
    prefix = DOC / ("gap-fit-" + dest)
    detail = prefix.with_name(prefix.name + "-groups.csv")
    main = prefix.with_suffix(".csv")
    table.to_csv(main, index=False, float_format="%.13g")
    seg.to_csv(detail, index=False, float_format="%.13g")
    t = table.query("period==@year and arm=='both'")
    metrics = {
        r.layer + "_" + r.event: [r.delta, r.low, r.high] for r in t.itertuples()
    }
    assert len(metrics) == 6
    print(
        surface,
        table.pivot(
            index=["arm", "layer", "period"], columns="event", values="delta"
        ).to_string(float_format="%.8f"),
    )
    print(
        t[
            ["layer", "event", "baseline", "candidate", "delta", "low", "high"]
        ].to_string(index=False, float_format="%.9f")
    )
    receipt = dict(
        source=c.file_sha(OUT / dest / "predictions.parquet"),
        code=c.file_sha(Path(__file__)),
        plan=c.file_sha(plan(year)),
        scores=c.file_sha(main),
        detail=c.file_sha(detail),
        metrics=metrics,
    )
    c.write(OUT / dest / "scores.json", c.seal(receipt, "scores_sha"))
    if close:
        item = entry(surface, year)
        ok = t.delta.lt(0).all()
        verdict = "IMPROVES" if ok else "NOT_CONFIRMED"
        decision = (
            "6指標改善。SEENのため追加確認まで保留。"
            if ok
            else "2項目を同時追加した主案は元・補正後の6指標同時改善を満たさず見送り。"
        )
        if year == "2022" and surface == "turf":
            verdict = "OTHER"
            decision = "前半のv31履歴不足により診断のみ。"
        if item["result"] is None:
            print(ledger.close(item["id"], verdict, metrics, decision))
        else:
            assert (
                item["result"]["metrics"] == metrics
                and item["result"]["verdict"] == verdict
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("surface", choices=list(TRUTH))
    parser.add_argument("--close", action="store_true")
    parser.add_argument("--year", choices=["2022", "2023"], default="2023")
    args = parser.parse_args()
    run(args.surface, args.close, args.year)
