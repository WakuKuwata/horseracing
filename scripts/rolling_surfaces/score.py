"""Post-prediction comparisons under the turf all_3 scoring convention."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.jrdb_archive200.turf_transfer_chain_score import summary, t
from scripts.jrdb_morning184 import common as c

OUT = c.ROOT / "artifacts/jrdb-morning-dataset/rolling-surfaces-v1"
KEYS = ["race_date", "race_id", "horse_id", "horse_number"]
EVENTS = ("win", "top2", "place")


def observations(rows, prices, reference):
    x = rows[[*KEYS, *EVENTS]].copy()
    assert not x.duplicated(KEYS).any()
    for arm, side in [(reference, "control"), ("new", "candidate")]:
        p = rows[[arm + "_" + h for h in EVENTS]].to_numpy(float)
        assert (
            np.isfinite(p).all()
            and (p >= 0).all()
            and (p <= 1).all()
            and (np.diff(p, axis=1) >= -1e-12).all()
        )
        x[[side + "_corrected_" + h for h in EVENTS]] = p
    counts = x.groupby(KEYS[:2])[list(EVENTS)].sum()
    assert (
        counts.win.eq(1).all()
        and counts.top2.eq(2).all()
        and counts.place.isin([2, 3]).all()
    )
    for arm in ["control", "candidate"]:
        p = x.groupby(KEYS[:2])[[arm + "_corrected_" + h for h in EVENTS]].sum()
        np.testing.assert_allclose(p.to_numpy(), counts.to_numpy(float), atol=1e-5)
    y = x.merge(prices, on=KEYS, validate="one_to_one")
    n = y.groupby(KEYS[:2]).size()
    assert n.eq(x.groupby(KEYS[:2]).size().loc[n.index]).all()
    assert n.eq(prices.groupby(KEYS[:2]).size().loc[n.index]).all()
    inverse = 1 / y.odds10_win
    q = inverse / inverse.groupby([y.race_date, y.race_id]).transform("sum")
    base = y.control_corrected_win
    y["market_group"] = np.select(
        [q.lt(base * 2 / 3), q.gt(base * 1.5)],
        ["model_higher", "model_lower"],
        default="near",
    )
    return x, y


def compare(rows, prices, reference, scope):
    x, y = observations(rows, prices, reference)
    periods = {scope: x}
    for key, stamp in [
        ("year", x.race_date.str[:4]),
        (
            "half",
            x.race_date.str[:4] + np.where(x.race_date.str[5:7].lt("07"), "H1", "H2"),
        ),
    ]:
        for period, z in x.groupby(stamp):
            periods[period] = z
    if scope in ("fixed", "main"):
        periods["latest_year"] = x.loc[x.race_date.ge("2025-11-02")]
    data = {}
    comparison = []
    for period, z in periods.items():
        marked = y.loc[y.race_id.isin(z.race_id)]
        scores = summary(z, marked, ["corrected"])
        meta = dict(
            scope=scope,
            period=period,
            from_day=z.race_date.min(),
            to_day=z.race_date.max(),
            races=z.race_id.nunique(),
            runners=len(z),
            days=z.race_date.nunique(),
            market_races=marked.race_id.nunique(),
            market_runners=len(marked),
        )
        data[period] = dict(**meta, **scores)
        market = scores["market"]["corrected"]
        metric = dict(
            control=market["control"],
            candidate=market["candidate"],
            candidate_minus_control=market["absolute_error_macro_delta"],
            paired_day_95=market["absolute_error_macro_paired_day_95"],
        )
        for k, v in {**scores["proper"]["corrected"], "market_pp": metric}.items():
            m = 100 if k == "market_pp" else 1
            comparison.append(
                dict(
                    **meta,
                    metric=k,
                    base=m * v["control"],
                    new=m * v["candidate"],
                    delta=m * v["candidate_minus_control"],
                    low=m * v["paired_day_95"][0],
                    high=m * v["paired_day_95"][1],
                )
            )
    return data, comparison, y[KEYS + ["market_group"]]


def run(surface):
    folder = OUT / surface
    report = c.read(folder / ("replay.json" if surface == "dirt" else "report.json"))
    files = report if surface == "dirt" else c.sealed(report, "report_sha")["files"]

    def read(k):
        path = folder / (k + ".parquet")
        assert c.file_sha(path) == files[k]
        return pd.read_parquet(path)

    rows, extra = read("predictions"), read("supplement")
    assert not set(rows.race_id).intersection(extra.race_id)
    assert rows.race_date.between("2024-01-01", "2026-11-01").all()
    market = OUT / "market" / "market.parquet"
    receipt = c.sealed(c.read(market.with_name("receipt.json")), "receipt_sha")
    assert c.file_sha(market) == receipt["file_sha"]
    prices = pd.read_parquet(market)
    cases = dict(main=(rows, "base"), early=(extra, "base"))
    if surface == "dirt":
        cases["fixed"] = (rows.loc[rows.race_date.ge("2025-01-01")], "live")
    payload = {}
    comparisons = []
    for scope, (frame, ref) in cases.items():
        stats, result, groups = compare(frame, prices, ref, scope)
        groups.to_parquet(folder / (scope + "-groups.parquet"), index=False)
        payload[scope] = stats
        comparisons.extend(result)
    table = pd.DataFrame(comparisons)
    table.to_csv(folder / "comparison.csv", index=False)
    print(
        surface,
        table.loc[
            table.period.isin(cases),
            [
                "period",
                "races",
                "market_races",
                "metric",
                "base",
                "new",
                "delta",
                "low",
                "high",
            ],
        ].to_string(index=False),
    )
    c.write(
        folder / "scores.json",
        c.seal(
            dict(
                summary=payload,
                protocol=c.file_sha(Path(__file__).with_name("protocol.json")),
                prices=receipt["file_sha"],
                scorer=c.file_sha(t.archive.SCORER),
                code=c.file_sha(__file__),
                predictions=c.file_sha(folder / "predictions.parquet"),
                early=c.file_sha(folder / "supplement.parquet"),
                result=c.file_sha(folder / "comparison.csv"),
            ),
            "scores_sha",
        ),
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or ("hurdle", "dirt"):
        run(name)
