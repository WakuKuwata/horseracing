"""Compare residuals at similar frozen win forecasts. No training or serving."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .market_progress import DOC, EVENTS, K, OUT, c, cols

DEST = OUT.parent / "gap-research-v1"
MAIN = ["year", "size_bin", "band"]


def load():
    source = c.sealed(c.read(OUT / "report.json"), "report_sha")
    for file, key in (("adopted", "predictions"), ("prices", "prices")):
        assert c.file_sha(OUT / f"{file}.parquet") == source[key]
    z = pd.read_parquet(
        OUT / "adopted.parquet", columns=K + ["surface"] + EVENTS + cols("new")
    )
    assert z[EVENTS].notna().all().all()
    z[EVENTS] = z[EVENTS].astype(float)
    z["size_n"] = z.groupby("race_id").win.transform("size")
    z = z.merge(pd.read_parquet(OUT / "prices.parquet"), on=K, validate="one_to_one")
    assert z.groupby("race_id").win.transform("size").eq(z.size_n).all()
    assert z.win.eq(z.actual_return.gt(0)).all() and z.odds10_win.ge(1).all()
    assert len(z) == 88643 and z.race_id.nunique() == 6490
    assert np.allclose(
        z.groupby("race_id")[cols("new")].sum(), z.groupby("race_id")[EVENTS].sum()
    )
    assert (z.new_win > 0).all()
    z["year"] = z.race_date.str[:4]
    z["size_bin"] = np.digitize(z.size_n, [10, 14])
    z["band"] = np.ceil(z.new_win * 100).astype(int)
    z["fine"] = np.ceil(z.new_win * 200).astype(int)
    z["q"] = probability(z, "odds10_win")
    z["p2"] = np.ceil(z.new_top2 * 50).astype(int)
    z["p3"] = np.ceil(z.new_place * 100 / 3).astype(int)
    return z


def probability(z, field):
    raw = 1 / z[field]
    q = raw / raw.groupby(z.race_id).transform("sum")
    assert np.allclose(q.groupby(z.race_id).sum(), 1)
    return q


def matched_late(z):
    # Same races and same frozen forecasts for both quotes.
    parts = []
    for folder, file, hurdle in (
        ("stable-v7-roi-prices-20261202-v1", "prices.parquet", False),
        (
            "stable-hurdle-expanded-quote-replay-20261203-v1",
            "price-coverage.parquet",
            True,
        ),
    ):
        root = OUT.parent / folder
        report = c.sealed(c.read(root / "report.json"), "report_sha")
        assert c.file_sha(root / file) == report["outputs"][file]
        filters = [("slot", "=", "t30")]
        if not hurdle:
            filters += [("market", "=", "win"), ("source_book", "=", "archive_proxy")]
        prices = pd.read_parquet(root / file, filters=filters)
        if not hurdle:
            assert not prices.refunded.any()
            prices = prices.rename(
                columns={"price_low": "win_quote", "payout_yen": "win_payout"}
            )
        prices["quoted_n"] = prices.groupby("race_id").horse_id.transform("size")
        parts.append(prices[K + ["win_quote", "win_payout", "quoted_n"]])
    both = z.merge(pd.concat(parts), on=K, validate="one_to_one")
    n = both.groupby("race_id").win.transform("size")
    valid = (
        both.win_quote.ge(1)
        & np.isfinite(both.win_quote)
        & both.actual_return.eq(both.win_payout)
        & both.size_n.eq(n)
        & both.quoted_n.eq(n)
    )
    both = both.loc[valid.groupby(both.race_id).transform("all")].copy()
    both["q30"] = probability(both, "win_quote")
    # For incremental movements, stratify by morning market probability as well.
    both["morning"] = np.ceil(both.q * 100).astype(int)
    return both


def contrast(z, variant, keys=MAIN, quote="q", ref="new_win", factor=1.5):
    """Within-stratum high vs low gap with date-clustered sandwich CI."""
    high = z[quote] > factor * z[ref]
    low = z[quote] * factor < z[ref]
    a = z.loc[high | low].copy()
    a["high"] = high[high | low].astype(float)
    r = a.groupby(keys).high.transform("mean")
    a = a[(r > 0) & (r < 1)]
    out = dict(
        variant=variant,
        races=z.race_id.nunique(),
        rows=len(z),
        eligible_high=int(high.sum()),
        eligible_low=int(low.sum()),
        matched_races=a.race_id.nunique(),
        days=a.race_date.nunique(),
        high=int(a.high.sum()),
        low=int(len(a) - a.high.sum()),
    )
    if len(a) == 0:
        return out
    b = a.groupby(keys)
    out["strata"] = b.ngroups
    x = (a.high - b.high.transform("mean")).to_numpy()
    values = a[EVENTS].to_numpy(float) * 100
    p = a[cols("new")].to_numpy(float) * 100
    y = values - p
    norm = x @ x
    beta = (x @ y) / norm
    for side, weight in (("high", np.maximum(x, 0)), ("low", np.maximum(-x, 0))):
        np.testing.assert_allclose(weight.sum(), norm)
        out[side + "_quote"] = 100 * weight @ a[quote].to_numpy() / norm
        for i, k in enumerate(EVENTS):
            out[side + "_pred_" + k] = weight @ p[:, i] / norm
            out[side + "_actual_" + k] = weight @ values[:, i] / norm
    resid = (
        y
        - 100
        * (
            b[EVENTS].transform("mean").to_numpy()
            - b[cols("new")].transform("mean").to_numpy()
        )
        - x[:, None] * beta
    )
    score = (
        pd.DataFrame(resid * x[:, None] / norm).groupby(a.race_date.to_numpy()).sum()
    )
    g = len(score)
    dof = len(a) - b.ngroups - 1
    # Suppress misleading intervals for comparisons with very little support.
    if g >= 30 and min(out["high"], out["low"]) >= 20 and dof > 0:
        half = t.ppf(0.975, g - 1) * np.sqrt(
            (score**2).sum().to_numpy() * g / (g - 1) * (len(a) - 1) / dof
        )
    else:
        half = np.full(3, np.nan)
    for i, k in enumerate(EVENTS):
        np.testing.assert_allclose(
            beta[i],
            out["high_actual_" + k]
            - out["high_pred_" + k]
            - out["low_actual_" + k]
            + out["low_pred_" + k],
            atol=1e-10,
        )
        out[k] = beta[i]
        out[k + "_lo"] = beta[i] - half[i]
        out[k + "_hi"] = beta[i] + half[i]
    return out


def variants(z):
    yield contrast(z, "main")
    yield contrast(z, "half_point", ["year", "size_bin", "fine"])
    yield contrast(z, "exact_size", ["year", "size_n", "band"])
    yield contrast(z, "band_only", ["band"])
    yield contrast(z, "three_bands", MAIN + ["p2", "p3"])
    yield contrast(z, "same_race", ["race_id", "band"])
    yield contrast(z, "moderate", factor=1.25)
    for year, f in z.groupby("year"):
        yield contrast(f, year)
    for band, f in z.groupby(pd.cut(z.band, [0, 2, 5, 10, 20, 100]), observed=True):
        yield contrast(f, f"band_{band.left}_{band.right}")
    both = matched_late(z)
    yield contrast(both, "common_10")
    yield contrast(both, "common_30", quote="q30")
    yield contrast(
        both, "movement", keys=MAIN + ["morning"], quote="q30", ref="q", factor=1.25
    )


def run():
    rows = []
    for name, frame in load().groupby("surface"):
        rows.extend(dict(surface=name, **v) for v in variants(frame))
    table = pd.DataFrame(rows)
    path = DOC / "gap-bands.csv"
    table.to_csv(path, index=False, float_format="%.7f")
    DEST.mkdir(parents=True, exist_ok=True)
    c.write(
        DEST / "bands.json",
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                csv=c.file_sha(path),
                sources={
                    key: c.file_sha(OUT.parent / key / "report.json")
                    for key in (
                        OUT.name,
                        "stable-v7-roi-prices-20261202-v1",
                        "stable-hurdle-expanded-quote-replay-20261203-v1",
                    )
                },
            ),
            "bands_sha",
        ),
    )
    print(
        table[
            [
                "surface",
                "variant",
                "races",
                "matched_races",
                "days",
                "high",
                "low",
                "win",
                "win_lo",
                "win_hi",
                "top2",
                "top2_lo",
                "top2_hi",
                "place",
                "place_lo",
                "place_hi",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
