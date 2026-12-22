"""Measure residual bias and settlement separately. No odds used in any forecast."""

from pathlib import Path
import numpy as np
import pandas as pd
from .market_progress import K, OUT, DOC, groups, c, returns, sample


def day_counts(series):
    day, inv = np.unique(series, return_inverse=True)
    n = len(day)
    boot = np.random.default_rng(75761).multinomial(n, np.full(n, 1 / n), size=4000)
    return np.vstack([np.ones(n), boot]), inv


def ratios(z):
    w, idx = day_counts(z.race_date)

    def total(val):
        return w @ np.bincount(idx, weights=np.asarray(val, float))

    a = {}
    for k in ["old", "new"]:
        p = z[k + "_win"]
        hits = z.win.astype(float)
        odds = z.odds10_win
        buy = (p * odds > 1).astype(float)
        count = total(buy)
        a[k] = dict(
            nll=total(-np.log(p) * hits) / total(hits),
            predicted=100 * total(buy * p) / count,
            observed=100 * total(buy * hits) / count,
            expected=100 * total(buy * p * odds) / count,
            quote_hits=100 * total(buy * hits * odds) / count,
            realized=total(buy * z.actual_return) / count,
        )
    a["diff"] = {k: a["new"][k] - a["old"][k] for k in a["new"]}
    a["market"] = dict(nll=total(-np.log(z.market) * hits) / total(hits))
    for name, stats in a.items():
        for key, v in stats.items():
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            yield dict(model=name, metric=key, estimate=v[0], lo=lo, hi=hi)


def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert c.file_sha(OUT / "adopted.parquet") == proof["predictions"]
    assert c.file_sha(OUT / "prices.parquet") == proof["prices"]
    z = pd.read_parquet(OUT / "adopted.parquet").merge(
        pd.read_parquet(OUT / "prices.parquet"), on=K, validate="one_to_one"
    )
    assert len(z) == 88643 and z.race_id.nunique() == 6490
    assert len(z[sample(z)]) == 48716
    q = 1 / z.odds10_win
    z["market"] = q / q.groupby(z.race_id).transform("sum")
    rows = []
    for name in ["old", "new"]:
        p = z[name + "_win"]
        side = groups(p, z.market)
        for key, mask in [
            ("all", p.gt(0)),
            ("5-10", p.between(0.05, 0.10, inclusive="right")),
            ("10-15", p.between(0.10, 0.15, inclusive="right")),
            *[
                (f"{a}-{a + 1}", p.between(a / 100, (a + 1) / 100, inclusive="right"))
                for a in range(35)
            ],
        ]:
            for code, group in [(1, "higher"), (0, "near"), (-1, "lower")]:
                sel = z[mask & (side == code)]
                if len(sel):
                    rows.append(dict(band=key, group=group, **returns(sel, name)))
    band = DOC / "market-progress-bands.csv"
    pd.DataFrame(rows).to_csv(band, index=False)
    out = []
    for key, sub in [("all", z), *z.groupby(z.race_date.str[:4])]:
        out.extend(dict(period=key, **v) for v in ratios(sub))
    a = pd.DataFrame(out)
    file = DOC / "market-progress-returns.csv"
    a.to_csv(file, index=False)
    print(
        a.loc[a.period.eq("all") | (a.metric.eq("realized") & a.model.eq("new"))]
        .round(5)
        .to_string(index=False)
    )
    c.write(
        OUT / "check.json",
        c.seal(
            dict(
                inputs=proof["report_sha"],
                code=c.file_sha(Path(__file__)),
                returns=c.file_sha(file),
                bands=c.file_sha(band),
            ),
            "check_sha",
        ),
    )


if __name__ == "__main__":
    run()
