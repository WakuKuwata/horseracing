"""Paired calendar-day comparisons against frozen market groups."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import flat_podium as fit

OUT, K, c, BASE, EVENTS = fit.OUT, fit.K, fit.c, fit.BASE, fit.EVENTS
METRICS = ["win_nll", "top2_brier", "place_brier", "market_pp"]
DOC = c.ROOT / "docs/research/flat-podium.csv"
PERIODS = ["all", "2024", "2025", "2026", "2025+", "latest_year"]
DRAWS = 4000


def periods(dates):
    years = dates.str[:4]
    yield "all", dates.ge("2024")
    yield "2025+", dates.ge("2025")
    yield "latest_year", dates.ge("2025-11-02")
    for year in sorted(years.unique()):
        yield year, years.eq(year)
        h1 = dates.str[5:7].lt("07")
        yield year + "H1", years.eq(year) & h1
        yield year + "H2", years.eq(year) & ~h1


def prepared(name):
    lock = c.sealed(c.read(OUT / "prices.json"), "prices_sha")
    source = next(s for s in lock["sources"] if s["surface"] == name)
    proof = c.sealed(c.read(OUT / (name + ".json")), "fit_sha")
    assert proof["plan"] == c.file_sha(OUT / "plan.json")
    assert c.read(OUT / "plan.json")["plan"] == fit.PLAN
    assert source["file_sha"] == proof["predictions"] == c.file_sha(source["path"])
    assert lock["prices"] == c.file_sha(OUT / "prices.parquet")
    z = pd.read_parquet(source["path"]).merge(
        pd.read_parquet(OUT / "prices.parquet"), how="left", on=K, validate="one_to_one"
    )
    by = z.groupby("race_id", sort=False)
    market = z.odds10_win.notna()
    assert market.groupby(z.race_id).nunique().eq(1).all()
    q = 1 / z.odds10_win
    q = q / q.groupby(z.race_id).transform("sum")
    z["group"] = np.select(
        [q < z.base_win * 2 / 3, q > z.base_win * 1.5, market], [1, -1, 0], default=2
    )
    z["active"] = by.win.transform("size").ge(8)
    assert by.win.sum().eq(1).all()
    return z, list(next(iter(proof["folds"].values()))["fits"])


def forecasts(z, tags):
    truth = z[EVENTS].to_numpy(float)
    base = z[BASE].to_numpy(float)
    first = np.flatnonzero(~z.race_id.duplicated())
    sums = np.add.reduceat(truth, first, axis=0)
    for tag in ["base", *tags]:
        y = z[[tag + "_" + k for k in EVENTS]].to_numpy(float)
        np.testing.assert_allclose(
            np.add.reduceat(y, first, axis=0), sums, atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(y[~z.active], base[~z.active])
        assert y.min() > 0 and y.max() < 1 and np.diff(y, axis=1).min() >= 0
        if tag == "base":
            yield tag, base
        else:
            for w in fit.PLAN["blend"]:
                yield f"{tag}_b{w}", base + (y - base) * (w / 100)


def daily(z, p):
    y = z[EVENTS].to_numpy(float)
    loss = (p - y) ** 2
    loss[:, 0] = -np.log(p[:, 0]) * y[:, 0]
    cols = [loss, y[:, 0], np.ones(len(z))]
    for g in (1, -1):
        sel = z.group.eq(g).to_numpy(float)
        cols.extend([sel, (p - y) * sel[:, None]])
    return np.add.reduceat(
        np.column_stack(cols), np.flatnonzero(~z.race_date.duplicated()), axis=0
    )


def metrics(a):
    proper = a[:, :3] / a[:, [3, 4, 4]]
    gap = np.column_stack([np.abs(a[:, i + 1 : i + 4]) / a[:, [i]] for i in (5, 9)])
    return np.column_stack([proper, gap.mean(axis=1) * 100])


def compare(name):
    z, tags = prepared(name)
    assert z.race_date.is_monotonic_increasing
    inputs = {tag: daily(z, p) for tag, p in forecasts(z, tags)}
    dates = z.race_date.drop_duplicates()
    records = []
    for key, mask in periods(dates):
        q = z[z.race_date.isin(dates[mask])]
        ids = mask.to_numpy()
        n = int(ids.sum())
        counts = np.random.default_rng(45821).multinomial(
            n, np.full(n, 1 / n), size=DRAWS
        )
        weights = np.vstack([np.ones(n), counts])
        info = dict(
            surface=name,
            period=key,
            days=n,
            races=q.race_id.nunique(),
            rows=len(q),
            active_races=q[q.active].race_id.nunique(),
            market_races=q[q.group.ne(2)].race_id.nunique(),
            model_higher=q.group.eq(1).sum(),
            model_lower=q.group.eq(-1).sum(),
        )
        control = metrics(weights @ inputs["base"][ids])
        for tag, values in inputs.items():
            if tag == "base":
                continue
            cand = metrics(weights @ values[ids])
            delta = cand - control
            lo, hi = np.quantile(delta[1:], [0.025, 0.975], axis=0)
            rec = dict(**info, arm=tag, improved=bool((delta[0] < 0).all()))
            for k, vals in zip(
                METRICS,
                zip(control[0], cand[0], delta[0], lo, hi, strict=True),
                strict=True,
            ):
                for lab, val in zip(
                    ("base", "new", "delta", "lo", "hi"), vals, strict=True
                ):
                    rec[k + "_" + lab] = val
            records.append(rec)
    return records


def main():
    df = pd.DataFrame(compare("turf") + compare("dirt"))
    df.to_csv(DOC, index=False)
    elig = df[df.period.isin(PERIODS)].groupby(["surface", "arm"]).improved.sum()
    print(elig.groupby(level=0).nlargest(6))
    print(df.groupby(["surface", "period"]).improved.sum())
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                eligible=[list(k) for k in elig[elig.eq(len(PERIODS))].index],
                code=c.file_sha(Path(__file__)),
                prices=c.file_sha(OUT / "prices.json"),
                csv=c.file_sha(DOC),
                draws=DRAWS,
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    main()
