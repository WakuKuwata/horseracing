"""Rebuild dated out-of-sample parent outputs before fitting each three-year correction."""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import turf_three_year_2023_fit as locked
from scripts.jrdb_morning184 import common as c

fit = locked.fit
FIRST = dt.date(2026, 7, 1)


def period(anchor):
    c.require(anchor.day == 1 and anchor.month in (1, 7), "TURF_ROLLING_NOT_HALF_YEAR")
    return (
        anchor.replace(year=anchor.year - 3),
        anchor - dt.timedelta(days=8),
        dt.date(anchor.year, 7, 1)
        if anchor.month == 1
        else dt.date(anchor.year + 1, 1, 1),
    )


def evidence():
    locked.lock()
    files = [
        fit.OUT / "all_3.json",
        fit.OUT / "source.json",
        locked.OUT / "evaluation.json",
        locked.OUT / "history.json",
    ]
    record = c.read(files[2])
    history = c.read(files[3])
    c.require(
        record["all_four_lower"]
        and record["predictions"] == c.file_sha(locked.OUT / "predictions.parquet")
        and record["results"]["year"]["races"] == 1590
        and all(
            v["candidate_minus_control"] < 0
            for v in record["results"]["year"]["proper"]["corrected"].values()
        )
        and record["results"]["year"]["market"]["corrected"][
            "absolute_error_macro_delta"
        ]
        < 0
        and history["races"] == 7607
        and all(c.file_sha(Path(p)) == v for p, v in history["inputs"].items()),
        "TURF_ROLLING_VALIDATION",
    )
    return {str(p.relative_to(c.ROOT)): c.file_sha(p) for p in files}


@threadpool_limits.wrap(limits=1)
def train(anchor, out):
    first, end, until = period(anchor)
    c.require(
        FIRST <= anchor
        and end < dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date(),
        "TURF_ROLLING_RESULTS_NOT_READY",
    )
    signed = evidence()
    ctx = fit.load()
    if anchor > FIRST:
        from scripts.jrdb_archive200.turf_rolling_extend import extend

        ctx = extend(ctx, end)
    expected = c.read(fit.OUT / "all_3.json")["folds"]
    prior = {**ctx.prior, 10: ctx.p7}
    x13 = ctx.x13
    folds = {}
    for stamp in pd.date_range("2024-01-01", anchor, freq="2QS-JAN"):
        current = stamp.date()
        start, last, _ = period(current)
        idx = np.flatnonzero(
            (ctx.days >= start.isoformat()) & (ctx.days <= last.isoformat())
        )
        dates = ctx.days[idx]
        c.require(
            len(set(d[:7] for d in dates)) == 36 and dates[-1] < current.isoformat(),
            "TURF_ROLLING_INCOMPLETE_WINDOW",
        )
        theta, ledger = fit.train(ctx, prior, x13, idx, fit.RECIPES, False)
        key = current.isoformat()
        if key in expected:
            for s, b in theta.items():
                np.testing.assert_allclose(
                    b, expected[key]["fit"][str(s)], rtol=0, atol=1e-12
                )
        folds[key] = dict(
            first=dates[0],
            last=dates[-1],
            races=int(ledger.race_id.nunique()),
            rows=len(idx),
        )
        print(key, folds[key], flush=True)
        if current == anchor:
            break
        test = np.flatnonzero(
            (ctx.days >= key)
            & (ctx.days < period(current)[2].isoformat())
            & (ctx.days <= end.isoformat())
        )
        _, parents, design = fit.predict(ctx, test, {}, theta, ledger)
        for stage in (13, 15, 16):
            prior[stage][test] = parents[stage]
        x13[test] = design
    c.require(
        current == anchor and ledger.race_date.max() <= end.isoformat(),
        "TURF_ROLLING_ANCHOR",
    )
    out.mkdir(parents=True, exist_ok=False)
    ledger.to_parquet(out / "ledger.parquet", index=False)
    c.write(
        out / "fit.json",
        c.seal(
            dict(
                recipe="all_3",
                anchor=key,
                valid_until=until.isoformat(),
                train_from=first.isoformat(),
                cutoff=end.isoformat(),
                folds=folds,
                validation=signed,
                inputs=getattr(ctx, "extension", {}),
                target_market_prices_used=False,
                trainer_sha=c.file_sha(__file__),
                ledger_sha=c.file_sha(out / "ledger.parquet"),
                coefficients={str(s): b.tolist() for s, b in theta.items()},
            ),
            "fit_sha",
        ),
        immutable=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("anchor", type=dt.date.fromisoformat)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    train(args.anchor, args.output)
