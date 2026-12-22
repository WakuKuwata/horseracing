"""Locked v32 follow-ups. Train only on earlier out-of-time predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from .dirt_top2_replay import OUT, K, EVENTS, EXTRA, c, up, parent, cols, PLAN

ARMS = ("cap", "repeat", "second")
V32 = cols("v32")
V30 = cols("v30")


def cell(z):
    return (z.v32_win.gt(0.30).astype(int) * 2 + z.age.ge(4).astype(int)).to_numpy(int)


def learn_rules(train):
    rules = {}
    periods = train.race_date.str[:4] + np.where(
        train.race_date.str[5:7] < "07", "A", "B"
    )
    assert periods.nunique() == 4
    for event in EVENTS[:2]:
        pred = train["v32_" + event]
        selection = (train.v32_win > 0.2) & (pred > train["v30_" + event])
        rules[event] = []
        for i in range(4):
            take = selection & (cell(train) == i)
            d = (
                (pred - train[event].astype(float))[take]
                .groupby(periods[take])
                .agg(["size", "sum"])
                .reindex(sorted(periods.unique()), fill_value=0)
            )
            rules[event].append(
                dict(
                    n=d["size"].tolist(),
                    errors=d["sum"].tolist(),
                    allow=bool(
                        d["size"].min() >= 30
                        and d["sum"].gt(0).sum() >= 3
                        and d["sum"].sum() > 0
                    ),
                )
            )
    return rules


def restrict(z, rules=None):
    p = z[V32].to_numpy(float)
    b = z[V30].to_numpy(float)
    sizes = z.groupby("race_id", sort=False).size().to_numpy()
    starts = sizes.cumsum() - sizes
    new = p.copy()
    for j, event in enumerate(EVENTS[:2]):
        if rules is None and j == 0:
            continue
        sel = z.v32_win.gt(0.2).to_numpy() & z.field_size.ge(8).to_numpy()
        if rules is not None:
            sel &= np.array([row["allow"] for row in rules[event]])[cell(z)]
        shift = p[:, j] - b[:, j]
        removed = np.where(sel, np.maximum(shift, 0) * (1 - 0.25 / [0.5, 0.3][j]), 0.0)
        loss = np.maximum(-shift, 0)
        budget = np.add.reduceat(loss, starts)
        refund = np.add.reduceat(removed, starts)
        assert np.all((budget > 0) | (refund == 0))
        scale = np.divide(refund, budget, out=np.zeros_like(budget), where=budget > 0)
        new[:, j] += loss * np.repeat(scale, sizes) - removed
    assert np.diff(new, axis=1).min() >= 0
    return new


def second_design(z):
    win, two, place = z[V32].to_numpy(float).T
    room = place - win
    offset = up.odds((two - win) / room)
    x = z[EXTRA + V32].copy()
    x["offset"] = offset
    x["shift"] = two - z.v30_top2.to_numpy(float)
    return x, offset, room


def fit_second(train):
    # Exactly second or third. Learn which of those two slots a runner takes.
    sel = train.place & ~train.win
    rows = train[sel]
    x, offset, _ = second_design(rows)
    y = rows.top2.to_numpy(float)
    assert len(rows) == 2 * train.race_id.nunique() and y.sum() == len(rows) / 2
    return up.fit(x, offset, y)


def predict_second(z, model):
    mask = z.field_size.ge(8).to_numpy()
    p = z[V32].to_numpy(float, copy=True)
    active = z[mask]
    x, offset, room = second_design(active)
    scores = offset + up.matrix(x, model) @ model["weights"]
    sizes = active.groupby("race_id", sort=False).size().to_numpy()
    starts = sizes.cumsum() - sizes
    ix = np.repeat(np.arange(len(starts)), sizes)
    lo = np.full(len(starts), -60.0)
    hi = -lo
    for _ in range(60):
        mid = (hi + lo) / 2
        mass = room * expit(scores + mid[ix])
        under = np.add.reduceat(mass, starts) < 1.0
        lo = np.where(under, mid, lo)
        hi = np.where(under, hi, mid)
    np.testing.assert_allclose(np.add.reduceat(mass, starts), 1.0, atol=1e-12, rtol=0)
    p[mask, 1] += 0.30 * (p[mask, 0] + mass - p[mask, 1])
    return p


def predict(feed, params):
    assert not set(EVENTS).intersection(feed)
    preds = {"cap": restrict(feed)}
    if params:
        preds["repeat"] = restrict(feed, params["rules"])
        preds["second"] = predict_second(feed, params["model"])
    return preds


def run():
    proof = c.sealed(c.read(OUT / "history.json"), "history_sha")
    assert (
        proof["plan"] == c.file_sha(OUT / "plan.json")
        and c.read(OUT / "plan.json")["plan"] == PLAN
    )
    assert (
        proof["sha"] == c.file_sha(OUT / "history.parquet") and proof["odds_invariant"]
    )
    z = pd.read_parquet(OUT / "history.parquet")
    assert z.race_date.is_monotonic_increasing and not z.duplicated(K).any()
    assert not any("odds" in k for k in z.columns)
    blocks = []
    folds = {}
    for key in sorted(proof["folds"]):
        day = pd.Timestamp(key)
        end = str((day + pd.DateOffset(months=6)).date())
        last = str((day - pd.Timedelta(days=8)).date())
        start = str((day - pd.DateOffset(years=3)).date())
        test = z[z.race_date.between(key, end, inclusive="left")]
        train = z[z.race_date.between(start, last) & z.field_size.ge(8)]
        params = {}
        if key >= "2024":
            recent = train[
                train.race_date.ge(str((day - pd.DateOffset(years=2)).date()))
            ]
            assert train.race_date.max() <= last < key <= test.race_date.min()
            params = dict(
                start=train.race_date.min(),
                last=train.race_date.max(),
                races=train.race_id.nunique(),
                rules=learn_rules(recent),
                model=fit_second(train),
            )
        feed = test[K + EXTRA + V30 + V32]
        preds = predict(feed, params)
        for val in (1.1, 999.9):
            check = predict(parent.probe(feed, val), params)
            for k, p in preds.items():
                np.testing.assert_array_equal(p, check[k])
        first = np.flatnonzero(~test.race_id.duplicated())
        block = test[
            K + EVENTS + ["field_size", "age"] + V30 + V32 + cols("raw")
        ].copy()
        base = test[V32].to_numpy(float)
        for k, p in preds.items():
            assert (
                np.isfinite(p).all()
                and p.min() > 0
                and p.max() < 1
                and np.diff(p, axis=1).min() >= 0
            )
            np.testing.assert_allclose(
                np.add.reduceat(p, first, axis=0),
                np.add.reduceat(test[EVENTS].to_numpy(float), first, axis=0),
                atol=1e-10,
                rtol=0,
            )
            small = test.field_size.lt(8)
            np.testing.assert_array_equal(p[small], base[small])
            np.testing.assert_array_equal(p[:, 2], base[:, 2])
            if k != "repeat":
                np.testing.assert_array_equal(p[:, 0], base[:, 0])
            block[cols(k)] = p
        blocks.append(block)
        folds[key] = params
        print(
            key,
            {
                k: int(np.any(abs(p - base) > 1e-14, axis=1).sum())
                for k, p in preds.items()
            },
        )
    path = OUT / "predictions.parquet"
    pd.concat(blocks, ignore_index=True).to_parquet(path, index=False)
    c.write(
        OUT / "fits.json",
        c.seal(
            dict(
                folds=folds,
                source=proof["history_sha"],
                sha=c.file_sha(path),
                odds_invariant=True,
                code=c.file_sha(Path(__file__)),
            ),
            "fit_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
