"""Dirt second-place follow-ups, before the separate 10am market evaluation."""

from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import dirt_top2 as old, dirt_top2_replay as replay

c, up, K, EVENTS, cols = old.c, old.up, old.K, old.EVENTS, old.cols
OUT = old.OUT.parent / "rolling-dirt-second-v1"
FEATURES = K + old.EXTRA + old.V30 + old.V32
WEIGHTS = [10, 15, 20, 25, 30]
PAIRS = {f"u{a}_d{b}": [a, b] for a, b in permutations(WEIGHTS, 2)}
ARMS = (
    ["second"]
    + [f"mix{w}" for w in WEIGHTS[:-1]]
    + ["history10", "history0"]
    + list(PAIRS)
    + [
        family + str(w)
        for family in ["distance", "separate", "third"]
        for w in [10, 20, 30]
    ]
)
EXPLORATORY = ["p210", "p20", "win10", "win0"]
ARMS += EXPLORATORY
PLAN = dict(
    exploratory=EXPLORATORY,
    posthoc="Upward caps at 10/0% on v32 second (10,15]% or win >20% after inspecting 2025H2+ diagnosis. Exclude from eligibility.",
    arms=ARMS,
    pairs=PAIRS,
    refs=["v32", "second"],
    train="Dirt fields >=8, rolling 3 years of out-of-time predictions from 2022 until D-8, fit each Jan/July. Evaluate 2024 to 2026-11-01. Prior research used these dates.",
    mix="Same conditional second as previous second at 30%, plus 10/15/20/25.",
    history="Use prior out-of-time second increases since 2023 (last 4 halves at most). By distance x v32 second <5%,5-10%,>=10%. Require >=2 halves of >=30, overestimated in >=2/3 of eligible halves and pooled. Reduce upward weight to 10/0%, keep 30% otherwise.",
    asymmetric="Apply separate weights to positive and negative second shifts. Balance one second using common logit offset within place minus win and clamp at v32 to prevent reversals.",
    distance="Separate conditional models <=1400, 1401..1800, >1800.",
    separate="Fit second given nonwin, third given outside top two. Capacity-constrained unit allocation. Blend both CDFs 10/20/30%. Also fit prior conditional second at 30% plus separate third with 10/20/30% adjustment to third mass.",
    decision="Lock win in every arm, unchanged place except separate/third. Require every changed proper score and v32-group market error lower than v32 in all, 2024, 2025, 2026 YTD, 2025+, 2025H2 onward, trailing year. Report comparisons vs second, strict three-score result and uncertainty. No deployment.",
)


def freeze():
    OUT.mkdir(exist_ok=True)
    for name, tag, filename in [
        ("history", "history_sha", "history"),
        ("fits", "fit_sha", "predictions"),
    ]:
        proof = c.sealed(c.read(old.OUT / (name + ".json")), tag)
        assert (
            proof["sha"] == c.file_sha(old.OUT / (filename + ".parquet"))
            and proof["odds_invariant"]
        )
    assert c.file_sha(old.__file__) == proof["code"]
    plan = c.seal(
        dict(plan=PLAN, prior=proof["fit_sha"], code=c.file_sha(Path(__file__))),
        "plan_sha",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert c.read(path) == plan
    else:
        c.write(path, plan)


def history():
    folder = OUT / "replay"
    folder.mkdir(exist_ok=True)
    if not (folder / "history.json").exists():
        with patch.object(replay, "OUT", folder):
            replay.run()
    proof = c.sealed(c.read(folder / "history.json"), "history_sha")
    assert (
        proof["sha"] == c.file_sha(folder / "history.parquet")
        and proof["odds_invariant"]
    )
    z = pd.read_parquet(folder / "history.parquet")
    pd.testing.assert_frame_equal(
        z, pd.read_parquet(old.OUT / "history.parquet"), check_exact=True
    )
    assert not z.duplicated(K).any() and z.race_date.is_monotonic_increasing
    assert not any("odds" in k for k in z.columns)
    return z


def band(z):
    return np.searchsorted([1400, 1800], z.distance.to_numpy(float))


def cell(z):
    return 3 * band(z) + np.searchsorted(
        [0.05, 0.10], (z.v32_top2 - z.v32_win).to_numpy(float), side="right"
    )


def prior_groups(rows):
    sel = (rows.second_top2 > rows.v32_top2) & rows.field_size.ge(8)
    q = rows[sel]
    half = q.race_date.str[:4] + np.where(q.race_date.str[5:7].lt("07"), "A", "B")
    error = (q.second_top2 - q.v32_win) - (q.top2 & ~q.win).astype(float)
    records = []
    for i in range(9):
        a = error[cell(q) == i].groupby(half).agg(["size", "sum"])
        use = a[a["size"] >= 30]
        allow = (
            len(use) >= 2
            and 3 * use["sum"].gt(0).sum() >= 2 * len(use)
            and use["sum"].sum() > 0
        )
        records.append(
            dict(
                halves=list(a.index),
                n=a["size"].tolist(),
                errors=a["sum"].tolist(),
                allow=bool(allow),
            )
        )
    return records


def exact_design(z, j):
    p = z[old.V32].to_numpy(float)
    off = up.odds((p[:, j] - p[:, j - 1]) / (1 - p[:, j - 1]))
    x = z[old.EXTRA + old.V32].copy()
    x["offset"] = off
    x["shift"] = p[:, j] - z[old.V30[j]].to_numpy(float)
    return x, off


def exact_train(train, j):
    z = train[~train[EVENTS[j - 1]]]
    x, off = exact_design(z, j)
    y = z[EVENTS[j]].to_numpy(float)
    assert y.sum() == train.race_id.nunique()
    return up.fit(x, off, y)


class Field:
    def __init__(self, z):
        self.z = z
        sizes = z.groupby("race_id", sort=False).size().to_numpy()
        self.first = sizes.cumsum() - sizes
        self.ix = np.repeat(np.arange(len(sizes)), sizes)
        ids = z.race_id.to_numpy()
        np.testing.assert_array_equal(ids, ids[self.first][self.ix])
        self.win, two, place = z[old.V32].to_numpy(float).T
        self.base = two - self.win
        self.room = place - self.win

    def allocate(self, score, capacity, low=0.0, high=1.0):
        lo = np.full(len(self.first), -60.0)
        hi = -lo
        for _ in range(56):
            mid = (hi + lo) / 2
            mass = np.clip(capacity * expit(score + mid[self.ix]), low, high)
            under = np.add.reduceat(mass, self.first) < 1.0
            lo = np.where(under, mid, lo)
            hi = np.where(under, hi, mid)
        np.testing.assert_allclose(
            np.add.reduceat(mass, self.first), 1.0, rtol=0, atol=1e-12
        )
        return mass

    def balance(self, delta, positive, negative):
        provisional = self.base + delta * np.where(delta > 0, positive, negative) / 100
        score = logit(provisional / self.room)
        low = np.where(delta >= 0, self.base, 0.0)
        high = np.where(delta <= 0, self.base, self.room)
        m = self.allocate(score, self.room, low, high)
        assert ((m - self.base) * delta >= 0).all()
        return self.win + m

    def exact(self, j, model, capacity):
        x, off = exact_design(self.z, j)
        return self.allocate(off + up.matrix(x, model) @ model["weights"], capacity)


def predict(z, models):
    assert not set(EVENTS).intersection(z)
    base = z[old.V32].to_numpy(float)
    active = z.field_size.ge(8).to_numpy()
    a = z[active]
    f = Field(a)
    raw = old.predict_second(z, models["second"])
    delta = (raw[active, 1] - base[active, 1]) / 0.3
    preds = {"second": raw}

    def store(name, two, place=None):
        p = base.copy()
        p[active, 1] = two
        if place is not None:
            p[active, 2] = place
        preds[name] = p

    for w in WEIGHTS[:-1]:
        store(f"mix{w}", base[active, 1] + delta * w / 100)
    rules = np.array([row["allow"] for row in models["rules"]])[cell(a)]
    for w in [10, 0]:
        store(f"history{w}", f.balance(delta, np.where(rules, w, 30), 30))
    for name, (u, d) in PAIRS.items():
        store(name, f.balance(delta, u, d))
    # Additional descriptive checks motivated by the already observed late period.
    for name, sel in [
        ("p2", (f.base > 0.10) & (f.base <= 0.15)),
        ("win", f.win > 0.20),
    ]:
        for w in [10, 0]:
            store(name + str(w), f.balance(delta, np.where(sel, w, 30), 30))
    dist = band(a)
    split = np.empty(len(a))
    for i, model in enumerate(models["distance"]):
        sel = dist == i
        split[sel] = old.predict_second(a[sel], model)[:, 1]
    sec = f.exact(1, models["nonwin"], 1 - f.win)
    two = f.win + sec
    three = two + f.exact(2, models["outside"], 1 - two)
    anchor = raw[active, 1]
    other = anchor + f.exact(2, models["outside"], 1 - anchor)
    for w in (10, 20, 30):
        store(f"distance{w}", base[active, 1] + (split - base[active, 1]) * w / 30)
        store(
            f"separate{w}",
            base[active, 1] + (two - base[active, 1]) * w / 100,
            base[active, 2] + (three - base[active, 2]) * w / 100,
        )
        store(
            f"third{w}", anchor, base[active, 2] + (other - base[active, 2]) * w / 100
        )
    assert set(preds) == set(ARMS)
    return preds


def check(test, preds):
    first = np.flatnonzero(~test.race_id.duplicated())
    sums = np.add.reduceat(test[EVENTS].to_numpy(float), first, axis=0)
    base = test[old.V32].to_numpy(float)
    small = test.field_size.lt(8)
    for k, p in preds.items():
        assert (
            np.isfinite(p).all()
            and p.min() > 0
            and p.max() < 1
            and np.diff(p, axis=1).min() >= 0
        )
        np.testing.assert_allclose(
            np.add.reduceat(p, first, axis=0), sums, atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(p[small], base[small])
        np.testing.assert_array_equal(p[:, 0], base[:, 0])
        if not k.startswith(("third", "separate")):
            np.testing.assert_array_equal(p[:, 2], base[:, 2])


def run():
    freeze()
    z = history()
    warm = []
    folds = {}
    blocks = []
    prior = c.read(old.OUT / "fits.json")["folds"]
    for day in pd.date_range("2023-01-01", "2026-07-01", freq="6MS"):
        key = str(day.date())
        end = str((day + pd.DateOffset(months=6)).date())
        last = str((day - pd.Timedelta(days=8)).date())
        start = str((day - pd.DateOffset(years=3)).date())
        train = z[z.race_date.between(start, last) & z.field_size.ge(8)]
        test = z[z.race_date.between(key, end, inclusive="left")]
        assert train.race_date.max() <= last < key <= test.race_date.min()
        model = old.fit_second(train)
        info = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            races=train.race_id.nunique(),
            test=test.race_id.nunique(),
            second=model,
        )
        feed = test[FEATURES]
        before = test[FEATURES + EVENTS].copy()
        if key < "2024":
            before["second_top2"] = old.predict_second(feed, model)[:, 1]
        else:
            assert model == prior[key]["model"]
            hist = pd.concat(warm, ignore_index=True)
            hist = hist[
                hist.race_date.between(str((day - pd.DateOffset(years=2)).date()), last)
            ]
            assert hist.race_date.max() <= last and hist.race_date.min() >= start
            dist = band(train)
            info.update(
                rules=prior_groups(hist),
                distance=[old.fit_second(train[dist == i]) for i in range(3)],
                nonwin=exact_train(train, 1),
                outside=exact_train(train, 2),
            )
            preds = predict(feed, info)
            check(test, preds)
            for value in [1.1, 999.9]:
                probe = predict(old.parent.probe(feed, value), info)
                for k, p in preds.items():
                    np.testing.assert_array_equal(probe[k], p)
            scores = pd.DataFrame(
                {col: preds[k][:, j] for k in ARMS for j, col in enumerate(cols(k))},
                index=test.index,
            )
            blocks.append(pd.concat([before, scores], axis=1))
            before["second_top2"] = preds["second"][:, 1]
        warm.append(before)
        folds[key] = info
        print(key, info["races"], info["test"], flush=True)
    result = pd.concat(blocks, ignore_index=True)
    ref = pd.read_parquet(
        old.OUT / "predictions.parquet", filters=[("race_date", ">=", "2024-01-01")]
    )
    pd.testing.assert_frame_equal(
        result[K + EVENTS + cols("second")],
        ref[K + EVENTS + cols("second")],
        check_exact=True,
    )
    path = OUT / "predictions.parquet"
    result.to_parquet(path, index=False)
    c.write(
        OUT / "fits.json",
        c.seal(
            dict(
                folds=folds,
                sha=c.file_sha(path),
                plan=c.file_sha(OUT / "plan.json"),
                odds_invariant=True,
                second_exact=True,
                replay=c.file_sha(OUT / "replay/history.json"),
            ),
            "fit_sha",
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
