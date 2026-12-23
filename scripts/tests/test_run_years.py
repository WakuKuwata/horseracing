"""学ぶ年を増やす測定(run_years)の計算が、今の形の計算と同じか・古いレースの軽くし方・合格の条件の小さな確かめ。"""

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import deep_measure as DM
from scripts.stable_base2007 import run_deep as D
from scripts.stable_base2007 import run_pool as RP
from scripts.stable_base2007 import run_years as Y


def _example(races=300, size=8, items=6, seed=1):
    rng, n = np.random.default_rng(seed), races * size
    there = (rng.random((n, RP.RUNS)) < 0.7).astype("float32")
    known = ((rng.random((n, RP.RUNS, items)) < 0.9) * there[..., None]).astype("float32")
    value = (rng.normal(size=known.shape) * known).astype("float32")
    context = (rng.normal(size=(n, RP.RUNS, len(RP.CONTEXT))) * there[..., None]).astype("float32")
    truth = value[:, :3, 0].sum(1) + rng.gumbel(size=n)
    race = np.repeat(np.arange(races), size)
    order = pd.Series(-truth).groupby(race).rank().to_numpy()
    halves = np.array(["2020-07", "2021-01", "2021-07", "2022-01"])[race * 4 // races]
    rows = pd.DataFrame({"race_id": race.astype(str), "race_date": [f"{h}-15" for h in halves], "half": halves, "win": (order == 1).astype(float), "top3": (order <= 3).astype(float)})
    form = np.column_stack([np.full(n, 1 / size), np.full(n, 2 / size), np.full(n, 3 / size)])
    return rows, form, (value, known, context, there), rng.normal(size=(n, 4))


def test_weights_of_one_give_the_losses_and_the_fit_in_use(monkeypatch):
    rows, form, t, x = _example()
    monkeypatch.setattr(Y, "CHUNK", 500)
    ours, theirs = Y.losses(rows, form, np.ones(len(rows))), DM.losses(rows, form)
    s = np.random.default_rng(2).normal(size=len(rows))
    for k in DM.KINDS:
        (a, n, c), (b, m, d) = ours[k], theirs[k]
        assert n == m and np.allclose(c, d) and np.isclose(a(s)[0], b(s)[0], atol=1e-12) and np.allclose(a(s)[1], b(s)[1], atol=1e-15)
        w, v = Y.pooled_fit(t, x, a, n, iterations=25), RP.fit(t, x, b, m, iterations=25)
        assert np.abs(w - v).max() < 1e-3 and np.abs(v).max() > 0.1


def test_the_weighted_gradient_is_the_slope_and_a_weight_of_zero_removes_the_race():
    rows, form, _, _ = _example(races=30)
    w = np.repeat(np.random.default_rng(3).random(30), 8)
    s, step = np.random.default_rng(4).normal(size=len(rows)), 1e-6
    for k, (loss, _, _) in Y.losses(rows, form, w).items():
        g = loss(s)[1]
        for i in (0, 17, 239):
            e = np.eye(len(rows))[i] * step
            assert (loss(s + e)[0] - loss(s - e)[0]) / (2 * step) == pytest.approx(g[i], abs=1e-8), k
    w[:80] = 0
    for k, (loss, n, _) in Y.losses(rows, form, w).items():
        less, m, _ = Y.losses(rows[80:].reset_index(drop=True), form[80:], w[80:])[k]
        assert n == pytest.approx(m) and loss(s)[0] == pytest.approx(less(s[80:])[0]) and not loss(s)[1][:80].any()


def test_old_races_fade_by_half_in_four_years():
    rows = pd.DataFrame({"race_date": ["2021-12-31", "2018-01-01", "2014-01-01"]})
    assert Y.age_weight(rows, "2022-01") == pytest.approx([1, .5, .25], abs=1e-3)


def test_the_trees_of_the_old_cap_are_the_first_trees_of_the_new_one(monkeypatch):
    rows, form, t, x = _example(races=900)
    monkeypatch.setattr(D, "TREE", {**D.TREE, "min_data_in_leaf": 50})
    row, run, pairs = D.pairs(t, np.zeros((*t[3].shape, 1), "float32"), t[3] > 0)
    start = {k: np.zeros(len(rows)) for k in DM.KINDS}
    share = {k: np.full(len(row), .1) for k in DM.KINDS}
    monkeypatch.setattr(Y, "CAP", 5)
    scores, rounds = Y.grown("2022-01", rows, form, np.ones(len(rows)), start, share, pairs, row, 2, (5, 30))
    assert rounds[5]["win"] <= 5 < rounds[30]["win"]
    own = rows.half.eq("2022-01").to_numpy()
    # the deployed code (run_deep) gives the same scores for the same cap
    monkeypatch.setattr(DM, "ALL", ("2020-07", "2021-01", "2021-07", "2022-01"))
    monkeypatch.setattr(D, "ROUNDS", 5)
    want, theirs, _ = DM.planted("2022-01", rows, form, start, share, pairs, row, 2)
    assert theirs == rounds[5] and all(np.allclose(scores[5][k], want[k], atol=1e-12) for k in DM.KINDS)
    assert len(scores[30]["win"]) == own.sum() and np.abs(scores[30]["win"]).max() > np.abs(scores[5]["win"]).max()


def test_the_rule_asks_for_the_wider_interval_three_years_and_the_registered_tape():
    m = lambda d, h=.0005: {"delta": d, "ci95": [d - h, d + h]}  # noqa: E731
    part = lambda d, h=.0005: {"winner_nll": m(d, h), "top2_bce": m(-.0001), "top3_bce": m(-.0001)}  # noqa: E731
    own = lambda d, h=.0005: {"versus_base": part(d, h), "turf": part(d), "dirt": part(d)}  # noqa: E731
    late, years = {"versus_base": part(-.001)}, {y: part(-.001) for y in "1234"}
    assert Y.passes(own(-.001), late, years)
    assert not Y.passes(own(-.001, .0009), late, years)  # below zero at 95%, not at the wider interval
    assert not Y.passes(own(-.001), {"versus_base": part(.0001)}, years)
    assert not Y.passes(own(-.001), late, {**years, "1": part(.001), "2": part(.001)})
    assert not Y.passes({**own(-.001), "turf": part(.001)}, late, years)
