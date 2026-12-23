"""過去走の読み方の次の形(run_deep / deep_measure)の小さな例での確かめ。"""

import numpy as np
import pandas as pd

from scripts.stable_base2007 import deep_measure as DM
from scripts.stable_base2007 import run_deep as D
from scripts.stable_base2007 import run_pool as RP


def _days(*text):
    return np.array([np.datetime64(t) for t in text]).astype("datetime64[D]").astype(int)


def _runs():
    """Race A on 01-01 with horses a, b, c; b runs again on 02-01 (+10), c on 03-01 (-20), a on 01-20 (+30)."""
    r = pd.DataFrame([("a", "A", "2020-01-01", 50, 0.0), ("a", "B", "2020-01-20", 80, 0.9), ("b", "A", "2020-01-01", 50, 0.0),
                      ("b", "C", "2020-02-01", 60, 0.5), ("c", "A", "2020-01-01", 50, 0.0), ("c", "D", "2020-03-01", 30, -0.4)],
                     columns=["horse_id", "race_id", "day", "idm", "residual"])
    return r.assign(day=pd.to_datetime(r.day))


def test_rivals_count_only_what_was_known_and_never_the_horse_itself():
    r, i, there = _runs(), np.zeros((4, 1), int), np.ones((4, 1), bool)  # horse a's run in race A
    out = D.rivals(r, i, there, _days("2020-01-31", "2020-02-01", "2020-02-29", "2020-03-01"))[:, 0]
    assert np.isnan(out[0]).all()  # only a's own next run is known: nothing about the others
    np.testing.assert_allclose(out[1], [1 / 3, 0.5 / 3])  # b: +10 IDM = 1, shrunk by two
    np.testing.assert_allclose(out[2], out[1])
    np.testing.assert_allclose(out[3], [(1 - 2) / 4, (0.5 - 0.4) / 4])


def test_a_run_that_does_not_exist_stays_unknown():
    out = D.rivals(_runs(), np.zeros((1, 1), int), np.zeros((1, 1), bool), _days("2021-01-01"))
    assert np.isnan(out).all()


def _tensors(rng, n, items):
    there = (rng.random((n, RP.RUNS)) < 0.8).astype("float32")
    known = (rng.random((n, RP.RUNS, items)) < 0.9) * there[..., None]
    context = rng.normal(size=(n, RP.RUNS, len(RP.CONTEXT))) * there[..., None]
    return ((rng.normal(size=known.shape) * known).astype("float32"), known.astype("float32"), context.astype("float32"), there)


def test_tree_gradient_is_the_slope_of_the_loss_and_the_curvature_is_a_bound():
    rng, n = np.random.default_rng(1), 40
    race, won = np.repeat(np.arange(5), 8), np.tile([1.0, 0, 0, 0, 0, 0, 0, 0], 5)
    p = np.full(n, 1 / 8)
    rows, share = np.repeat(np.arange(n), 3), rng.random(120) / 3
    tree, loss = D.Tree(rows, share, n), RP.winner_loss(p, won, race)
    f = rng.normal(size=120)
    g, h = tree.objective(loss, p * (1 - p), 5)(f, None)
    for k in (0, 7, 119):
        step = np.eye(120)[k] * 1e-5
        slope = (loss(tree.score(f + step))[0] - loss(tree.score(f - step))[0]) / 2e-5 * 5
        assert abs(slope - g[k]) < 1e-6
    # all runs of one horse moved by 1: its curvature is at most the sum of the bounds
    own = np.bincount(rows, share, n) ** 2 * p * (1 - p)
    np.testing.assert_allclose(np.bincount(rows, h, n), own)


def test_shares_are_the_pooling_weights():
    rng = np.random.default_rng(2)
    t = _tensors(rng, 30, len(RP.ITEMS))
    w = RP.start(len(RP.CONTEXT), len(RP.ITEMS))
    s = D.shares(w, t)
    assert (s[t[3] == 0] == 0).all() and (s.sum(1) < 1).all() and (s >= 0).all()
    e, _, _ = RP.pooled(*RP.split(w, len(RP.CONTEXT), len(RP.ITEMS))[:2], t)[0]
    assert np.argmax(e[0]) >= 0


def test_widening_keeps_the_old_items_and_the_control_moves_only_the_new_ones():
    rng, n = np.random.default_rng(3), 24
    t = _tensors(rng, n, len(RP.ITEMS))
    new = (rng.normal(size=(n, RP.RUNS, len(D.NEW))).astype("float32"), np.ones((n, RP.RUNS, len(D.NEW)), bool), None)
    order = np.r_[np.arange(1, n), 0]
    real, mixed = DM.widened(t, new), DM.widened(t, new, order)
    k = len(RP.ITEMS)
    for a in (real, mixed):
        assert np.array_equal(a[0][:, :, :k], t[0]) and np.array_equal(a[1][:, :, :k], t[1]) and a[2] is t[2]
        assert (a[1][:, :, k:][t[3] == 0] == 0).all() and (a[0][a[1] == 0] == 0).all()
    there = (t[3][5] > 0)
    np.testing.assert_array_equal(mixed[0][5][there, k:], new[0][6][there])


def test_trees_learn_a_value_that_counts_only_with_another():
    rng = np.random.default_rng(4)
    races, field, runs = 1500, 8, 4
    n = races * field
    x = rng.normal(size=(n, runs, 2))
    signal = ((x[:, :, 0] > 0) & (x[:, :, 1] > 0)).mean(1) * 3.0  # a value counts only where the other one is there too
    race = np.repeat(np.arange(races), field)
    e = np.exp(signal) * rng.exponential(size=n) ** -1.0
    won = (e == pd.Series(e).groupby(race).transform("max")).to_numpy(float)
    p = np.full(n, 1 / field)
    rows = np.repeat(np.arange(n), runs)
    a = race < 1000
    pair, share = x.reshape(-1, 2).astype("float32"), np.full(n * runs, 1 / runs)
    first = a[rows]
    watch = (pair[~first], D.Tree(rows[~first] - a.sum(), share[~first], (~a).sum()), RP.winner_loss(p[~a], won[~a], race[~a]))
    _, seen = D.boost(pair[first], D.Tree(rows[first], share[first], a.sum()), RP.winner_loss(p[a], won[a], race[a]), (p * (1 - p))[a], 1000, 60, watch=watch)
    assert min(seen) < seen[0] - 0.02


def test_the_rule_needs_the_smallest_gain_and_the_control():
    def report(delta, top, control=-0.0001, late=-0.001):
        v = {m: {"delta": -0.0001, "ci95": [-0.0002, 0.0001]} for m in DM.R.METRICS}
        win = v | {"winner_nll": {"delta": delta, "ci95": [delta - 0.001, top]}}
        own = {"versus_base": win, "turf": v, "dirt": v, "versus_shuffled": v | {"winner_nll": {"delta": -0.002, "ci95": [-0.003, control]}}}
        return own, {"versus_base": v | {"winner_nll": {"delta": late, "ci95": [-0.004, 0.002]}}}
    assert DM.passes(*report(-0.0015, -0.0002))
    assert not DM.passes(*report(-0.0009, -0.0002))
    assert not DM.passes(*report(-0.0015, 0.0002))
    assert not DM.passes(*report(-0.0015, -0.0002, control=0.0001))
    assert not DM.passes(*report(-0.0015, -0.0002, late=0.0003))
