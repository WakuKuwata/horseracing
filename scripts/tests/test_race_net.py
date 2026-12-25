"""The race net: its slopes, its loss, its reading of columns, and that no later year is learned from."""
import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import race_net as N

SMALL = {"run": 7, "heads": 2, "horse": 8, "race": 5, "drop_in": 0.0, "drop": 0.0}


def batch(seed=0):
    rng, size = np.random.default_rng(seed), np.array([5, 7, 6])
    first, n = np.r_[0, np.cumsum(size)[:-1]], int(size.sum())
    t = (rng.random((n, 8)) > .3).astype(float)
    t[3] = 0  # a horse without a run
    return rng.normal(size=(n, 4)), rng.normal(size=(n, 8, 6)), t, np.concatenate([rng.permutation(k) + 1 for k in size]), first, size


def test_the_slopes_are_those_of_the_loss():
    x, r, t, rank, first, size = batch()
    net = N.Net(4, 6, 1, SMALL)
    net.w = {k: v.astype(float) for k, v in net.w.items()}
    _, slopes = net.slopes(x, r, t, rank, first, size)
    rng = np.random.default_rng(2)
    for name, w in net.w.items():
        for j in rng.integers(0, w.size, 5):
            keep, seen = w.flat[j], []
            for h in (1e-5, -1e-5):
                w.flat[j] = keep + h
                seen.append(N.order_loss(net.forward(x, r, t, first, size)[0], rank, first, size)[0])
            w.flat[j] = keep
            assert (seen[0] - seen[1]) / 2e-5 == pytest.approx(slopes[name].flat[j], abs=1e-6), name


def test_a_place_shared_by_two_does_not_count_and_the_loss_is_the_plain_formula():
    first, size, s = np.array([0]), np.array([4]), np.array([.3, -.2, .1, 0.])
    e = np.exp(s)
    assert N.order_loss(s, np.array([1, 2, 2, 4]), first, size)[0] == pytest.approx(-np.log(e[0] / e.sum()))
    want = -np.log(e[0] / e.sum()) - .5 * np.log(e[1] / e[1:].sum()) - .25 * np.log(e[2] / e[2:].sum())
    assert N.order_loss(s, np.array([1, 2, 3, 4]), first, size)[0] == pytest.approx(want)


def test_runs_that_are_not_there_and_other_races_change_nothing():
    x, r, t, _, first, size = batch()
    net = N.Net(4, 6, 1, SMALL)
    a = net.forward(x, r, t, first, size)[0]
    other = np.where(t[..., None] > 0, r, 99.)
    assert np.allclose(net.forward(x, other, t, first, size)[0], a)
    x2 = x.copy()
    x2[first[1]:] += 1
    assert np.allclose(net.forward(x2, r, t, first, size)[0][:first[1]], a[:first[1]])
    assert np.allclose(net.score(x, r, t, first, size, some=2), a, atol=1e-5)


def test_columns_are_read_by_the_knots_of_the_learning_rows():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(size=600), rng.integers(0, 3, 600), np.full(600, 5.), rng.exponential(size=600)]).astype("float32")
    x[::10, 3] = np.nan
    how, first = N.knots(x[:300]), np.arange(0, 600, 10)
    assert [k for k, _ in how["columns"]] == ["rank", "scale", "none", "rank"] and how["missing"] == [3]
    out = N.read(x, np.zeros((600, 1), "float32"), first, how)
    assert out.shape == (600, 4 + 4 + 1 + 1) and np.isfinite(out).all() and (out[::10, 3] == 0).all() and (out[::10, 8] == 1).all()
    assert np.allclose(np.add.reduceat(out[:, 4:8], first, axis=0), 0, atol=1e-4)
    late = x.copy()
    late[300:] *= 7
    assert np.array_equal(N.read(late, np.zeros((600, 1), "float32"), first, how)[:300], out[:300])


def test_a_year_is_learned_only_from_the_years_before_it(tmp_path):
    q = pd.DataFrame({"race_date": ["2019-12-28", "2020-01-05", "2020-12-27", "2021-01-05", "2022-01-05"], "race_id": list("abcde"), "horse_id": list("vwxyz")})
    q.to_parquet(tmp_path / "rows.parquet")
    got, past = N.fold(2021, tmp_path)
    assert got.race_id.tolist() == list("abcd") and past.tolist() == [True, True, True, False]


def test_it_learns_a_simple_order():
    rng, races = np.random.default_rng(1), 300
    size, first = np.full(races, 8), np.arange(races) * 8
    x = rng.normal(size=(races * 8, 3)).astype("float32")
    r, t = rng.normal(size=(races * 8, 8, 2)).astype("float32"), np.ones((races * 8, 8), "float32")
    good = x[:, 0] + r[:, :, 0].mean(1)
    rank = np.concatenate([(-good[i:i + 8]).argsort().argsort() + 1 for i in first])
    net = N.learned(x, r, t, rank, first, size, 1, {"epochs": 40, "rate": .01, "decay": 0, "races": 50, "warm": 5}, SMALL)
    p = N.chances(net.score(x, r, t, first, size), first, size)
    assert -np.log(p[rank == 1]).mean() < 1.2 < np.log(8)
