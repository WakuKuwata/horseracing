import numpy as np
import pytest

from scripts.stable_base2007 import race_net2 as N2


def toy(shape, sides):
    rng = np.random.default_rng(0)
    size = np.array([5, 7, 4])
    first, n = np.r_[0, np.cumsum(size)[:-1]], size.sum()
    t = (np.arange(4) < rng.integers(0, 5, n)[:, None]).astype(float)
    x, r = rng.standard_normal((n, 6)), rng.standard_normal((n, 4, 3)) * t[..., None]
    rank = np.concatenate([rng.permutation(k) + 1 for k in size])
    y = {"rank": rank, "gap": rng.standard_normal(n), "place": rng.standard_normal(n), "price": rng.random(n) + .1}
    y["gap"][3] = np.nan
    net = N2.Net(6, 3, 1, {**N2.SHAPE, "run": 5, "heads": 2, "horse": 6, "race": 4, "drop_in": 0, "drop": 0, **shape}, sides, "float64")
    net.w = {k: v + .05 * rng.standard_normal(v.shape) for k, v in net.w.items()}
    return net, (x, r, t, y, first, size, {"margin": .7, "market": .3})


@pytest.mark.parametrize("shape,sides", [({}, ()), ({"pair": 1}, ()), ({"ask": 3}, ()), ({"rivals": 2}, ()), ({"pair": 1, "ask": 3, "rivals": 2}, ("margin", "market"))])
def test_slopes_are_those_of_the_loss(shape, sides):
    net, a = toy(shape, sides)
    _, g = net.slopes(*a)
    rng = np.random.default_rng(5)
    for k, w in net.w.items():
        way = rng.standard_normal(w.shape)
        seen = []
        for e in (1e-6, -1e-6):
            net.w[k] = w + e * way
            seen.append(net.slopes(*a)[0])
        net.w[k] = w
        assert (seen[0] - seen[1]) / 2e-6 == pytest.approx((g[k] * way).sum(), rel=1e-5, abs=1e-8), k


def test_plain_shape_is_the_first_net():
    from scripts.stable_base2007 import race_net as N
    net, (x, r, t, y, first, size, learn) = toy({}, ())
    old = N.Net(6, 3, 1, net.s)
    old.w = {k: net.w[k] for k in N.Net.NAMES}
    np.testing.assert_allclose(old.forward(x, r, t, first, size)[0], net.forward(x, r, t, first, size)[0]["score"].v[:, 0], atol=1e-12)
    _, a = old.slopes(x, r, t, y["rank"], first, size)
    _, b = net.slopes(x, r, t, y, first, size, learn)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-7, err_msg=k)


def test_a_horse_without_runs_and_the_order_of_the_rivals():
    net, (x, r, t, _, first, size, _) = toy({"pair": 1, "ask": 3, "rivals": 2}, ())
    s = net.forward(x, r, t, first, size)[0]["score"].v[:, 0]
    assert np.isfinite(s).all()
    turned = np.r_[4, 3, 2, 1, 0, np.arange(5, 16)]
    np.testing.assert_allclose(net.forward(x[turned], r[turned], t[turned], first, size)[0]["score"].v[:, 0], s[turned], atol=1e-12)


def test_side_questions_leave_out_what_is_unknown():
    y = np.array([[1.0], [np.nan], [3.0]])
    loss, g = N2.margin_loss(np.array([[1.0], [100.0], [3.0]]), y, np.array([0]), np.array([3]))
    assert loss == 0 and not g.any()
    price = np.array([.5, np.nan, .2])
    assert N2.market_loss(np.zeros(3), price, np.array([0]), np.array([3]))[0] == 0
