"""市場が外している分を 1 着に足す確認(market_miss_confirm)の、重み・形・条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd

from scripts.stable_base2007 import market_miss_confirm as C


def test_the_weights_are_recovered():
    rng, n = np.random.default_rng(3), 6000
    x = np.column_stack([rng.normal(size=n * 8), rng.normal(size=n * 8)])
    z = (x @ [.9, .3]).reshape(n, 8) + rng.gumbel(size=(n, 8))
    won = (z == z.max(1, keepdims=True)).ravel().astype(float)
    np.testing.assert_allclose(C.fitted(x, won, np.repeat(np.arange(n), 8)), [.9, .3], atol=.04)


def test_only_the_winner_moves_and_other_races_stay():
    q, base = pd.DataFrame({"race_id": ["a", "a", "b", "b", "c", "c"]}), np.tile([[.4, .7, .9], [.6, .8, 1.]], (3, 1))
    out, kept = C.moved(q, base, np.array([.5, 0, np.nan, 1, 9., 0]), [1., 1.])
    assert (out[:, 1:] == base[:, 1:]).all() and out[0, 0] > .4 and np.isclose(out[:2, 0].sum(), 1)
    assert (out[2:] == base[2:]).all() and kept == {"crossed": 1, "without_f": 1}
    np.testing.assert_allclose(C.moved(q, base, np.zeros(6), [1., .3])[0], base)


def test_the_score_joins_by_race_and_number(tmp_path):
    pd.DataFrame({"race_id": ["b", "a", "a"], "horse_number": [1, 2, 1], "f": [5., 3., 1.]}).to_parquet(tmp_path / "f.parquet")
    q = pd.DataFrame({"race_id": ["a", "a", "b", "b"], "horse_number": ["1", "2", "1", "2"]})
    np.testing.assert_allclose(C.miss(q, tmp_path / "f.parquet"), [-1, 1, 0, np.nan])


def test_every_condition_can_stop_it():
    v = lambda d=-.003, c=(-.004, -.002): {"winner_nll": {"delta": d, "ci95": list(c)}}  # noqa: E731
    parts, bad = [{k: v() for k in ("versus_base", "turf", "dirt")}, {str(y): v() for y in range(2012, 2019)}, {"versus_base": v(-.001, (-.004, .002))}, v()], v(.001, (.0001, .002))
    assert C.verdict(*parts) == "IMPROVES"
    for change in (lambda o, y, r, s: o.update(versus_base=bad), lambda o, y, r, s: y.update({"2012": bad, "2013": bad, "2014": bad}), lambda o, y, r, s: r.update(versus_base=bad),
                   lambda o, y, r, s: s.update(bad)):
        z = copy.deepcopy(parts)
        change(*z)
        assert C.verdict(*z) == "NOT_CONFIRMED"
