"""能力の点数の確認(ability_confirm)の、形・戻し方・条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd

from scripts.stable_base2007 import ability_confirm as C


def field(races=6, size=8, seed=2):
    g = np.random.default_rng(seed)
    win = g.dirichlet(np.ones(size) * 5, races)
    form = np.column_stack([win.ravel(), (win * 1.8).ravel(), (win * 2.6).ravel()]).clip(1e-4, .97)
    q = pd.DataFrame({"race_id": np.repeat([f"r{i}" for i in range(races)], size), "horse_id": [f"h{i}" for i in range(races * size)]})
    return q, form, g.normal(0, .05, (races * size, 2)), g


def test_no_weight_moves_nothing_and_a_weight_moves_all_three():
    q, form, s, g = field()
    x = g.normal(0, .1, len(q))
    base, same, _ = C.moved(q, form, s, x, ([0., 0.], [0., 0.]))
    np.testing.assert_allclose(same, base, atol=1e-12)
    _, out, kept = C.moved(q, form, s, x, ([0., .3], [0., .3]))
    assert (np.abs(out - base) > 1e-9).any(0).all() and kept == {"crossed": 0, "gave_the_form_back": 0}
    np.testing.assert_allclose(pd.Series(out[:, 0]).groupby(q.race_id).sum(), pd.Series(base[:, 0]).groupby(q.race_id).sum())


def test_a_broken_race_comes_back_to_the_present_value():
    q, form, s, _ = field()
    x = np.zeros(len(q))
    x[3] = 40.0  # one horse of the first race runs away with the winner's probability
    base, out, kept = C.moved(q, form, s, x, ([0., 1.], [0., 0.]))
    assert (out[:8] == base[:8]).all() and sum(kept.values()) >= 1
    np.testing.assert_allclose(out[8:], base[8:], atol=1e-12)


def test_only_horses_without_an_earlier_run_are_counted_as_new():
    q = pd.DataFrame({"horse_id": ["a", "b", "c"], "race_date": ["2020-01-20"] * 3, "top3": [1, 0, 1]})
    runs = pd.DataFrame({"horse_id": ["a", "b"], "gap": [0., 0.], "day": C.A.days(pd.Series(["2020-01-01", "2020-01-18"]))})
    base = np.full((3, 3), .5)
    out = C.newcomers(q, base, np.column_stack([base[:, :2], [.5, .5, .25]]), runs)
    assert out["horses"] == 2 and np.isclose(out["top3_bce"], np.log(2) / 2)


def test_every_condition_can_stop_it():
    v = lambda d=-.003, c=(-.004, -.002): {m: {"delta": d, "ci95": list(c)} for m in C.R.METRICS}  # noqa: E731
    bad, wide = v(.001, (.0001, .002)), v(-.001, (-.003, .001))
    parts = [{k: v() for k in ("versus_base", "turf", "dirt")}, {str(y): v() for y in range(2012, 2019)}, {k: wide for k in ("versus_base", "turf", "dirt")}, v(), v()]
    assert C.verdict(*parts) == "IMPROVES"
    for i, change in ((0, {"versus_base": wide}), (0, {"dirt": bad}), (1, {"2012": bad, "2013": bad, "2014": bad}), (2, {"versus_base": v(.001, (-.001, .003))}), (2, {"turf": bad}), (3, wide), (4, wide)):
        z = copy.deepcopy(parts)
        z[i].update(copy.deepcopy(change))
        assert C.verdict(*z) == "NOT_CONFIRMED"
