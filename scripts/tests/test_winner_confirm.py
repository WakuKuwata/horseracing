"""1 着だけの段の確認(winner_confirm)の、形と合格の条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd

from scripts.stable_base2007 import winner_confirm as C


def test_only_the_winner_moves_and_a_broken_race_stays():
    q = pd.DataFrame({"race_id": ["a"] * 3 + ["b"] * 3})
    form = np.array([[.2, .6, .9], [.3, .7, 1], [.5, .7, 1]] * 2, float) * [1, 1, .999]
    base, out, kept = C.winner_only(q, form, np.array([[0, 0], [.1, 0], [0, 0]] * 2), np.array([.2, 0, 0, 0, 0, 5.]))
    assert (out[:, 1:] == base[:, 1:]).all() and out[0, 0] > base[0, 0] and kept == 1 and (out[3:] == base[3:]).all() and base[4, 0] > form[4, 0]
    np.testing.assert_allclose(out[:3, 0].sum(), 1)


def test_every_condition_can_stop_it():
    v = lambda d=-.003, c=(-.004, -.002): {"winner_nll": {"delta": d, "ci95": list(c)}}  # noqa: E731
    old, years, recent = {k: v() for k in ("versus_base", "turf", "dirt")}, {str(y): v() for y in range(2012, 2019)}, {"versus_base": v(-.001, (-.004, .002))}
    assert C.verdict(old, years, recent) == "IMPROVES"
    bad = v(.001, (.0001, .002))
    for change in (lambda o, y, r: o.update(versus_base=bad), lambda o, y, r: o.update(turf=bad), lambda o, y, r: y.update({"2012": bad, "2013": bad, "2014": bad}),
                   lambda o, y, r: r.update(versus_base=bad)):
        z = copy.deepcopy([old, years, recent])
        change(*z)
        assert C.verdict(*z) == "NOT_CONFIRMED"
