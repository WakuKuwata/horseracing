"""木の種の平均(run_seeds)の、平均の取り方と合格の条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd

from scripts.stable_base2007 import run_seeds as S


def test_the_mean_keeps_the_additive_part_and_averages_the_trees():
    one = pd.DataFrame({"win": [1.5, 0.0], "place": [2.0, 1.0]}, index=["a", "b"])
    table = pd.DataFrame({"start_win": [1.0, 0], "start_place": [2.0, 1], **{f"{k}_{s}": [float(i), 0.0] for i, s in enumerate(S.SEEDS) for k in ("win", "place")}}, index=one.index)
    out = S.arms(one, table)
    assert out["base"] is one and np.isclose(out["mean"].win["a"], 1 + (.5 + 0 + 1 + 2 + 3) / 5) and np.isclose(out["mean"].place["a"], 2 + 6 / 5)
    assert np.isclose(out["first_2"].win["a"], 1.25) and out["seed_104"].win["a"] == 4 and (out["mean"].loc["b"] == [0, 1 - 0]).all()


def test_every_condition_can_stop_it():
    v = lambda d=-.003, c=(-.004, -.002): {m: {"delta": d, "ci95": list(c)} for m in S.R.METRICS}  # noqa: E731
    own, years, bad = {k: v() for k in ("versus_base", "turf", "dirt")}, {str(y): v() for y in range(2022, 2026)}, v(.001, (.0001, .002))
    assert S.passes(own, own, years)
    for change in (lambda o, r, y: o.update(versus_base=bad), lambda o, r, y: o.update(dirt=bad), lambda o, r, y: y.update({"2022": bad, "2023": bad}), lambda o, r, y: r.update(versus_base=bad)):
        z = [copy.deepcopy(p) for p in (own, own, years)]
        change(*z)
        assert not S.passes(*z)
