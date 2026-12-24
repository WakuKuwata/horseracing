"""miss_place_measure の判定と、値の戻し方。"""
import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import miss_place_measure as X

M3 = ("winner_nll", "top2_bce", "top3_bce")


def cell(**d):
    base = {m: (-.002, -.003, -.001) for m in M3} | d
    return {m: {"delta": v[0], "ci95": [v[1], v[2]]} for m, v in base.items()}


def arm(**d):
    return {k: cell(**d) for k in ("versus_base", "turf", "dirt")}


YEARS = {y: cell() for y in "2345"}


def test_stage_needs_the_winner_first_then_the_place():
    assert X.stage(arm(), arm(), YEARS) == "ALL"
    assert X.stage(arm(winner_nll=(-.001, -.0021, .0001)), arm(), YEARS) is None
    assert X.stage(arm(winner_nll=(-.001, -.0021, -.0001)), arm(), YEARS) is None  # 広げた上端が 0 を超える
    assert X.stage(arm(top3_bce=(-.0001, -.0003, .0001)), arm(), YEARS) == "WIN"
    assert X.stage(arm(top2_bce=(.0001, -.0001, .0003)), arm(), YEARS) == "WIN"
    assert X.stage(arm(), arm(top3_bce=(.0001, 0, .1)), YEARS) == "WIN"
    assert X.stage(arm() | {"dirt": cell(top2_bce=(.002, .001, .003))}, arm(), YEARS) == "WIN"
    bad = cell(winner_nll=(.001, 0, .1))
    assert X.stage(arm(), arm(), YEARS | {"2": bad, "3": bad}) is None


def test_choose_prefers_the_simple_form():
    near, better = cell(top3_bce=(-.001, -.003, .001), winner_nll=(-.001, -.003, .001)), cell()
    assert X.choose({"one": "ALL", "surface": "ALL"}, near) == ("CONTINUE_ALL", "one")
    assert X.choose({"one": "ALL", "surface": "ALL"}, better) == ("CONTINUE_ALL", "surface")
    assert X.choose({"one": "WIN", "surface": "ALL"}, near) == ("CONTINUE_ALL", "surface")
    assert X.choose({"one": "WIN", "surface": None}, near) == ("CONTINUE_WIN", "one")
    assert X.choose({"one": None, "surface": None}, near) == ("CLOSED", None)


@pytest.fixture
def rows():
    rng = np.random.default_rng(1)
    q = pd.DataFrame({"race_id": np.repeat([f"r{i}" for i in range(6)], 9)})
    win = pd.Series(rng.dirichlet(np.ones(9) * 3, 6).ravel())
    under = np.column_stack([win, np.clip(win * 1.9, 0, .95), np.clip(win * 2.6, 0, .98)])
    return q, under, rng.normal(0, .1, (54, 2)), rng.normal(0, 1, (54, 2)), rng.normal(0, .3, 54)


def test_zero_weight_on_f_gives_the_base_and_races_without_a_run_take_the_other_weights(rows):
    q, under, s, x, f = rows
    on = np.repeat([True] * 5 + [False], 9)
    d = {"base": x} | {k: v for a in X.CANDIDATES for k, v in ((a, np.column_stack([x, f])), (f"{a}_alone", f[:, None]))}
    w2, zero = [np.array([-.1, .2, .3])] * 2, [np.array([-.1, .2, .3, 0.])] * 2
    w = {"base": w2, "one": zero, "one_alone": [np.zeros(2)] * 2, "surface": [np.array([-.1, .2, .3, .3])] * 2, "surface_alone": [np.array([0., .3])] * 2}
    v, _ = X.values(q, under, s, on, d, w)
    assert np.allclose(v["one"], v["base"], atol=1e-12) and np.array_equal(v["base"][~on], v["v44"][~on])
    assert not np.allclose(v["surface"][~on], v["base"][~on]) and not np.allclose(v["surface"][on], v["base"][on])
    for z in v.values():
        assert (z[:, 0] <= z[:, 1] + 1e-12).all() and (z[:, 1] <= z[:, 2] + 1e-12).all()
        assert np.allclose(pd.Series(z[:, 0]).groupby(q.race_id).sum(), 1)


def test_confirmation_needs_both_the_winner_and_the_place():
    from scripts.stable_base2007 import miss_place_confirm as C
    y7 = {str(i): cell() for i in range(7)}
    worse = {str(i): cell(top3_bce=(.001, 0, .1)) for i in range(3)}
    assert C.verdict(arm(), y7, arm()) == ("IMPROVES", True, True)
    assert C.verdict(arm(top2_bce=(-.001, -.003, .0001)), y7, arm()) == ("NOT_CONFIRMED", True, False)
    assert C.verdict(arm(), y7, arm(winner_nll=(.0001, -.003, .003))) == ("NOT_CONFIRMED", False, True)
    assert C.verdict(arm(), y7 | worse, arm()) == ("NOT_CONFIRMED", True, False)
    assert C.verdict(arm(), y7, arm() | {"turf": cell(top3_bce=(.002, .001, .003))})[2] is False


def test_confirmation_values_equal_the_development_form(rows):
    from scripts.stable_base2007 import miss_place_confirm as C
    q, under, s, x, f = rows
    on = np.repeat([True] * 5 + [False], 9)
    d = {"base": x, "one": np.column_stack([x, f]), "one_alone": f[:, None]}
    w = {"base": [np.array([-.1, .2, .3])] * 2, "one": [np.array([-.1, .2, .3, .4])] * 2, "one_alone": [np.array([0., .3])] * 2}
    v, _ = X.values(q, under, s, on, d | {"surface": d["one"], "surface_alone": d["one_alone"]}, w | {"surface": w["one"], "surface_alone": w["one_alone"]})
    c, _ = C.values(q, under, s, on, d, w)
    assert np.array_equal(c["one"], v["one"]) and np.array_equal(c["base"], v["base"]) and np.array_equal(c["now"], v["v44"])
