"""old_mix_measure の列の作り方、走りのない馬の見分け方、判定。"""
import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import old_mix_measure as X

M3 = ("winner_nll", "top2_bce", "top3_bce")


def cell(**d):
    base = {m: (-.002, -.003, -.001) for m in M3} | d
    return {m: {"delta": v[0], "ci95": [v[1], v[2]]} for m, v in base.items()}


def arm(**d):
    return {k: cell(**d) for k in ("versus_base", "turf", "dirt")}


YEARS = {y: cell() for y in "2345"}


def test_the_members_are_averaged_and_the_old_mark_is_taken_off():
    one, two = {"r1": {"nk:1": (.2, 0, 0), "2": (.8, 0, 0)}}, {"r1": {"nk:1": (.4, 0, 0), "2": (.6, 0, 0)}}
    out = X.mean_of([one, two]).set_index("horse_id").win
    assert out.to_dict() == pytest.approx({"1": .3, "2": .7})
    double = {"r1": {"nk:1": (.2, 0, 0), "1": (.8, 0, 0)}, "r2": {"5": (1 - 1e-9, 0, 0)}}  # 目印を外すと同じ馬
    assert X.mean_of([double]).race_id.tolist() == ["r2"]


def test_a_race_with_an_unknown_horse_is_not_used():
    q = pd.DataFrame({"race_id": ["a", "a", "b", "b"], "horse_id": ["1", "2", "3", "4"]})
    x, known = X.column(q, pd.DataFrame({"race_id": ["a", "a", "b"], "horse_id": ["1", "2", "3"], "win": [.2, .8, .5]}))
    assert known.tolist() == [True, True, False, False] and x[2:].tolist() == [0, 0]
    assert x[0] == pytest.approx(-x[1]) and x[1] == pytest.approx(np.log(4) / 2)


def test_without_a_run_looks_at_the_horse_not_at_the_race():
    q = pd.DataFrame({"race_id": ["a", "a", "a"], "horse_id": ["1", "2", "3"], "race_date": ["2025-01-20"] * 3})
    day = X.M.A.days(pd.Series(["2024-12-01", "2025-01-18"]))
    runs = pd.DataFrame({"horse_id": ["1", "3"], "day": day, "gap": [-.5, -.5]})  # 3 は 2 日前の走りだけ=読まない
    assert X.without_a_run(q, runs).tolist() == [False, True, True] and X.PC.seen(q, runs).all()


def test_every_condition_can_stop_it():
    good = dict(own=arm(), late=arm(), years=YEARS, over_f=cell(), dry=cell())
    ok = lambda **d: X.passes(**(good | d))  # noqa: E731
    assert all(ok().values())
    assert not ok(own=arm(winner_nll=(-.001, -.002, -.0001)))["A1"]  # 95% では 0 未満でも、広げると 0 を超える
    assert not ok(own=arm() | {"dirt": cell(top2_bce=(.002, .001, .003))})["A2"]
    bad = cell(top3_bce=(.001, 0, .1))
    assert not ok(years=YEARS | {"2": bad, "3": bad})["A3"]
    assert not ok(late=arm(winner_nll=(.001, 0, .1)))["A4"]
    assert not ok(over_f=cell(top3_bce=(-.001, -.002, .0001)))["A5"]
    assert not ok(dry=cell(winner_nll=(-.001, -.002, .0001)))["A6"]


def test_the_simple_form_is_chosen_unless_the_other_is_clearly_better():
    near = cell(top3_bce=(-.001, -.003, .001))
    assert X.choose(["one", "split"], near) == "one" and X.choose(["one", "split"], cell()) == "split"
    assert X.choose(["split"], near) == "split" and X.choose([], near) is None
