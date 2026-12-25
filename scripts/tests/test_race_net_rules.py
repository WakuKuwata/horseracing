"""race_net_measure と race_net_confirm の判定と、列の作り方。"""
import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import race_net_confirm as C
from scripts.stable_base2007 import race_net_measure as X

M3 = ("winner_nll", "top2_bce", "top3_bce")


def cell(**d):
    base = {m: (-.002, -.003, -.001) for m in M3} | d
    return {m: {"delta": v[0], "ci95": [v[1], v[2]]} for m, v in base.items()}


def arm(**d):
    return {k: cell(**d) for k in ("versus_base", "turf", "dirt")}


def test_the_column_is_the_distance_from_the_race_and_nobody_may_be_missing():
    q = pd.DataFrame({"race_id": ["a", "a", "b"], "horse_id": ["1", "2", "3"]})
    t = pd.DataFrame({"race_id": ["a", "a", "b"], "horse_id": ["2", "1", "3"], "score": [1., 3., 5.]})
    assert np.allclose(X.column(q, t), [1, -1, 0])
    with pytest.raises(Exception, match="NET_MISSING"):
        X.column(q, t.iloc[:2])


def test_every_condition_of_the_development_can_stop_it():
    good = dict(own=arm(), late=arm(), years={y: cell() for y in "2345"}, over_f=cell())
    ok = lambda **d: X.passes(**(good | d))  # noqa: E731
    bad = cell(top3_bce=(.001, 0, .1))
    assert all(ok().values())
    for name, d in {
        "A1": {"own": arm(winner_nll=(-.001, -.002, -.0001))},  # 95% では 0 未満でも、広げると 0 を超える
        "A2": {"own": arm() | {"dirt": cell(top2_bce=(.002, .001, .003))}},
        "A3": {"years": good["years"] | {"2": bad, "3": bad}},
        "A4": {"late": arm(winner_nll=(.001, 0, .1))},
        "A5": {"over_f": cell(top3_bce=(-.001, -.002, .0001))},
    }.items():
        assert [k for k, v in ok(**d).items() if not v] == [name]


def test_every_condition_of_the_confirmation_is_needed():
    good = dict(old=arm(), years={str(y): cell() for y in C.YEARS}, recent=arm(), old_f=cell(), recent_f=cell())
    ok = lambda **d: C.verdict(**(good | d))  # noqa: E731
    wide, worse = {"top2_bce": (-.001, -.003, .0001)}, {"top3_bce": (.0001, -.001, .001)}
    assert ok()[0] == "IMPROVES"
    for name, d in {
        "old_all_three": {"old": arm(**wide)},
        "no_harm": {"recent": arm() | {"turf": cell(top2_bce=(.002, .001, .003))}},
        "five_of_seven": {"years": good["years"] | {str(y): cell(**worse) for y in (2012, 2013, 2014)}},
        "recent": {"recent": arm(winner_nll=(-.001, -.003, .0001))},
        "over_f": {"recent_f": cell(**worse)},
    }.items():
        result, met = ok(**d)
        assert result == "NOT_CONFIRMED" and [k for k, v in met.items() if not v] == [name]
