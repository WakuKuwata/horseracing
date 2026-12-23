"""新馬戦だけの確認(sire_confirm)の、範囲・形・合格の条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd

from scripts.stable_base2007 import sire_confirm as C


def test_only_races_where_nobody_has_run_count():
    rows = pd.DataFrame({"race_id": ["b", "b", "a", "a"]})
    assert C.newcomer(rows, [0, 0, 0, 1]).tolist() == [True, True, False, False]


def test_the_place_form_leaves_the_winner_alone():
    q, base = pd.DataFrame({"race_id": ["a", "a"]}), np.tile([.1, .2, .3], (2, 1))
    out = C.moved(q, base, np.tile([.25, .3, .4], (2, 1)))
    assert out["place"][0].tolist() == [[.1, .3, .4]] * 2 and out["all"][0].tolist() == [[.25, .3, .4]] * 2
    assert C.moved(q, base, np.tile([.25, .22, .4], (2, 1)))["all"][1] == 1


def test_the_two_steps_and_every_condition():
    v = lambda: {m: {"delta": -.003, "ci95": [-.004, -.002]} for m in ("winner_nll", *C.PLACE)}  # noqa: E731
    parts = lambda: [{k: v() for k in ("versus_base", "turf", "dirt")}, {k: v() for k in ("versus_base", "turf", "dirt")},  # noqa: E731
                     {"place": v(), "all": v()}, v(), {"place": v(), "all": v()}]
    assert C.verdict(*parts()) == ("IMPROVES", True)
    bad = {"delta": .001, "ci95": [.0001, .002]}
    for change in (lambda p, e, c, o, r: p["versus_base"].update(top3_bce=bad), lambda p, e, c, o, r: c["place"].update(top3_bce=bad), lambda p, e, c, o, r: p["versus_base"].update(top2_bce=bad),
                   lambda p, e, c, o, r: p["dirt"].update(top2_bce=bad), lambda p, e, c, o, r: o.update(top3_bce=bad), lambda p, e, c, o, r: r["place"].update(top3_bce=bad)):
        z = copy.deepcopy(parts())
        change(*z)
        assert C.verdict(*z) == ("NOT_CONFIRMED", False)
    for change in (lambda p, e, c, o, r: e["versus_base"].update(winner_nll=bad), lambda p, e, c, o, r: c["all"].update(winner_nll=bad),
                   lambda p, e, c, o, r: e["turf"].update(winner_nll=bad), lambda p, e, c, o, r: r["all"].update(winner_nll=bad)):
        z = copy.deepcopy(parts())
        change(*z)
        assert C.verdict(*z) == ("IMPROVES", False)
