"""着内だけの確認(entry_confirm)の判定の小さな確かめ。"""

import copy

from scripts.stable_base2007 import entry_confirm as C


def _report():
    v = lambda: {m: {"delta": -.0004, "ci95": [-.0007, -.0001]} for m in C.R.METRICS}  # noqa: E731
    return {k: v() for k in ("versus_base", "turf", "dirt")}


def test_every_condition_can_stop_it():
    r = _report()
    assert C.verdict(r, True) == "IMPROVES" and C.verdict(r, False) == "NOT_CONFIRMED"
    for where, metric, value in (("versus_base", "top3_bce", {"delta": -.0002, "ci95": [-.0005, .0001]}), ("versus_base", "top2_bce", {"delta": .0001, "ci95": [-.0002, .0004]}),
                                 ("dirt", "top2_bce", {"delta": .0004, "ci95": [.0001, .0007]})):
        q = copy.deepcopy(r)
        q[where][metric] = value
        assert C.verdict(q, True) == "NOT_CONFIRMED", where
    q = copy.deepcopy(r)
    q["turf"]["top3_bce"] = {"delta": -.0001, "ci95": [-.0006, .0004]}  # unclear on one surface is not harm
    assert C.verdict(q, True) == "IMPROVES"
