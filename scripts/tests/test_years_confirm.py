"""学ぶ年を増やした形の 2026 年での確認(years_confirm)の合格の条件。"""

from scripts.stable_base2007 import years_confirm as C


def _part(win=(-.003, .005), two=(-.0004, .0003), three=(-.0005, .0003)):
    return {m: {"delta": d, "ci95": [d - h, d + h]} for m, (d, h) in zip(("winner_nll", "top2_bce", "top3_bce"), (win, two, three), strict=True)}


def _whole(**k):
    return {"versus_base": _part(**k), "turf": _part(two=(-.0004, .0009)), "dirt": _part()}


def test_the_winner_may_be_uncertain_but_not_worse():
    assert C.verdict(_whole()) == "IMPROVES"
    assert C.verdict(_whole(win=(.0001, .005))) == "NOT_CONFIRMED"


def test_both_place_measures_must_be_clear_and_no_surface_may_be_hurt():
    assert C.verdict(_whole(two=(-.0002, .0003))) == "NOT_CONFIRMED"
    assert C.verdict(_whole(three=(-.0002, .0003))) == "NOT_CONFIRMED"
    assert C.verdict({**_whole(), "dirt": _part(win=(.006, .005))}) == "NOT_CONFIRMED"
