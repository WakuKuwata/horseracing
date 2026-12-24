"""old_mix_confirm の判定。"""
from scripts.stable_base2007 import old_mix_confirm as X

M3 = ("winner_nll", "top2_bce", "top3_bce")


def cell(**d):
    base = {m: (-.002, -.003, -.001) for m in M3} | d
    return {m: {"delta": v[0], "ci95": [v[1], v[2]]} for m, v in base.items()}


def arm(**d):
    return {k: cell(**d) for k in ("versus_base", "turf", "dirt")}


def test_every_condition_is_needed():
    good = dict(old=arm(), years={str(y): cell() for y in X.YEARS}, recent=arm(), old_f=cell(), recent_f=cell())
    ok = lambda **d: X.verdict(**(good | d))  # noqa: E731
    assert ok()[0] == "IMPROVES"
    wide, worse = {"top2_bce": (-.001, -.003, .0001)}, {"top3_bce": (.0001, -.001, .001)}
    for name, d in {
        "old_all_three": {"old": arm(**wide)},
        "no_harm": {"recent": arm() | {"turf": cell(top2_bce=(.002, .001, .003))}},
        "five_of_seven": {"years": good["years"] | {str(y): cell(**worse) for y in (2012, 2013, 2014)}},
        "recent": {"recent": arm(**worse)},
        "over_f": {"recent_f": cell(**worse)},
    }.items():
        result, met = ok(**d)
        assert result == "NOT_CONFIRMED" and [k for k, v in met.items() if not v] == [name]
    assert ok(recent=arm(**wide))[0] == "IMPROVES" and ok(years=good["years"] | {"2012": cell(**worse), "2013": cell(**worse)})[0] == "IMPROVES"
    assert not ok(old_f=cell(winner_nll=(-.001, -.002, .0001)))[1]["over_f"]
