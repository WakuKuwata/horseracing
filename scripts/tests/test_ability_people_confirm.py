"""The exceptional confirmation of the jockey and trainer solved apart: its rule and the races it leaves alone."""

import numpy as np
import pandas as pd

from scripts.stable_base2007 import ability_people_confirm as C


def _part(d, wide=.001):
    return {m: {"delta": d, "ci95": [d - wide, d + wide]} for m in C.R.METRICS}


def test_the_rule_is_as_strict_as_said():
    good = {k: _part(-.002) for k in ("versus_base", "turf", "dirt")}
    years = {str(y): _part(-.001) for y in range(7)}
    assert C.verdict(good, years, good, _part(-.002)) == "IMPROVES"
    near = {**good, "versus_base": {**_part(-.002), "winner_nll": _part(-.0011)["winner_nll"]}}  # under 0, but not once widened
    for old, y, recent, miss in (
        (near, years, good, _part(-.002)), ({**good, "versus_base": {**_part(-.002), "top3_bce": _part(-.0005)["top3_bce"]}}, years, good, _part(-.002)),
        ({**good, "dirt": _part(.0015)}, years, good, _part(-.002)), (good, {**years, **{str(k): _part(.001) for k in range(3)}}, good, _part(-.002)),
        (good, years, {**good, "versus_base": _part(.0001)}, _part(-.002)), (good, years, {**good, "turf": _part(.0015)}, _part(-.002)), (good, years, good, _part(-.0005)),
    ):
        assert C.verdict(old, y, recent, miss) == "NOT_CONFIRMED"


def test_a_race_counts_only_when_a_horse_ran_inside_the_window():
    q = pd.DataFrame({"race_id": list("aabbccd"), "horse_id": list("xyzwuvt"), "race_date": pd.Timestamp("2016-05-10")})
    day = int(np.datetime64("2016-05-10", "D").astype(int))
    runs = pd.DataFrame([("x", day - 7, 0.), ("z", day - 6, 0.), ("u", day - 7 - C.M.A.SPAN, 0.), ("v", day - 6 - C.M.A.SPAN, 0.), ("t", day - 30, np.nan)],
                        columns=["horse_id", "day", "gap"])
    assert C.seen(q, runs).tolist() == [True, True, False, False, True, True, False]
