"""父の産駒の測定(sire_measure)の、列の選び方・本番の扱い・合格の条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import sire_measure as S
from scripts.stable_base2007.build import BuildError


def test_columns_follow_the_rows_and_every_arm_reads_its_own_side():
    rows = pd.DataFrame({"race_id": ["r1", "r1", "r2"], "horse_id": ["1", "2", "3"]})
    table = pd.DataFrame({"race_id": rows.race_id, "horse_id": rows.horse_id, "jrdb197_b_sire_exc_all": [1, 2, 3], "jrdb197_b_damsire_exc_all": [4, 5, 6],
                          "jrdb197_b_dam_exc_all": [7, 8, np.nan]}).iloc[::-1]
    names, x = S.columns(rows, np.zeros((3, len(S.CONTEXT))), table)
    assert names == [*S.CONTEXT, "sire_exc_all", "damsire_exc_all", "dam_exc_all"] and x[:, -3].tolist() == [1, 2, 3] and np.isnan(x[2, -1])
    n = len(S.CONTEXT)
    assert S.used(names, "control") == [*range(n)] and S.used(names, "sire") == [*range(n + 1)] and S.used(names, "blood") == [*range(n + 3)]
    with pytest.raises(BuildError):
        S.columns(rows, np.zeros((3, len(S.CONTEXT))), table.iloc[1:])


def test_a_race_whose_order_breaks_is_left_as_it_was():
    rows = pd.DataFrame({"race_id": ["b", "b", "a", "a"]})
    base, moved = np.tile([.1, .2, .3], (4, 1)), np.array([[.3, .2, .4], [.1, .2, .3], [.2, .3, .4], [.1, .1, .1]])
    out, n = S.shown(rows, base, moved)
    assert n == 1 and (out[:2] == base[:2]).all() and (out[2:] == moved[2:]).all()


def test_every_condition_can_stop_it():
    v = lambda: {m: {"delta": -.003, "ci95": [-.004, -.002]} for m in S.R.METRICS}  # noqa: E731
    own, years, control = {k: v() for k in ("versus_base", "turf", "dirt")}, {y: v() for y in ("2022", "2023", "2024", "2025")}, v()
    assert S.passes(own, own, years, control)
    for change in (lambda o, r, y, c: o["versus_base"]["winner_nll"]["ci95"].__setitem__(1, -.0001), lambda o, r, y, c: y["2024"]["winner_nll"].update(delta=.0001),
                   lambda o, r, y, c: o["turf"]["top2_bce"].update(ci95=[.0001, .002]), lambda o, r, y, c: r["versus_base"]["winner_nll"].update(delta=.0001),
                   lambda o, r, y, c: c["winner_nll"]["ci95"].__setitem__(1, .0001)):
        parts = [copy.deepcopy(p) for p in (own, own, years, control)]
        change(*parts)
        assert not S.passes(*parts)
