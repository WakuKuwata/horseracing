"""出走条件と実績の測定(entry_measure)の、列の並べ方・木の学び方・合格の条件の小さな確かめ。"""

import copy

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import deep_measure as DM
from scripts.stable_base2007 import entry_measure as E
from scripts.stable_base2007 import run_deep as D
from scripts.stable_base2007.build import BuildError


def _tables():
    rows = pd.DataFrame({"race_id": ["202205010101"] * 2 + ["202209010101"], "horse_id": ["1", "2", "3"]})
    table = pd.DataFrame({"race_id": rows.race_id, "horse_id": rows.horse_id, "a_x": [1, np.nan, 3], "a_stable_rank": [9, 9, 9], "b_y": [4, 5, 6]}).iloc[::-1]
    races = pd.DataFrame({"race_id": ["202205010101", "202209010101"], "distance": [1200, 1800], "track_code": [1, 2]})
    return rows, np.array([[.5, .7, .8], [.5, .6, .7], [1, 1, 1]]), table, races


def test_columns_follow_the_rows_and_leave_the_hindsight_rank_out():
    names, x = E.columns(*_tables())
    assert names == [*E.CONTEXT, "a_x", "b_y"]
    assert x[:, 1].tolist() == [1200, 1200, 1800] and x[:, 2].tolist() == [5, 5, 9] and x[:, 3].tolist() == [2, 2, 1]
    assert x[:, -1].tolist() == [4, 5, 6] and np.isnan(x[1, -2]) and x[0, 4] == 0
    rows, form, table, races = _tables()
    with pytest.raises(BuildError):
        E.columns(rows, form, table.iloc[1:], races)


def test_the_trees_find_a_column_that_wins_and_ignore_noise(monkeypatch):
    monkeypatch.setattr(D, "TREE", {**D.TREE, "min_data_in_leaf": 50})
    monkeypatch.setattr(E, "MOST", 160)
    rng, races, size = np.random.default_rng(5), 1500, 8
    n, race = races * size, np.repeat(np.arange(races), size)
    x = rng.normal(size=(n, 3)).astype("float32")
    order = pd.Series(-(x[:, 0] + rng.gumbel(size=n))).groupby(race).rank().to_numpy()
    rows = pd.DataFrame({"race_id": race.astype(str), "win": (order == 1).astype(float), "top3": (order <= 3).astype(float)})
    form, late = np.column_stack([np.full(n, k / size) for k in (1, 2, 3)]), race >= 1000
    start = np.zeros((n, 2))
    good, rounds = E.learned(x, rows, form, start, late, start[late], 2)
    assert min(rounds.values()) > 20
    for k in DM.KINDS:
        assert np.corrcoef(good[k].predict(x), x[:, 0])[0, 1] > 0.8
        assert good[k].feature_importance("gain").argmax() == 0
    _, none = E.learned(x[:, 1:], rows, form, start, late, start[late], 2)
    assert max(none.values()) < min(rounds.values())


def _made(delta):
    v = lambda d: {m: {"delta": d, "ci95": [d - .001, d + .001]} for m in E.R.METRICS}  # noqa: E731
    return {k: v(delta) for k in ("versus_base", "turf", "dirt")}, {y: v(delta) for y in ("2022", "2023", "2024", "2025")}, v(delta)


def test_every_condition_can_stop_it():
    own, years, control = _made(-.003)
    assert E.passes(own, own, years, control)
    for change in (lambda o, r, y, c: o["versus_base"]["winner_nll"]["ci95"].__setitem__(1, -.0004), lambda o, r, y, c: y["2025"]["winner_nll"].update(delta=.0001),
                   lambda o, r, y, c: o["dirt"]["top3_bce"].update(ci95=[.0001, .002]), lambda o, r, y, c: r["versus_base"]["winner_nll"].update(delta=.0001),
                   lambda o, r, y, c: c["winner_nll"]["ci95"].__setitem__(1, .0001), lambda o, r, y, c: o["versus_base"]["top2_bce"].update(delta=.0001, ci95=[-.001, .001])):
        o, late, y, c = (copy.deepcopy(v) for v in (own, own, years, control))
        change(o, late, y, c)
        assert not E.passes(o, late, y, c)
    y = copy.deepcopy(years)
    y["2022"]["winner_nll"]["delta"] = .001
    assert E.passes(own, own, y, control)
