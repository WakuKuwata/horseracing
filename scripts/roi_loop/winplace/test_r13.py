"""r13 の買い目と精算: 線・同じ点数の選び方・返還と発売なしの扱い。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r13 as R


def rows():
    o = pd.DataFrame({"race_id": ["a"] * 5 + ["b"] * 5, "horse_number": list(range(1, 6)) * 2, "race_date": pd.Timestamp("2015-01-05"), "year": 2015,
                      "Op": 2.0, "ev_new": [1.3, 1.0, 0.99, 0.5, 0.4, 1.1, 0.9, 0.8, 0.7, 0.6], "ev_now": [0.9, 1.25, 1.0, 0.5, 0.4, 0.3, 1.1, 0.8, 0.7, 0.6]})
    o.loc[5:, "race_date"] = pd.Timestamp("2015-01-06")
    return o


def test_books_use_the_registered_lines_and_equal_counts():
    b = R.books(rows())
    assert np.flatnonzero(b["new"]).tolist() == [0, 1, 5]
    assert np.flatnonzero(b["now"]).tolist() == [1]
    assert np.flatnonzero(b["old_method_100"]).tolist() == [1, 2, 6]
    assert b["old_method_same_count"].sum() == 3 and b["new_method_count_of_now"].tolist().index(True) == 0


def test_refunds_and_races_without_place_bets_are_not_counted():
    o = rows()
    p = o[["race_id", "horse_number", "race_date"]].assign(started=True, res_win=0.0, res_place=0.0, hjc_win_n=1, hjc_place_n=2)
    p.loc[0, "res_place"], p.loc[1, "started"] = 150.0, False
    p.loc[5:, "hjc_place_n"] = 0
    s = R.settle(o, p)
    assert s.cost.tolist()[:3] == [100.0, 0.0, 100.0] and s.paid[0] == 150.0
    assert not s.valid[5:].any() and not s.sold[5:].any() and s.sold[:5].all()


def test_frame_keeps_only_decisions_within_30_minutes_and_sums_to_the_paid_places():
    n = 8
    base = pd.DataFrame({"race_id": ["a"] * n + ["b"] * n, "horse_number": list(range(1, n + 1)) * 2, "race_date": pd.Timestamp("2015-01-05"), "year": 2015,
                         "lead": [20.0] * n + [31.0] * n, "Op": 1.0, "qw": 1 / n, "f": 0.0})
    o = R.frame(base, np.zeros(2 * n), R.DEV)
    assert set(o.race_id) == {"a"} and o.ev_now.sum() == pytest.approx(3.0) and (o.ev_new == 1.0).all()
