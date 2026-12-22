"""Synthetic prefreeze checks for independent binary heads and place accounting."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("separate_place_run", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = run
_spec.loader.exec_module(run)


def test_harville_uniform_and_no_mutation():
    win = np.ones(8) / 8
    copy = win.copy()
    top2, top3 = run.harville(win)
    np.testing.assert_allclose(top2, .25)
    np.testing.assert_allclose(top3, .375)
    np.testing.assert_array_equal(win, copy)
    p = np.array([.3, .2, .15, .12, .1, .07, .04, .02])
    a, b = run.harville(p)
    assert a.sum() == pytest.approx(2)
    assert b.sum() == pytest.approx(3)
    assert (p <= a).all() and (a <= b).all() and (b <= 1).all()


def test_roi_selection_never_uses_final_dividend_or_win_probability():
    frame = pd.DataFrame({"race_id": ["a", "a", "b", "b"], "race_date": ["2026-01-01"] * 2 + ["2026-01-02"] * 2,
                          "candidate_top3": [.5, .6, .2, .3], "candidate_top2": [.4] * 4,
                          "p_win": [.99] * 4, "saved_place_low": [2., 2., 1., 1.],
                          "place_return_yen": [10000, 250, 0, 0]})
    np.testing.assert_array_equal(run.selected(frame, "candidate", "nearpost21"), [False, True, False, False])
    np.testing.assert_array_equal(run.selected(frame, "candidate", "qualified_pdf"), [True, True, False, False])
    changed = frame.assign(place_return_yen=[0] * 4, p_win=[0] * 4)
    np.testing.assert_array_equal(run.selected(frame, "candidate", "nearpost21"), run.selected(changed, "candidate", "nearpost21"))
    totals, daily = run.roi_statistics(frame, "candidate", "nearpost21")
    assert totals["n_bets"] == 1 and totals["profit_yen"] == 150
    assert len(daily) == 2 and daily.n_bets.tolist() == [1, 0]


def test_independent_heads_allow_crossing_without_changing_winner():
    d = pd.DataFrame({"race_id": ["a"] * 4, "p_win": [.1, .2, .3, .4],
                      "candidate_top2": [.8, .2, .3, .4], "candidate_top3": [.7, .4, .5, .6],
                      "y_top2": [0, 0, 1, 1], "y_top3": [0, 1, 1, 1]})
    before = d.p_win.copy()
    metrics = run.quality(d, "candidate")
    assert metrics["top2_above_top3_rows"] == 1
    pd.testing.assert_series_equal(before, d.p_win)
    assert d.candidate_top2.iloc[0] == .8


def test_top2_top3_teachers_and_future_categories_are_independent():
    labels = pd.DataFrame({"finish_order": [1, 2, 3, 4], "result_status": ["finished"] * 4})
    y = run.aux.label_frame(labels)
    np.testing.assert_array_equal(y[:, 1], [1, 1, 0, 0])
    np.testing.assert_array_equal(y[:, 2], [1, 1, 1, 0])
    frame = pd.DataFrame({c: [1., 2.] for c in run.base.NUM})
    for c in run.base.CAT:
        frame[c] = ["past", "future"]
    maps = run.base.category_maps(frame.iloc[:1])
    x = run.aux.matrix(frame.assign(y_top2=[1, 0]), maps)
    changed = run.aux.matrix(frame.assign(y_top2=[0, 1], y_top3=[0, 1]), maps)
    np.testing.assert_array_equal(x, changed)
    assert np.isnan(x[1, len(run.base.NUM):]).all()
