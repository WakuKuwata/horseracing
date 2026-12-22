import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/pl_top3_screen_20261102/run.py"
spec = importlib.util.spec_from_file_location("pl_top3_screen", PATH)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


def labels(ranks):
    return pd.DataFrame({"finish_order": ranks, "result_status": ["finished"] * len(ranks)})


def test_stage1_exact142_equivalence():
    raw = np.array([.3, -.8, .1, .7, 1.1])
    counts = [3, 2]
    plan = m.stage_plan(labels([2, 1, 3, 1, 2]), counts, weights=(1,))
    g, h = m.derivatives(raw, plan)
    bg, bh = m.base.softmax_derivatives(raw, [0, 1, 0, 1, 0], counts)
    np.testing.assert_array_equal(g, bg)
    np.testing.assert_array_equal(h, bh)


def test_gradient_matches_finite_difference():
    raw = np.array([.3, -.8, .1, .7])
    plan = m.stage_plan(labels([2, 1, 4, 3]), [4])
    g, h = m.derivatives(raw, plan)
    eps = 1e-6
    numeric = [(m.loss(raw + np.eye(4)[i] * eps, plan) - m.loss(raw - np.eye(4)[i] * eps, plan)) / (2 * eps) for i in range(4)]
    np.testing.assert_allclose(g, numeric, atol=1e-8)
    assert (h > 0).all()
    assert g.sum() == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("ranks,stage_counts", [([1, 2, 2, 4], [1, 0, 0]),
                                                 ([1, 3, 4, 5], [1, 0, 0]),
                                                 ([1, 2, 4, 5], [1, 1, 0])])
def test_tie_or_missing_rank_stops_only_later_stages(ranks, stage_counts):
    p = m.stage_plan(labels(ranks), [4])
    assert [len(x[1]) for x in p] == stage_counts


def test_nonfinished_stage_and_removed_winners():
    d = labels([1, 2, 3, 4])
    d.loc[2, "result_status"] = "disqualified"
    p = m.stage_plan(d, [4])
    assert [len(x[1]) for x in p] == [1, 1, 0]
    assert p[1][0].tolist() == [1, 2, 3]


@pytest.mark.parametrize("ranks,counts", [([1, 2], [1, 0, 0]), ([1, 2, 3], [1, 1, 0])])
def test_stage_requires_at_least_two_remaining_horses(ranks, counts):
    p = m.stage_plan(labels(ranks), [len(ranks)])
    assert [len(x[1]) for x in p] == counts


def test_shift_and_order_equivariance():
    raw = np.array([1., 2., 3., 4.])
    d = labels([1, 2, 3, 4])
    p = m.stage_plan(d, [4])
    g, h = m.derivatives(raw, p)
    gs, hs = m.derivatives(raw + 80, p)
    np.testing.assert_allclose(g, gs, atol=1e-14)
    np.testing.assert_allclose(h, hs, atol=1e-14)


def test_outcome_columns_do_not_enter_feature_matrix():
    row = {c: 1. for c in m.base.NUM}
    row.update({c: "a" for c in m.base.CAT})
    d = pd.DataFrame([row, row])
    d["finish_order"], d["result_status"] = [1, 2], "finished"
    maps = m.base.category_maps(d)
    expected = m.base.design_matrix(d, maps)
    d["finish_order"], d["result_status"] = [9, 9], "disqualified"
    np.testing.assert_array_equal(expected, m.base.design_matrix(d, maps))
    assert "finish_order" not in m.base.FEATURES and "result_status" not in m.base.FEATURES
