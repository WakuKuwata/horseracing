"""Synthetic correctness checks before the research protocol is frozen."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

_spec = importlib.util.spec_from_file_location("roi_aux_labels_run", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = run
_spec.loader.exec_module(run)


@pytest.mark.parametrize("weights", [(1., 0., 0.), (1., .5, .25)])
def test_cumulative_gradient_and_hessian_by_finite_differences(weights):
    raw = np.array([-3., -.8, .2, 2.])
    prior = -.7
    delta = run.offsets([4, 8, 12, 18])
    labels = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]], float)
    g, h = run.derivatives(raw, prior, delta, labels, weights)
    eps = 1e-5
    for i in range(len(raw)):
        step = np.eye(len(raw))[i] * eps
        numeric_g = (run.loss(raw + step, prior, delta, labels, weights) -
                     run.loss(raw - step, prior, delta, labels, weights)) / (2 * eps)
        numeric_h = (run.derivatives(raw + step, prior, delta, labels, weights)[0][i] -
                     run.derivatives(raw - step, prior, delta, labels, weights)[0][i]) / (2 * eps)
        assert g[i] == pytest.approx(numeric_g, abs=1e-9)
        assert h[i] == pytest.approx(numeric_h, abs=1e-9)


def test_winner_only_is_binary_logloss_and_auxiliary_labels_change_it():
    raw = np.array([-1., -.5, 0., .5])
    labels = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]], float)
    delta = run.offsets([8] * 4)
    g, h = run.derivatives(raw, -.4, delta, labels, (1, 0, 0))
    p = expit(raw - .4)
    np.testing.assert_allclose(g, p - labels[:, 0])
    np.testing.assert_allclose(h, p * (1 - p))
    changed = labels.copy()
    changed[0, 1:] = 1
    np.testing.assert_array_equal(g, run.derivatives(raw, -.4, delta, changed, (1, 0, 0))[0])
    assert not np.array_equal(run.derivatives(raw, -.4, delta, labels, (1, .5, .25))[0],
                              run.derivatives(raw, -.4, delta, changed, (1, .5, .25))[0])


def test_event_labels_keep_second_third_ties_and_unknown_is_not_negative():
    d = pd.DataFrame({"finish_order": [1, 2, 2, 4, np.nan, np.nan],
                      "result_status": ["finished"] * 4 + ["stopped", "unknown"]})
    y = run.label_frame(d)
    np.testing.assert_array_equal(y[:5], [[1, 1, 1], [0, 1, 1], [0, 1, 1], [0, 0, 0], [0, 0, 0]])
    assert np.isnan(y[5]).all()


def test_heads_are_nested_and_uniform_baseline_is_k_over_n():
    n = np.array([4, 8, 12, 18])
    np.testing.assert_allclose(run.heads(np.zeros(4), 0., n)[:, 0], .5)
    p = run.heads(np.log(1 / (n - 1)), 0., n)
    np.testing.assert_allclose(p, np.arange(1, 4)[None, :] / n[:, None])
    p = run.heads(np.array([-100., -4., 4., 100.]), -.3, n)
    assert np.isfinite(p).all() and (np.diff(p, axis=1) >= 0).all()
    with pytest.raises(ValueError):
        run.offsets([3])


def test_training_categories_and_explicit_feature_projection_ignore_future_labels():
    d = pd.DataFrame({c: [1., 2.] for c in run.base.NUM})
    for c in run.base.CAT:
        d[c] = ["past", "future"]
    maps = run.base.category_maps(d.iloc[:1])
    x = run.matrix(d, maps)
    changed = d.assign(won=[1, 0], y_top2=[0, 1], y_top3=[0, 1], finish_order=[99, 1])
    np.testing.assert_array_equal(x, run.matrix(changed, maps))
    assert np.isnan(x[1, len(run.base.NUM):]).all()
    assert all("future" not in mapping for mapping in maps.values())


def test_accounting_uses_winner_p_only_and_keeps_no_bet_days():
    d = pd.DataFrame({"race_id": ["a", "a", "b", "b"], "race_date": ["2026-01-01"] * 2 + ["2026-01-02"] * 2,
                      "won": [1, 0, 0, 1], "y_top2": [1, 1, 1, 1], "y_top3": [1, 1, 1, 1],
                      "odds": [3, 4, 2, 2], "payout_yen": [280, 0, 0, 190],
                      "auxiliary_win": [.5, .1, .1, .2], "auxiliary_top2": [.9] * 4,
                      "auxiliary_top3": [.99] * 4})
    result, days = run.statistics(d, "auxiliary")
    assert result["n_bets"] == 1 and result["return_yen"] == 280 and result["profit_yen"] == 180
    assert len(days) == 2 and days.n_bets.tolist() == [1, 0]
