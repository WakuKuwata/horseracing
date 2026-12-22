"""Closed-form paired-ratio and sealed-selection boundary checks, with no fits."""

# ruff: noqa: E402 -- numerical thread limits precede numerical imports.
import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location(
    "disagreement_test_evaluation", HERE / "evaluation.py"
)
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)


def test_paired_roi_is_difference_after_two_ratios():
    result = E.paired_ratio_ci([200, 800], [1, 2], [100, 200], [1, 1], 0.2)
    np.testing.assert_allclose(result["ci"], [1.1, 1.9], atol=1e-14, rtol=0)
    assert result["undefined_replicates"] == 0


def test_any_zero_denominator_in_either_arm_holds_paired_interval():
    for candidate, control in [([0, 2], [1, 1]), ([1, 2], [0, 1])]:
        result = E.paired_ratio_ci([200, 800], candidate, [100, 200], control, 0.2)
        assert result["ci"] is None and result["undefined_replicates"] == 1


def test_year_draws_preserve_each_year_total_for_every_rep_including_zero_purchase_days():
    days = ["2024-01-01", "2024-01-02", "2025-01-01", "2025-01-02", "2025-01-03"]
    draws = E.year_draws(days, b=11, seed=17)
    np.testing.assert_array_equal(draws[:, :2].sum(axis=1), np.full(11, 2))
    np.testing.assert_array_equal(draws[:, 2:].sum(axis=1), np.full(11, 3))
    assert draws.shape == (11, 5) and (draws >= 0).all()


def test_selection_includes_boundary_and_refuses_outcome_input():
    predictions = pd.DataFrame(
        [
            {
                "race_date": "2024-01-02",
                "race_id": "202405010101",
                "horse_id": "h1",
                "horse_number": 1,
                "n": 5,
                "year": 2024,
                "closing_win_odds": 5.0,
                "p_control": 0.2,
                "p_disagreement": 0.3,
            }
        ]
    )
    selected = E.select_bets(predictions)
    assert selected.policy.eq("control__win_ge_020__ev_ge_100").sum() == 1
    assert not selected.policy.eq("control__win_ge_020__ev_ge_110").any()
    assert selected.policy.eq("disagreement__win_ge_030__ev_ge_120").sum() == 1
    assert selected.stake_yen.eq(100).all()
    with pytest.raises(ValueError, match="selection_input_contains_outcomes"):
        E.select_bets(predictions.assign(y_win=1))
