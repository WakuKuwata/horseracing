import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[1] / "roi_explore/race_bagging_replay_20261103.py"
spec = importlib.util.spec_from_file_location("race_bagging_replay", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_normalization_uses_entire_field_and_not_selected_horses():
    p = m.full_field_normalize([.7, .1, .4, .4], ["a", "a", "b", "b"])
    np.testing.assert_allclose(p, [.875, .125, .5, .5])


def test_policy_strict_boundary_budget_and_deterministic_ties():
    d = pd.DataFrame(dict(race_id=["a"] * 3, horse_id=["c", "a", "b"],
                         horse_number=[3, 1, 2], ev=[1.2, 1.3, 1.3]))
    np.testing.assert_array_equal(m.stakes(d, "ev", "flat100"), [0, 100, 100])
    np.testing.assert_array_equal(m.stakes(d, "ev", "budget1000"), [0, 500, 500])


def test_missing_bets_are_null_and_one_day_interval_is_undefined():
    d = pd.DataFrame(dict(race_id=["a"] * 2, horse_id=["a", "b"], horse_number=[1, 2],
                         race_date=["2026-10-31"] * 2, post_time=["2026-10-31T12:00:00Z"] * 2,
                         payout_yen=[1000, 0], query_normalized_ev=[1., 1.],
                         row_normalized_ev=[1.3, 1.], current_ens15_raw_ev=[1., 1.]))
    result = m.summary(d, "flat100")
    assert result["arms"]["query_normalized"]["roi"] is None
    assert result["query_minus_row"]["roi_difference"] is None
    assert result["query_minus_row"]["profit_difference_yen"] == -900
    assert result["query_minus_row"]["roi_ci95"] is None
