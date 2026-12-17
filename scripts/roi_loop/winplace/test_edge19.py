import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edge19 as E  # noqa: E402


def test_gain_is_the_log_ratio_of_the_winner_and_splits_dead_heats():
    o = pd.DataFrame({"race_id": ["a"] * 2 + ["b"] * 3, "race_date": pd.Timestamp("2011-01-05"), "year": 2011, "st_win": ["valid"] * 5, "res_win": [300.0, 0, 120, 150, 0],
                      "M00_p_win": [0.5, 0.5, 0.4, 0.4, 0.4], "M1_p_win": [0.8, 0.2, 0.5, 0.25, 0.25]})
    g = E.gains(o).gain
    assert g["a"] == pytest.approx(np.log(1.6)) and g["b"] == pytest.approx((np.log(1.5) + np.log(0.75)) / 2)


def test_compare_is_welch():
    a, b = np.array([1.0, 2, 3, 4, 2, 3, 1, 4]), np.array([2.0, 1, 1, 2, 3, 1, 1])
    c, t = E.compare(a, b), stats.ttest_ind(b, a, equal_var=False).confidence_interval(0.95)
    assert (c["lo"], c["hi"]) == pytest.approx((t.low, t.high))


@pytest.mark.parametrize("lo,hi,want", [(-0.02, -0.011, "DECLINED"), (-0.009, 0.01, "NO_LARGE_DECLINE"), (-0.012, -0.002, "UNCLEAR"), (-0.02, -0.010, "UNCLEAR")])
def test_reading(lo, hi, want):
    assert E.read({"lo": lo, "hi": hi}) == want
