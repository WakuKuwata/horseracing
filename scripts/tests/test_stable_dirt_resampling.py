import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_dirt_resampling_study as study


def test_causal_day_resampling_retains_whole_fields_with_positive_weights():
    rows = pd.DataFrame(
        {
            "race_date": ["2024-01-01"] * 3 + ["2024-01-07"] * 5 + ["2024-01-08"] * 4,
            "race_id": ["a"] * 3 + ["b"] * 2 + ["c"] * 3 + ["d"] * 4,
        }
    )
    a = study._day_weights(rows, 271)
    b = study._day_weights(rows, 509)
    np.testing.assert_array_equal(a, study._day_weights(rows, 271))
    assert np.isclose(a.mean(), 1) and np.all(a > 0)
    assert np.unique(a).size == rows.race_date.nunique()
    assert rows.assign(w=a).groupby("race_id").w.nunique().eq(1).all()
    assert np.any(a != b)
