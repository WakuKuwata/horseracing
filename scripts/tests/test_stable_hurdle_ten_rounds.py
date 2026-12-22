import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_hurdle_ten_rounds as study


def test_training_weight_changes_across_races_and_stays_shared_within_each():
    rows = pd.DataFrame({"jump_starts": [0, 1, 0, 2, 4, 3, 5]})
    weights = study._weights(
        rows, np.array([3, 4]), np.array([0, 3]), None, ("inexperience", 0.34)
    )
    np.testing.assert_array_equal(weights[:3], np.repeat(weights[0], 3))
    np.testing.assert_array_equal(weights[3:], np.repeat(weights[3], 4))
    np.testing.assert_allclose(weights.mean(), 1)
    assert weights[0] > weights[3]


def test_context_calibration_assigns_entire_field_to_one_regime():
    rows = pd.DataFrame(
        {"race_id": ["a"] * 4 + ["b"] * 3, "jump_starts": [0, 1, 3, 4, 1, 2, 3]}
    )
    assert study._regime(rows, "experience").tolist() == [True] * 4 + [False] * 3
