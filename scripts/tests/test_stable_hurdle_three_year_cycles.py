import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_hurdle_three_year_cycles as study


def test_shared_winner_and_third_place_tie_keep_complete_race_in_metrics():
    rows = pd.DataFrame(
        {
            "race_id": ["a"] * 5 + ["b"] * 8,
            "win": [True, True, False, False, False, True, *([False] * 7)],
            "top2": [True, True, False, False, False, True, True, *([False] * 6)],
            "place": [
                True,
                True,
                False,
                False,
                False,
                True,
                True,
                True,
                True,
                *([False] * 4),
            ],
            "place_training_eligible": [True] * 13,
        }
    )
    p = np.repeat([[0.2, 0.4, 0.6], [0.125, 0.25, 0.375]], [5, 8], axis=0)
    loss = study._losses(rows, p)
    np.testing.assert_allclose(loss["winner_nll"][0], -np.log([0.4, 0.125]))
    np.testing.assert_array_equal(loss["winner_nll"][1], [1, 1])
    np.testing.assert_array_equal(loss["place_brier"][1], [5, 8])
    np.testing.assert_allclose(
        loss["place_brier"][0], [2 * 0.6**2 + 3 * 0.4**2, 4 * 0.625**2 + 4 * 0.375**2]
    )


def test_missing_settlement_removed_from_place_only():
    rows = pd.DataFrame(
        {
            "race_id": ["a"] * 3,
            "win": [True, False, False],
            "top2": [True, True, False],
            "place": pd.array([None, None, None], dtype="boolean"),
            "place_training_eligible": [False] * 3,
        }
    )
    result = study._losses(rows, np.repeat([[1 / 3, 2 / 3, 1]], 3, axis=0))
    assert result["winner_nll"][1].tolist() == [1]
    assert result["top2_brier"][1].tolist() == [3]
    assert result["place_brier"][1].tolist() == [0]
