import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_distance_search as study


def _card():
    sizes = np.array([3, 3, 3, 3])
    rows = pd.DataFrame(
        {
            "track_code": np.repeat([1, 2, 1, 2], sizes),
            "distance": np.repeat([1400, 1800, 2200, 2400], sizes),
            "exp_distance_delta": [0, 300, 0] * 4,
            "exp_surface_changed": [0] * 12,
            "exp_starts": [3] * 12,
            "joken_code": ["A2"] * 12,
            "age": [3] * 12,
        }
    )
    return rows, sizes


def test_cut_points_route_the_whole_race_and_keep_distance_change_separate():
    rows, sizes = _card()
    gates = study._gates(rows, sizes)

    assert gates["short"].tolist() == [True, False, False, False]
    assert gates["dirt_mile"].tolist() == [False, True, False, False]
    assert gates["turf_mid_2200"].tolist() == [False, False, True, False]
    assert gates["long_2000"].tolist() == [False, False, True, True]
    assert gates["distance_switch"].all()
    assert len(study.proposals()) == 64


def test_missing_surface_distance_cell_keeps_the_surface_model():
    rows, sizes = _card()
    gates = study._gates(rows, sizes)
    full = {
        key: np.full((sizes.sum(), 3), value, dtype=float)
        for key, value in {
            "global_study": 0,
            "turf": 1,
            "dirt": 2,
            "turf_short": 3,
            "dirt_mile": 4,
            "turf_mid_2200": 5,
        }.items()
    }
    strict = study._policy("surface_distance4", full, gates, sizes)
    partial = study._policy("partial_surface_distance4", full, gates, sizes)
    np.testing.assert_array_equal(strict[::3, 0], [3, 4, 5, 2])
    np.testing.assert_array_equal(partial[::3, 0], [2, 3, 3, 2])
