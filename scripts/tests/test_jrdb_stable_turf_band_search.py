import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_turf_band_search as study


def test_turf_history_waits_seven_days_and_keeps_missing_sectionals():
    form = pd.DataFrame(
        {
            "race_date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "race_id": ["202405010101", "202405010101", "202405010201"],
            "horse_id": ["A", "B", "A"],
            "distance": [1200, 1200, 1800],
            "track_code": [1, 1, 2],
            "abnormal_code": [0, 0, 0],
            "finish_time": [70, 68, 115],
            "finish_order": [2, 1, 1],
            "first_3f": [-2, 34, 36],
            "last_3f": [34, 33, 38],
            "corner_1": [0, 1, 1],
            "corner_2": [3, 1, 1],
            "corner_3": [2, 1, 1],
            "corner_4": [2, 1, 1],
            "top3": [True, True, True],
        }
    )
    targets = pd.DataFrame(
        {
            "race_date": ["2024-01-07", "2024-01-08", "2024-01-09"],
            "race_id": ["202405010301", "202405010401", "202405010501"],
            "horse_id": ["A", "A", "A"],
            "distance": [1400, 1400, 1600],
            "venue_code": ["05", "05", "05"],
        }
    )
    found, _ = study._turf_features(targets, form)

    np.testing.assert_allclose(found.same_band_count, [np.nan, 1, np.nan])
    np.testing.assert_allclose(found.same_band_seconds_gap_3, [np.nan, 2 / 1.2, np.nan])
    np.testing.assert_allclose(found.turf_distance_delta, [np.nan, 200, 400])
    assert found.turf_form_early_ability_3.isna().all()


def test_adjacent_weights_decay_and_keep_the_same_average_scale():
    weights = study._weight(
        np.array([1200, 1400, 1700, 2800]), "short", "neighbor_300m"
    )
    np.testing.assert_allclose(weights.mean(), 1)
    np.testing.assert_allclose(weights / weights[0], [1, 1, 0.5, 0.1])
    grid = study.proposals()
    assert len(grid) == len({t["id"] for t in grid}) == 360
