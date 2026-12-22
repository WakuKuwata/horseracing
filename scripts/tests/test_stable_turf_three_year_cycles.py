import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_turf_three_year_cycles as turf


def test_dead_heat_retains_official_probability_targets():
    rows = pd.DataFrame(
        {
            "race_date": ["2025-01-05"] * 8,
            "race_id": ["t"] * 8,
            "horse_id": [f"h{i}" for i in range(8)],
            "horse_number": np.arange(1, 9),
            "win": [True, True, False, False, False, False, False, False],
            "top2": [True, True, False, False, False, False, False, False],
            "top3": [True, True, True, False, False, False, False, False],
            "place": [True, True, True, False, False, False, False, False],
            "place_training_eligible": [True] * 8,
        }
    )
    placeholder, fit = turf._layout_labels(rows)
    assert not fit.any()
    assert placeholder.win.sum() == 1
    assert rows.win.sum() == 2
    p = np.tile(np.arange(1, 4) / 8, (8, 1))
    events = turf.Scores(rows).events(p)
    assert np.isclose(events["winner_nll"][0][0], -np.log(0.25))
    assert np.isclose(
        events["place_brier"][0][0], ((p[:, 2] - rows.place.to_numpy(float)) ** 2).sum()
    )
