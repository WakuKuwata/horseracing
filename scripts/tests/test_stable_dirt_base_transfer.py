import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_dirt_base_transfer_study as study


def test_cross_surface_form_uses_only_already_available_results():
    history = pd.DataFrame(
        [
            ("2024-01-06", "202406010101", "A", 1, 2, 1800, 110.0, 1, 0),
            ("2024-01-06", "202406010101", "B", 2, 2, 1800, 111.0, 2, 0),
            ("2024-01-15", "202408010201", "A", 1, 1, 1600, 99.0, 1, 0),
            ("2024-01-15", "202408010201", "B", 2, 1, 1600, 101.0, 2, 0),
        ],
        columns=study.RAW,
    )
    cards = pd.DataFrame(
        [("2024-01-21", "202406010301", "A", 1, 2, 1600)],
        columns=[*study.KEYS, "track_code", "distance"],
    )
    first = study._project(cards, history)
    swapped = history.copy()
    swapped.loc[swapped.race_date.eq("2024-01-15"), "finish_order"] = [2, 1]
    np.testing.assert_array_equal(
        first[study.FEATURES], study._project(cards, swapped)[study.FEATURES]
    )
    assert first.other_surface_near_support.iloc[0] == 0
    known = study._project(cards.assign(race_date="2024-01-22"), history)
    assert known.other_surface_near_support.iloc[0] > 0
    assert known.other_surface_match_rank.iloc[0] > 0
