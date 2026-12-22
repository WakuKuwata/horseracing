import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_flat_rival_base_study as study


def test_rival_followup_respects_seven_day_availability_lag():
    rows = []
    for day, race, horses in (
        ("2024-01-01", "first", ("a", "b", "c")),
        ("2024-01-20", "next", ("b", "d", "e")),
    ):
        for rank, horse in enumerate(horses, 1):
            rows.append((day, race, horse, rank, 1600, rank, 0))
    history = pd.DataFrame(
        rows, columns=[*study.KEYS, "distance", "finish_order", "abnormal_code"]
    )
    future_changed = history.copy()
    future_changed.loc[future_changed.race_id.eq("next"), "finish_order"] = [3, 2, 1]
    cards = pd.DataFrame(
        [
            ("2024-01-26", "target", "a", 1, 1600),
            ("2024-01-26", "target", "b", 2, 1600),
        ],
        columns=[*study.KEYS, "distance"],
    )
    before = study._rivals(cards, history)
    np.testing.assert_array_equal(before, study._rivals(cards, future_changed))
    assert before[0, len(study.FOLLOW)] > 0
    available = cards.assign(race_date="2024-01-27")
    original = study._rivals(available, history)
    changed = study._rivals(available, future_changed)
    assert original[0, 0] > changed[0, 0]
