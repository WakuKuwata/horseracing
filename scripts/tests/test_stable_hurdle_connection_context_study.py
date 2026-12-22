import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_hurdle_connection_context_study as study


def test_connections_stay_unaffected_until_result_availability_cutoff():
    raw = pd.DataFrame(
        [("2024-01-01", "a", 1.0), ("2024-01-20", "a", 1000.0)],
        columns=["race_date", "jockey_id", "marker"],
    )
    target = pd.DataFrame(
        [("2024-01-26", "a"), ("2024-01-27", "a"), ("2024-01-27", "b")],
        columns=["race_date", "jockey_id"],
    )
    result = study.DecayedHistory(
        raw, ("jockey_id",), raw[["marker"]].to_numpy(), 90
    ).query(target)
    np.testing.assert_allclose(result[0, 0], np.exp2(-25 / 90))
    assert result[1, 0] > 900
    assert result[2, 0] == 0


def test_staff_change_false_for_a_new_rider_and_unknown_for_missing_rider():
    cards = pd.DataFrame(
        [("2024-01-01", "first", "a", 1, "j1", "t1", "01", 3200, 5, 1, "finished", 3)],
        columns=[*study.CARD, "finish_order", "result_status", "track_code"],
    )
    current = pd.DataFrame(
        [
            ("2024-01-26", "next", "a", 1, "j2", "t1", "01", 3200, 5),
            ("2024-01-27", "next2", "a", 1, None, "t1", "01", 3200, 5),
        ],
        columns=study.CARD,
    )
    result = study.Connections(cards).project(current[study.KEYS], current)
    assert result.rider_same_previous.iat[0] == 0
    assert np.isnan(result.rider_same_previous.iat[1])
    assert result.coach_same_previous.tolist() == [1, 1]
