import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_hurdle_campaign_hazard_study as study


def _history():
    return pd.DataFrame(
        [
            ("2024-01-01", "first", "A", 1, 3, "06", 3100, 3, "finished", 1),
            ("2024-01-01", "first", "B", 2, 3, "06", 3100, 3, "finished", 2),
            ("2024-01-01", "first", "C", 3, 3, "06", 3100, 3, "finished", 3),
            ("2024-01-20", "second", "A", 1, 3, "06", 3100, 3, "stopped", None),
            ("2024-01-20", "second", "B", 2, 3, "06", 3100, 3, "finished", 2),
            ("2024-01-20", "second", "C", 3, 3, "06", 3100, 3, "finished", 1),
        ],
        columns=[
            *study.KEYS,
            "track_code",
            "venue_code",
            "distance",
            "field_size",
            "result_status",
            "finish_order",
        ],
    )


def test_course_and_horse_risk_remain_unchanged_until_seventh_day():
    original = _history()
    changed = original.copy()
    changed.loc[3, ["result_status", "finish_order"]] = ["finished", 3]
    first, second = [study.Campaign(raw, {"A"}) for raw in (original, changed)]
    columns = [f for group in study.BLOCKS.values() for f in group]
    cards = pd.DataFrame(
        {
            "race_date": ["2024-01-26"],
            "horse_id": ["A"],
            "venue": [6],
            "distance": [3100],
            "field_size": [3],
        }
    )
    np.testing.assert_array_equal(
        first.project(cards)[columns], second.project(cards)[columns]
    )
    effective = cards.assign(race_date="2024-01-27")
    before, after = first.project(effective), second.project(effective)
    assert before.trip_course_attrition.iloc[0] > after.trip_course_attrition.iloc[0]
    assert before.hazard_match_complete.iloc[0] < after.hazard_match_complete.iloc[0]
    assert before.rest_match_evidence.notna().all()
