import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_turf_context_search as search


def test_course_identifies_geometry_only_when_the_card_matches_distance():
    a = "202405010101"
    b = "202405010102"
    frame = pd.DataFrame({"race_id": [a, a, b], "distance": [1800, 1800, 2000]})
    cards = pd.DataFrame(
        {
            "race_id": [a, b],
            "bac_distance": [1800, 1600],
            "bac_turn": [2, 1],
            "bac_inout": [1, 1],
        }
    )
    derived, layout = search._layout(frame, cards)
    assert layout.iloc[:2].tolist() == ["05/1800/2/1"] * 2
    assert pd.isna(layout.iloc[2]) and pd.isna(derived.bac_turn.iloc[2])


def test_pace_matchup_uses_only_other_horses_and_measures_adjacent_coverage():
    rows = pd.DataFrame(
        {
            "race_id": ["A"] * 5,
            "horse_number": [1, 2, 3, 4, 5],
            "idm": [10, 20, 30, 40, 50],
            "turf_form_lead_3": [0.75, 0.1, 0.60, 0.20, np.nan],
            "turf_form_late_ability_3": [0.4] * 5,
        }
    )
    r = search._rivals(rows)
    np.testing.assert_allclose(r.loc[0, "rival_adjacent_lead"], 0.70)
    assert r.loc[0, "rival_front_count"] == 1
    assert r.loc[3, "rival_adjacent_observed"] == 2
    assert len(search.proposals()) == len({x["id"] for x in search.proposals()}) == 288
