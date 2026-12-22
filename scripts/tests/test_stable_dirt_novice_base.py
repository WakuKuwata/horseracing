import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_dirt_novice_base_study as study


def test_peer_statistics_exclude_own_record_and_enforce_availability_date():
    common = {
        "sire_line": "s",
        "damsire_line": "d",
        "trainer_id": "t",
        "jockey_id": "j",
        "venue_code": "01",
        "track_code": 2,
        "relative_idm_rank": 0.5,
        "form_surface_starts": 1,
        "distance": 1700,
        "age": 3,
        "field_size": 8,
        "finish_order": 1,
        "win": True,
        "top2": True,
        "top3": True,
    }
    logged = pd.DataFrame(
        [
            {**common, "race_date": "2024-01-01", "horse_id": "current"},
            {**common, "race_date": "2024-01-02", "horse_id": "peer"},
        ]
    )
    cards = pd.DataFrame(
        [
            {**common, "race_date": "2024-01-31", "horse_id": "current"},
            {**common, "race_date": "2024-02-01", "horse_id": "current"},
        ]
    )
    base = study._project(logged, cards)
    assert np.isclose(base.peer_sire_young_win.iloc[0], 0)
    assert base.peer_sire_young_win.iloc[1] > 0
    modified = logged.copy()
    modified.loc[0, ["win", "top2", "top3"]] = False
    changed = study._project(modified, cards)
    np.testing.assert_allclose(
        base.peer_sire_young_win, changed.peer_sire_young_win, atol=1e-14
    )
