import numpy as np
import pandas as pd

from scripts import jrdb_maternal_clock_features as F


def target():
    return pd.DataFrame({
        "race_id": ["race"] * 3, "horse_id": ["focal", "older", "new"],
        "race_date": ["2024-01-01"] * 3, "career_starts": [2, 3, 0],
        "dam": ["A", "A", "B"], "sire": ["S", "S", "S"], "damsire": ["DS", "DS", "DS"],
    })


def source():
    return pd.DataFrame({
        "horse_id": ["focal", "sibling", "sibling", "other"], "dam": ["A", "A", "A", "C"],
        "sire": ["S"] * 4, "damsire": ["DS"] * 4, "clock_target": [80.0, -2.0, 0.0, -4.0],
    })


def test_each_sibling_votes_once_and_own_clocks_are_excluded():
    estimate = F.family_features(target(), source())
    assert estimate.loc[0, F.FEATURES[1]] == 1
    assert estimate.loc[0, F.FEATURES[0]] == (-1.0 + 2 * -4.0) / 3
    assert estimate.loc[1:, F.FEATURES].isna().all().all()
    revised = source()
    revised.loc[0, "clock_target"] = -80.0
    pd.testing.assert_frame_equal(estimate, F.family_features(target(), revised))


def test_missing_or_conflicting_mother_does_not_create_a_sibling():
    revised = source()
    revised.loc[2, "dam"] = "D"
    assert F.family_features(target(), revised)[F.FEATURES].isna().all().all()
    pd.testing.assert_frame_equal(
        F.family_features(target(), revised),
        F.family_features(target(), revised.iloc[:0]),
    )


def test_family_key_uses_recorded_birth_year():
    assert F.relative_key(" ＡＢＣ ", "2011") == "abc|2011"
    assert F.relative_key("ＡＢＣ", "0000") is None
    assert F.relative_key("ＡＢＣ", "") is None
