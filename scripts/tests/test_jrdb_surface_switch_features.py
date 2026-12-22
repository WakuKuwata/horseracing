import pandas as pd
import pytest

from scripts import jrdb_surface_switch_features as F


def history():
    return pd.DataFrame({
        "race_id": ["a", "b", "c", "d", "e", "f"],
        "horse_id": ["2020000001"] * 4 + ["2003000002"] * 2,
        "race_date": ["2022-01-01", "2022-01-08", "2022-01-15", "2022-01-22",
                      "2010-01-01", "2010-01-08"],
        "career_starts": [0, 1, 2, 3, 0, 1],
        "track_type": ["芝", "芝", "ダ", "芝", "ダ", "芝"],
        "distance": [1600, 1800, 1400, 1600, 1600, 1600],
    })


def test_first_surface_is_determined_before_clock_match():
    switches = F.first_switches(history().iloc[::-1])
    assert switches.race_id.tolist() == ["c"]
    assert switches.previous_race_id.tolist() == ["b"]
    assert switches.previous_distance.tolist() == [1800]
    clocks = history().loc[:2, F.KEYS].assign(clock_target=[-1.0, -3.0, 0.0],
                                              reference_last_day="2021-12-29")
    assert F.clock_pairs(switches, clocks)["difference"].tolist() == [3.0]
    assert F.clock_pairs(switches, clocks.loc[clocks.race_id.ne("b")]).empty


def test_year_cutoff_and_surface_shrinkage():
    rows = pd.DataFrame({
        "race_id": ["r1", "r1", "r2", "r2"],
        "horse_id": ["2020000001", "2020000002", "2020000003", "2020000004"],
        "race_date": ["2024-01-07"] * 4,
        F.SWITCH: [True, True, True, False],
        "sire": ["S", "S", "UNKNOWN", "S"], "track_type": ["ダ", "芝", "ダ", "ダ"],
    })
    pairs = pd.DataFrame({
        "horse_id": ["2017000001", "2017000002", "2017000003", "2017000004", "2020000001"],
        "race_date": ["2020-01-20"] * 4 + ["2024-01-07"],
        "sire": ["S", "T", "S", "T", "S"],
        "track_type": ["ダ", "ダ", "芝", "芝", "ダ"],
        "difference": [2.0, -2.0, -4.0, 4.0, 100.0],
        "prior_clock": 0.0, "career_starts": 1, "gap_days": 10, "distance_ratio": 0.0,
    })
    features, summary = F.feature_year(rows, pairs, "2024")
    assert summary["prior_complete_pairs"] == 4
    assert features.loc[:1, F.COUNT].tolist() == [1.0, 1.0]
    assert features.loc[:1, F.SCORE].tolist() == pytest.approx([2/21, -4/21])
    assert features.loc[2:, F.FEATURES].isna().all().all()
