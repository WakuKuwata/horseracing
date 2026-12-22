import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_hurdle_course_clock_study as study


def test_course_par_excludes_current_and_recent_races():
    races = pd.DataFrame(
        {
            "race_date": ["2024-01-01", "2024-01-06", "2024-01-08"],
            "venue": [6, 6, 6],
            "distance": [3000, 3000, 3000],
            "rate": [56.0, 62.0, 52.0],
        }
    )
    pars, support = study._course_par(races)
    changed, _ = study._course_par(races.assign(rate=[56.0, 70.0, 61.0]))
    np.testing.assert_array_equal(pars, changed)
    np.testing.assert_allclose(pars, [np.nan, np.nan, 56.0])
    assert support[2] > 0


def test_past_clock_and_pace_cannot_change_prediction_features_before_seventh_day():
    clocks = pd.DataFrame(
        [
            ("2024-01-01", "first", "A", 6, 3000, 1, 203.0, 0.8, 0.9, 0.1),
            ("2024-01-01", "first", "C", 6, 3000, 1, 203.0, 0.9, 0.9, 0.0),
            ("2024-01-12", "second", "A", 6, 3000, 1, 200.0, 0.7, 0.9, 0.2),
            ("2024-01-12", "second", "B", 6, 3000, 2, 214.0, 0.5, 0.6, 0.1),
        ],
        columns=[
            "race_date",
            "race_id",
            "horse_id",
            "venue",
            "distance",
            "rank",
            "seconds",
            "early",
            "late",
            "passing_gain",
        ],
    )
    changed = clocks.copy()
    changed.loc[2, ["seconds", "early", "passing_gain"]] = [209.0, 0.6, 0.3]
    original, mutated = [study.ClockBook(frame) for frame in (clocks, changed)]
    cards = pd.DataFrame(
        {
            "horse_id": ["A", "A"],
            "race_date": ["2024-01-18", "2024-01-19"],
            "venue": [6, 6],
            "distance": [3000, 3000],
        }
    )
    pre, post = [book.project(cards) for book in (original, mutated)]
    np.testing.assert_array_equal(pre.loc[0], post.loc[0])
    assert pre.loc[1, "clock_par_level"] > post.loc[1, "clock_par_level"]
    assert pre.loc[1, "clock_pace_conversion"] != post.loc[1, "clock_pace_conversion"]
