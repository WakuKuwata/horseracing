import numpy as np
import pandas as pd

from scripts.stable_obstacle2007 import stage2


def test_no_harm_needs_every_lower_bound_at_or_below_zero():
    ok = {m: {"ci95": [-0.01, 0.002]} for m in stage2.ta.METRICS}
    assert stage2._verdict(ok) == "NO_HARM"
    bad = {**ok, "top3_bce": {"ci95": [0.0001, 0.01]}}
    assert stage2._verdict(bad) == "HARM"


def test_frames_split_each_year_into_half_years():
    rows = pd.DataFrame({"race_date": ["2019-03-01", "2019-08-01", "2020-01-05"], "race_id": ["a", "b", "c"],
                         "horse_id": ["x", "y", "z"], "horse_number": [1, 1, 1]})
    values = {s: np.full((3, 3), 0.5) for s in stage2.STAGES}
    frames = stage2._frames({2019: (rows, values, values, True)}, "v7", "candidate")
    assert sorted(frames) == ["2019-01-01", "2019-07-01", "2020-01-01"]
    assert frames["2019-07-01"].race_id.tolist() == ["b"]


def test_the_two_years_are_the_recorded_halfyear_replay():
    assert stage2.YEARS == (2019, 2020) and stage2.STAGES[-1] == "v7"
