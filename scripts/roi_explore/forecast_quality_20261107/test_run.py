import numpy as np
import pandas as pd
import pytest

from .run import exact_quote_subset, selection_outcomes, validate


def sample():
    return pd.DataFrame({
        "race_id": ["202601010101"]*4, "race_date": pd.to_datetime(["2026-01-01"]*4),
        "horse_id": ["d", "c", "b", "a"], "horse_number": [None, 3, 2, 1],
        "eligible": [True]*4, "complete_results": [True]*4,
        "y_win": [0, 0, 1, 0], "y_top2": [0, 0, 1, 1], "y_top3": [0, 1, 1, 1],
        **{f"{arm}_p_{head}": [probability]*4 for arm in ("control", "candidate")
           for head, probability in (("win", .25), ("top2", .5), ("top3", .75))},
    })


def test_ties_are_stable_after_shuffle_and_missing_horse_number_goes_last():
    frame = sample()
    validate(frame)
    first = selection_outcomes(frame, "control")
    second = selection_outcomes(frame.sample(frac=1, random_state=4), "control")
    pd.testing.assert_frame_equal(first, second)
    assert first.control_top1_horse_id.iloc[0] == "a"
    assert first.control_top1_win.iloc[0] == 0
    assert first.control_top1_top3.iloc[0] == 1
    assert first.control_top3_winner_capture.iloc[0] == 1


def test_each_arm_is_evaluated_on_its_own_top_selection():
    frame = sample()
    frame["candidate_p_win"] = [.1, .1, .7, .1]
    candidate = selection_outcomes(frame, "candidate")
    assert candidate.candidate_top1_horse_id.iloc[0] == "b"
    assert candidate.candidate_top1_win.iloc[0] == 1


@pytest.mark.parametrize("change", ["duplicate", "partial_field", "nan", "ordering"])
def test_invalid_or_incomplete_probabilities_fail_closed(change):
    frame = sample()
    if change == "duplicate":
        frame.loc[0, "horse_id"] = frame.loc[1, "horse_id"]
    elif change == "partial_field":
        frame = frame.iloc[:-1]
    elif change == "nan":
        frame.loc[0, "candidate_p_win"] = np.nan
    else:
        frame.loc[0, "candidate_p_top2"] = .1
    with pytest.raises(ValueError):
        validate(frame)


def test_quote_match_requires_complete_fields_not_just_intersection():
    frame = sample()
    keys = ["race_id", "horse_id", "horse_number", "race_date"]
    pd.testing.assert_frame_equal(exact_quote_subset(frame, frame[keys]), frame)
    with pytest.raises(AssertionError):
        exact_quote_subset(frame, frame[keys].iloc[:-1])
