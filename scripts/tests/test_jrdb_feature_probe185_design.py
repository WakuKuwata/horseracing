"""Cohort preservation and development/confirmation separation for185."""

import copy

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_feature_probe185 import evaluate as E, features as F


def parent_frames():
    values = {
        "race_id": ["202101010101"] * 2,
        "horse_id": ["2019000001", "2019000002"],
        "horse_number": [1, 2],
        "race_date": pd.to_datetime(["2021-01-03"] * 2),
        "won": [1, 0],
        "finish_order": [1, 2],
        "result_status": ["finished"] * 2,
        "race_ok": [True] * 2,
        "field_size": [2] * 2,
    }
    values.update({f"unchanged_{n}": [n, n] for n in range(144 - len(values))})
    base = pd.DataFrame(values)
    past, workout = base.copy(), base.copy()
    for name in F.P_FEATURES:
        past[name] = [np.nan, 0.5]
    past["jrdb181_p_days_since_source_race"] = [np.nan, 7.0]
    past["jrdb181_p_eligible_source_count_max3"] = [0.0, 1.0]
    for name in F.T_FEATURES:
        workout[name] = [None, None]
    return past, workout


def test_combining_preserves_missing_horses_and_every_existing_cell():
    past, workout = parent_frames()
    result = F.combine(past, workout)
    assert len(result) == 2 and len(result.columns) == 172
    assert result[list(workout)].equals(workout)
    assert result[list(F.P_FEATURES)].equals(past[list(F.P_FEATURES)])


@pytest.mark.parametrize("change", ["reorder", "label", "lag", "count"])
def test_combining_cannot_hide_reordered_labels_or_future_sources(change):
    past, workout = parent_frames()
    if change == "reorder":
        past = past.iloc[::-1].reset_index(drop=True)
    elif change == "label":
        past.loc[0, "won"] = 0
    elif change == "lag":
        past.loc[1, "jrdb181_p_days_since_source_race"] = 6
    else:
        past.loc[1, "jrdb181_p_eligible_source_count_max3"] = 4
    with pytest.raises(ValueError):
        F.combine(past, workout)


def screen():
    def point(delta):
        return {
            "delta_nll": delta,
            "raw_quality_pass": True,
            "sufficient_population": True,
        }

    return {
        "arms": {
            arm: {
                "by_year": {str(y): point(-0.001) for y in (2021, 2022, 2023)},
                "pooled": point(-0.001),
            }
            for arm in ("P128", "PW128")
        }
    }


def test_development_tie_prefers_unweighted_and_can_choose_none():
    value = screen()
    assert E.choose_screen(value) == "P128"
    for arm in value["arms"].values():
        arm["pooled"]["delta_nll"] = 0
    assert E.choose_screen(value) is None


def test_better_nll_does_not_rescue_raw_quality_or_single_year_improvement():
    value = screen()
    value["arms"]["P128"]["pooled"]["delta_nll"] = -0.1
    value["arms"]["P128"]["by_year"]["2021"]["raw_quality_pass"] = False
    assert E.choose_screen(value) == "PW128"
    value["arms"]["PW128"]["by_year"]["2021"]["delta_nll"] = 1
    value["arms"]["PW128"]["by_year"]["2022"]["delta_nll"] = 1
    assert E.choose_screen(value) is None


def test_confirmation_years_cannot_enter_development_selection():
    value = screen()
    value["arms"]["P128"]["by_year"]["2024"] = copy.deepcopy(
        value["arms"]["P128"]["pooled"]
    )
    with pytest.raises(ValueError, match="SCREEN_YEARS"):
        E.choose_screen(value)


def phases():
    def outcome():
        return {
            "raw_quality_pass": True,
            "sufficient_population": True,
            "improvement_supported": True,
            "noninferiority_pass": True,
        }

    return tuple(
        {
            "arms": {
                "P128": {
                    "by_year": {str(y): outcome() for y in years},
                    "pooled": outcome(),
                }
            }
        }
        for years in ([2024, 2025], [2026])
    )


@pytest.mark.parametrize("phase", [0, 1])
def test_both_confirmation_and_final_must_pass(phase):
    values = phases()
    assert E.overall_conclusion(*values, "P128")["improvement_supported"]
    values[phase]["arms"]["P128"]["pooled"]["improvement_supported"] = False
    values[phase]["arms"]["P128"]["pooled"]["noninferiority_pass"] = False
    assert E.overall_conclusion(*values, "P128")["status"] == "NOT_SUPPORTED"


def test_each_year_raw_quality_required_without_posthoc_normalization():
    confirm, final = phases()
    confirm["arms"]["P128"]["by_year"]["2024"]["raw_quality_pass"] = False
    assert not E.overall_conclusion(confirm, final, "P128")["noninferiority_pass"]
    assert E.compare is E.old_eval.compare
