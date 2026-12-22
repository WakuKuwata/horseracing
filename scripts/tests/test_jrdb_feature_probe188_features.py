"""Pure188 history transformations; no provider/database/fitting access."""

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_feature_probe188 import features as F


def data(days, *, values=None, distances=None, surfaces=None, exists=None):
    n = len(days)
    keys = pd.DataFrame(
        {
            "race_id": [f"2026050101{i + 1:02d}" for i in range(n)],
            "horse_id": ["2020000001"] * n,
            "horse_number": [1.0] * n,
            "race_date": days,
        }
    )
    base = keys.copy()
    base["distance"] = distances or [1600.0] * n
    base["track_type"] = surfaces or ["芝"] * n
    facts = keys.copy()
    values = values if values is not None else np.arange(n, dtype=float)
    for m in F.METRICS:
        facts[m] = values
    facts["source_exists"] = exists if exists is not None else [True] * n
    return base, facts


def test_schema_is_v14_c16_and_frozen_200m_definition():
    assert len(F.V_NUM) == 14 and len(F.C_NUM) == 16
    assert len(set(F.V_NUM + F.C_NUM)) == 30
    assert "<=200m inclusive" in F.DEFINITION["C_distance"]
    assert F.DEFINITION["maximum_source_age_days"] is None


def test_population_std_and_valid_counts_use_same_last_three_sources():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20", "2026-02-01"], values=[1.0, 3.0, 5.0, 9.0]
    )
    result, _ = F.build_additions(base, facts)
    assert result.iloc[0].isna().all()
    assert result.loc[3, F.V_NUM[0]] == pytest.approx(np.std([1, 3, 5], ddof=0))
    assert result.loc[3, F.V_NUM[7]] == 3
    assert result.loc[1, F.V_NUM[0]] != result.loc[1, F.V_NUM[0]]
    assert result.loc[1, F.V_NUM[7]] == 1


def test_direct_std_has_exact_zero_for_constant_window_after_an_outlier():
    matrix = np.array([[0.7] * 7, [0.1] * 7, [0.1] * 7, [0.1] * 7])
    std, count = F._window_std_counts(matrix)
    assert np.array_equal(std[-1], np.zeros(7))
    assert np.array_equal(count[-1], np.full(7, 3.0))
    assert std[1, 0] == pytest.approx(np.std([0.7, 0.1], ddof=0), abs=1e-15)


def test_missing_metrics_keep_sources_and_counts_zero_not_unknown_source():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20", "2026-02-01"], values=[7.0, np.nan, np.nan, 9.0]
    )
    result, _ = F.build_additions(base, facts)
    assert result.loc[3, F.V_NUM[7]] == 1
    assert pd.isna(result.loc[3, F.V_NUM[0]])
    assert pd.isna(result.loc[3, F.C_NUM[0]])
    assert result.loc[3, F.C_NUM[7]] == 7
    assert result.loc[3, F.C_NUM[-2]] == 3
    assert result.loc[3, F.C_NUM[-1]] == 12


def test_three_all_missing_sources_remove_older_valid_measurement():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20", "2026-02-01", "2026-02-10"],
        values=[7.0, np.nan, np.nan, np.nan, 9.0],
    )
    result, _ = F.build_additions(base, facts)
    assert result.loc[4, F.V_NUM[7]] == 0
    assert pd.isna(result.loc[4, F.V_NUM[0]])
    assert result.loc[4, list(F.C_NUM[:14])].isna().all()
    assert result.loc[4, F.C_NUM[-2]] == 3


def test_seven_day_lag_is_inclusive_and_six_days_is_excluded():
    base, facts = data(["2026-01-01", "2026-01-07", "2026-01-08"], values=[1.0, 2.0, 3.0])
    result, _ = F.build_additions(base, facts)
    assert result.loc[1].isna().all()
    assert result.loc[2, F.C_NUM[0]] == 1
    assert result.loc[2, F.C_NUM[-1]] == 7


def test_condition_distance_boundary_200_included_201_excluded():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20", "2026-02-01"],
        distances=[1400.0, 1800.0, 1801.0, 1600.0],
        values=[1.0, 2.0, 3.0, 4.0],
    )
    result, _ = F.build_additions(base, facts)
    assert result.loc[3, F.C_NUM[0]] == 2
    assert result.loc[3, F.C_NUM[7]] == 1.5
    assert result.loc[3, F.C_NUM[-2]] == 2
    assert result.loc[3, F.C_NUM[-1]] == 22


def test_surface_filter_is_exact_and_latest_other_surface_is_not_a_source():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20"],
        surfaces=["芝", "ダ", "芝"],
        values=[1.0, 2.0, 3.0],
    )
    result, _ = F.build_additions(base, facts)
    assert result.loc[2, F.C_NUM[0]] == 1
    assert result.loc[2, F.C_NUM[-2]] == 1


def test_condition_filter_precedes_the_last_three_source_window():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20", "2026-02-01", "2026-02-10"],
        distances=[1600.0, 2500.0, 2500.0, 2500.0, 1600.0],
        values=[1.0, 2.0, 3.0, 4.0, 5.0],
    )
    result, _ = F.build_additions(base, facts)
    assert result.loc[4, F.C_NUM[0]] == 1
    assert result.loc[4, F.C_NUM[-2]] == 1
    assert result.loc[4, F.V_NUM[7]] == 3


def test_other_horses_never_change_a_horses_history_features():
    base, facts = data(["2026-01-01", "2026-01-10", "2026-01-20"])
    expected, _ = F.build_additions(base, facts)
    other, other_facts = base.copy(), facts.copy()
    for frame in (other, other_facts):
        frame["horse_id"] = "2020000002"
        frame["horse_number"] = 2.0
    other_facts.loc[:, list(F.METRICS)] = 1000.0
    changed, _ = F.build_additions(
        pd.concat([base, other], ignore_index=True),
        pd.concat([facts, other_facts], ignore_index=True),
    )
    pd.testing.assert_frame_equal(changed.iloc[: len(base)], expected)


@pytest.mark.parametrize(
    "field,value",
    [
        ("distance", np.nan),
        ("distance", 0),
        ("distance", np.inf),
        ("track_type", None),
        ("track_type", "不明"),
        ("track_type", ""),
    ],
)
def test_unknown_current_conditions_never_match_unknown_sources(field, value):
    base, facts = data(["2026-01-01", "2026-01-10"])
    base.loc[:, field] = value
    result, _ = F.build_additions(base, facts)
    assert result[list(F.C_NUM)].isna().all().all()
    assert result.loc[1, F.V_NUM[7]] == 1


def test_unmatched_source_conditions_do_not_match_known_current():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20"],
        distances=[np.nan, 1600.0, 1600.0],
        surfaces=["芝", "不明", "芝"],
    )
    result, _ = F.build_additions(base, facts)
    assert result.loc[2, list(F.C_NUM)].isna().all()
    assert result.loc[2, F.V_NUM[7]] == 2


def test_missing_source_existence_never_creates_a_zero_measurement():
    base, facts = data(
        ["2026-01-01", "2026-01-10", "2026-01-20"],
        exists=[False, True, True],
        values=[100.0, 2.0, 3.0],
    )
    result, _ = F.build_additions(base, facts)
    assert result.loc[1].isna().all()
    assert result.loc[2, F.C_NUM[0]] == 2
    assert result.loc[2, F.V_NUM[7]] == 1


def test_future_source_mutation_cannot_change_earlier_features():
    base, facts = data(["2026-01-01", "2026-01-10", "2026-01-20", "2026-02-01"])
    expected, _ = F.build_additions(base, facts)
    facts.loc[3, list(F.METRICS)] = 1000
    base.loc[3, "distance"] = 10000
    changed, _ = F.build_additions(base, facts)
    pd.testing.assert_frame_equal(changed.iloc[:3], expected.iloc[:3])


def test_no_labels_or_current_race_group_are_needed_and_inputs_are_not_mutated():
    base, facts = data(["2026-01-01", "2026-01-10", "2026-01-20"])
    saved_base, saved_facts = base.copy(deep=True), facts.copy(deep=True)
    first, _ = F.build_additions(base, facts)
    base["won"] = [1, 0, 1]
    base["odds"] = [1.0, 200.0, 5.0]
    base["finish_order"] = [1.0, 18.0, 1.0]
    second, _ = F.build_additions(base, facts)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(base[list(saved_base)], saved_base)
    pd.testing.assert_frame_equal(facts, saved_facts)


def test_source_order_and_target_order_do_not_change_keyed_features():
    base, facts = data(["2026-01-01", "2026-01-10", "2026-01-20", "2026-02-01"])
    expected, _ = F.build_additions(base, facts)
    order = [3, 0, 2, 1]
    changed, _ = F.build_additions(
        base.iloc[order].reset_index(drop=True), facts.iloc[::-1].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(changed, expected.iloc[order].reset_index(drop=True))


def test_same_horse_same_day_is_refused_before_selecting_a_source():
    base, facts = data(["2026-01-01", "2026-01-01"])
    with pytest.raises(F.FeatureNotReady, match="KEYS_AMBIGUOUS"):
        F.build_additions(base, facts)


def test_infinite_metric_and_unbound_fact_keys_are_refused():
    base, facts = data(["2026-01-01", "2026-01-10"])
    facts.loc[0, F.METRICS[0]] = np.inf
    with pytest.raises(F.FeatureNotReady, match="METRIC_NONFINITE"):
        F.build_additions(base, facts)
    facts.loc[0, F.METRICS[0]] = 0
    facts.loc[0, "race_id"] = "202605010199"
    with pytest.raises(F.FeatureNotReady, match="CONDITION_KEYS_MISSING"):
        F.build_additions(base, facts)


def test_no_max_age_cap_and_no_metric_validity_filter_for_condition_sources():
    base, facts = data(["2020-01-01", "2026-01-01"], values=[0.5, 0.8])
    result, _ = F.build_additions(base, facts)
    assert result.loc[1, F.C_NUM[0]] == 0.5
    assert result.loc[1, F.C_NUM[-1]] > 365
