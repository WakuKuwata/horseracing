from __future__ import annotations

import pandas as pd

from horseracing_training.jrdb_feature_cycle179.features import GROUP_FEATURES, build_features


def base():
    return pd.DataFrame(
        [
            dict(
                race_id="202605050201",
                horse_id="2020000001",
                horse_number=1,
                race_date="2026-11-08",
                days_since_last=70,
            )
        ]
    )


def ob(kind, **values):
    return dict(
        kind=kind,
        race_id="202605050201",
        horse_id="2020000001",
        horse_number=1,
        race_date="2026-11-08",
        observation_id=kind,
        evidence_class="ORIGINAL_OBSERVED",
        observed_at="2026-11-07T11:00:00Z",
        ready_at="2026-11-07T11:01:00Z",
        validated_values=values,
    )


def test_t1_fixed_twelve_columns_and_no_clocks():
    observation = ob(
        "CHA",
        workout_date="2026-11-05",
        reps=2,
        furlongs=6,
        paired_age=3,
        course="01",
        work_kind="3",
        work_state="01",
        rider="1",
        paired_result="2",
        paired_kind="3",
        paired_class="A1",
        weekday="木",
        ten_raw=129,
        last_raw=120,
    )
    got = build_features(base(), pd.DataFrame([observation]), groups=("T1",)).frame
    assert len(GROUP_FEATURES["T1"]) == 12
    assert got.jrdb179_workout_days.iloc[0] == 3
    assert got.jrdb179_reps.iloc[0] == 2
    assert not any("raw" in name or "clock" in name for name in GROUP_FEATURES["T1"])
    assert got.jrdb179_work_kind.iloc[0] == "3"


def test_t2_indices_have_separate_component_audit_gate():
    observation = ob(
        "CYB",
        workout_index=55,
        finish_index=60,
        week_before_index=50,
        course_slope="00",
        course_wood="01",
        training_type="01",
        quantity_grade="A",
    )
    got = build_features(base(), pd.DataFrame([observation]), groups=("T2",)).frame
    assert pd.isna(got.jrdb179_workout_index.iloc[0])
    observation.update(component_audited=True, revision_verified=True)
    unaudited = build_features(base(), pd.DataFrame([observation]), groups=("T2",)).frame
    assert pd.isna(unaudited.jrdb179_workout_index.iloc[0])
    observation.update(index_component_audit_sha="a" * 64, index_revision_audit_sha="b" * 64)
    got = build_features(base(), pd.DataFrame([observation]), groups=("T2",)).frame
    assert got.jrdb179_workout_minus_week_before.iloc[0] == 5
    assert got.jrdb179_course_slope.iloc[0] == 0
    assert got.jrdb179_course_wood.iloc[0] == 1


def test_unintroduced_week_before_remains_nan():
    x = ob("CYB", workout_index=55, finish_index=60)
    x.update(
        component_audited=True,
        revision_verified=True,
        index_component_audit_sha="a" * 64,
        index_revision_audit_sha="b" * 64,
    )
    got = build_features(base(), pd.DataFrame([x]), groups=("T2",)).frame
    assert pd.isna(got.jrdb179_week_before_index.iloc[0])
    assert pd.isna(got.jrdb179_workout_minus_week_before.iloc[0])
