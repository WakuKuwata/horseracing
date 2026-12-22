from __future__ import annotations

import pandas as pd

from horseracing_training.jrdb_feature_cycle179.features import (
    build_features,
    fit_facility_dictionary,
    transform_facility,
)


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


def ob(**values):
    return dict(
        kind="KYI",
        race_id="202605050201",
        horse_id="2020000001",
        horse_number=1,
        race_date="2026-11-08",
        observation_id="a",
        evidence_class="ORIGINAL_OBSERVED",
        observed_at="2026-11-07T11:00:00Z",
        ready_at="2026-11-07T11:01:00Z",
        validated_values=values,
    )


def test_entry_dates_and_provided_days_keep_different_meanings():
    x = ob(entry_date="2026-10-20", starts_since_entry=2, provided_stable_days=5, rest_reason="01")
    got = build_features(base(), pd.DataFrame([x]), groups=("M1",)).frame.iloc[0]
    assert got.jrdb179_stable_days == 19 and got.jrdb179_provided_stable_days == 5
    assert got.jrdb179_second_in_stable == 1 and got.jrdb179_stable_days_x_rest56 == 19


def test_blinker_blank_is_not_absence_or_first_wear():
    got = build_features(base(), pd.DataFrame([ob(blinker_code="")]), groups=("E1",)).frame.iloc[0]
    assert pd.isna(got.jrdb179_blinker_code) and pd.isna(got.jrdb179_blinker_first)
    got = build_features(base(), pd.DataFrame([ob(blinker_code="2")]), groups=("E1",)).frame.iloc[0]
    assert got.jrdb179_blinker_rewear == 1 and got.jrdb179_blinker_first == 0


def test_facility_dictionary_is_fit_on_train_only_and_normalizes_without_guessing():
    dictionary = fit_facility_dictionary(pd.Series([" 牧場 Ａ "] * 50 + ["牧場B"] * 2))
    got = transform_facility(pd.Series(["牧場 A", "牧場B", "未来牧場", None]), dictionary)
    assert got.iloc[0] == "牧場 A" and got.iloc[1] == "__RARE__"
    assert pd.isna(got.iloc[2]) and pd.isna(got.iloc[3])


def test_management_change_uses_previous_run_with_available_same_definition():
    current = ob(facility_name="牧場A", transport_code="1")
    current["layout_sha"] = "known-layout"
    prev = {
        **ob(facility_name="牧場B", transport_code="1"),
        "race_id": "202605040101",
        "race_date": "2026-08-30",
        "observation_id": "prior",
        "layout_sha": "known-layout",
        "observed_at": "2026-08-29T11:00:00Z",
        "ready_at": "2026-08-29T11:01:00Z",
    }
    got = build_features(base(), pd.DataFrame([current, prev]), groups=("M2",)).frame.iloc[0]
    assert got.jrdb179_facility_changed == 1 and got.jrdb179_transport_changed == 0
    assert got.jrdb179_facility_changed_x_rest56 == 1


def test_unavailable_immediate_previous_run_does_not_fall_back_to_older_known_run():
    current = ob(facility_name="牧場A", transport_code="1")
    current["layout_sha"] = "known-layout"
    prior = {
        **ob(facility_name="牧場B", transport_code="1"),
        "race_id": "202605040101",
        "race_date": "2026-08-30",
        "observation_id": "prior",
        "layout_sha": "known-layout",
        "ready_at": "2026-11-09T00:00:00Z",
    }
    older = {
        **prior,
        "race_id": "202605030101",
        "race_date": "2026-08-01",
        "observation_id": "older",
        "ready_at": "2026-08-01T00:00:00Z",
    }
    got = build_features(base(), pd.DataFrame([current, prior, older]), groups=("M2",)).frame.iloc[
        0
    ]
    assert pd.isna(got.jrdb179_facility_changed)


def test_changed_requires_definition_proof_and_actual_previous_run_date():
    current = ob(facility_name="牧場A", transport_code="1")
    prior = {
        **ob(facility_name="牧場B", transport_code="1"),
        "race_id": "202605040101",
        "race_date": "2026-08-30",
        "observation_id": "prior",
    }
    got = build_features(base(), pd.DataFrame([current, prior]), groups=("M2",)).frame.iloc[0]
    assert pd.isna(got.jrdb179_facility_changed)
    current["layout_sha"] = prior["layout_sha"] = "known-layout"
    prior["race_date"] = "2026-08-01"  # Actual preceding run is 70 days before, not 99.
    got = build_features(base(), pd.DataFrame([current, prior]), groups=("M2",)).frame.iloc[0]
    assert pd.isna(got.jrdb179_facility_changed)
