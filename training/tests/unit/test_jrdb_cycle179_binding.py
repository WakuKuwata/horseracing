from __future__ import annotations

import pandas as pd

from horseracing_training.jrdb_feature_cycle179.binding import bind_observations, semantic_validate


def inputs():
    base = pd.DataFrame(
        [
            {"race_id": "202605050201", "horse_id": "2020000001", "horse_number": 1},
            {"race_id": "202605050201", "horse_id": "2020000002", "horse_number": 2},
        ]
    )
    kyi = base.assign(member_sha256="a")
    ob = pd.DataFrame(
        [
            {
                "kind": "CHA",
                "race_id": "202605050201",
                "horse_number": 1,
                "selected_kyi_member_sha": "a",
                "validated_values": {"reps": 2},
            }
        ]
    )
    return base, kyi, ob


def test_canonical_binding_preserves_entire_base_field():
    base, kyi, ob = inputs()
    result = bind_observations(base, ob, kyi)
    assert len(result.frame) == 2
    assert len(result.observations) == 1
    assert result.observations.iloc[0].horse_id == "2020000001"
    assert (
        pd.isna(result.frame.iloc[1].observation_count) is False
        or result.frame.iloc[1].observation_count == 0
    )
    assert result.audit["bound"] == 1


def test_mismatched_id_cannot_use_number_or_name_as_proof():
    base, kyi, ob = inputs()
    ob["horse_id"] = "2020000099"
    result = bind_observations(base, ob, kyi)
    assert len(result.frame) == 2 and result.observations.empty
    assert result.audit["horse_id_mismatch"] == 1


def test_ambiguous_kyi_and_duplicate_rows_are_quarantined():
    base, kyi, ob = inputs()
    ob = ob.drop(columns="selected_kyi_member_sha")
    conflict = pd.concat([kyi, kyi.assign(member_sha256="b")])
    result = bind_observations(base, ob, conflict)
    assert result.observations.empty
    assert result.audit["ambiguous_kyi"] == 1


def test_semantic_gate_keeps_unknown_and_zero_separate():
    v, reasons = semantic_validate(
        "CYB",
        {"course_slope": "00", "course_wood": "", "quantity_grade": "X", "workout_index": " 51"},
    )
    assert v["course_slope"] == 0 and pd.isna(v["course_wood"])
    assert pd.isna(v["quantity_grade"]) and reasons["quantity_grade"] == "INVALID"
    assert v["workout_index"] == 51


def test_provider_integer_fields_reject_decimals_and_flags_reject_boolean():
    values, reasons = semantic_validate("CYB", {"workout_index": "51.5", "course_slope": True})
    assert pd.isna(values["workout_index"]) and reasons["workout_index"] == "INVALID"
    assert pd.isna(values["course_slope"]) and reasons["course_slope"] == "INVALID"


def test_fractional_number_and_wrong_race_keys_never_bind_to_existing_number():
    base, kyi, ob = inputs()
    ob["horse_number"] = 1.5
    result = bind_observations(base, ob, kyi)
    assert result.observations.empty and result.audit["missing_keys"] == 1
    ob["horse_number"] = 1
    ob["race_id"] = "not-a-race"
    assert bind_observations(base, ob, kyi).observations.empty
