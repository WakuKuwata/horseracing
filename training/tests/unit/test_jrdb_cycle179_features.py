from __future__ import annotations

import pandas as pd
import pandas.testing as pdt

from horseracing_training.jrdb_feature_cycle179.features import build_features, make_morning_freeze


def base():
    return pd.DataFrame(
        [
            dict(
                race_id="202605050201",
                horse_id="2020000001",
                horse_number=1,
                race_date="2026-11-08",
                days_since_last=70,
            ),
            dict(
                race_id="202605050201",
                horse_id="2020000002",
                horse_number=2,
                race_date="2026-11-08",
                days_since_last=0,
            ),
        ]
    )


def ob():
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
        validated_values={"blinker_code": "1"},
    )


def test_future_late_and_same_day_history_do_not_change_features_and_missing_horses_remain():
    x = ob()
    got = build_features(base(), pd.DataFrame([x])).frame
    late = {
        **x,
        "observation_id": "late",
        "ready_at": "2026-11-08T01:00:00Z",
        "validated_values": {"blinker_code": "2"},
    }
    future = {**late, "race_id": "202605050202", "race_date": "2026-11-09"}
    more = build_features(base(), pd.DataFrame([x, late, future])).frame
    pdt.assert_frame_equal(got, more)
    assert len(got) == 2 and pd.isna(got.jrdb179_blinker_code.iloc[1])


def test_freeze_semantic_hash_is_stable_and_missing_observations_are_explicit():
    first = make_morning_freeze(
        base(), pd.DataFrame([ob()]), day="2026-11-08", completed_at="2026-11-08T00:01:00Z"
    )
    second = make_morning_freeze(
        base(), pd.DataFrame([ob()]), day="2026-11-08", completed_at="2026-11-08T00:02:00Z"
    )
    assert first.semantic_sha == second.semantic_sha
    assert first.audit["missing_horses"] == 1
    assert first.cutoff_at.isoformat() == "2026-11-08T00:00:00+00:00"


def test_forward_freeze_requires_recorded_on_time_start_and_revalidates_on_load(tmp_path):
    import json

    import pytest

    from horseracing_training.jrdb_feature_cycle179.features import (
        load_morning_freeze,
        save_morning_freeze,
    )
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    unrecorded = make_morning_freeze(
        base(), pd.DataFrame([ob()]), day="2026-11-08", completed_at="2026-11-08T00:01:00Z"
    )
    assert not unrecorded.eligible and unrecorded.audit["status"] == "UNRECORDED_START"
    early = make_morning_freeze(
        base(),
        pd.DataFrame([ob()]),
        day="2026-11-08",
        started_at="2026-11-07T23:59:00Z",
        completed_at="2026-11-08T00:01:00Z",
    )
    assert early.eligible
    late = make_morning_freeze(
        base(),
        pd.DataFrame([ob()]),
        day="2026-11-08",
        started_at="2026-11-08T00:01:00Z",
        completed_at="2026-11-08T00:02:00Z",
    )
    assert not late.eligible
    store = ArtifactStore(tmp_path.resolve())
    path = save_morning_freeze(early, store)
    assert load_morning_freeze(store, path).semantic_sha == early.semantic_sha
    manifest = store.read_json(path)
    manifest["eligible"] = False
    store.path(path).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="eligib"):
        load_morning_freeze(store, path)


def test_on_time_all_missing_sidecar_is_an_explicit_missing_input_not_absent_freeze():
    freeze = make_morning_freeze(
        base(),
        pd.DataFrame(),
        day="2026-11-08",
        started_at="2026-11-07T23:59:00Z",
        completed_at="2026-11-08T00:01:00Z",
    )
    assert freeze.eligible
    assert freeze.audit["status"] == "NO_OBSERVATION"
    assert freeze.frame.filter(like="jrdb179_").isna().all().all()


def test_freeze_validator_rejects_unregistered_clock_and_unknown_schema():
    import dataclasses

    import pytest

    from horseracing_training.jrdb_feature_cycle179.features import validate_morning_freeze

    freeze = make_morning_freeze(
        base(),
        pd.DataFrame([ob()]),
        day="2026-11-08",
        started_at="2026-11-07T23:59:00Z",
        completed_at="2026-11-08T00:01:00Z",
    )
    bad = freeze.frame.assign(jrdb179_ten_raw=125)
    with pytest.raises(ValueError, match="unregistered"):
        validate_morning_freeze(dataclasses.replace(freeze, frame=bad))
    with pytest.raises(ValueError, match="schema"):
        validate_morning_freeze(dataclasses.replace(freeze, schema_sha="0" * 64))


def test_history_truncation_and_same_day_mutation_leave_target_feature_values_unchanged():
    current = ob()
    current["layout_sha"] = "known-layout"
    current["validated_values"].update(facility_name="牧場A", transport_code="1")
    prior = {
        **ob(),
        "race_id": "202605040101",
        "race_date": "2026-08-30",
        "observation_id": "past",
        "layout_sha": "known-layout",
        "validated_values": {"facility_name": "牧場B", "transport_code": "1"},
        "observed_at": "2026-08-29T11:00:00Z",
        "ready_at": "2026-08-29T11:01:00Z",
    }
    target = build_features(base(), pd.DataFrame([prior, current])).frame
    same_day = {
        **prior,
        "race_id": "202605050202",
        "race_date": "2026-11-08",
        "observation_id": "same-day",
        "validated_values": {"facility_name": "別施設"},
    }
    future = {**same_day, "race_date": "2026-11-09", "observation_id": "future"}
    got = build_features(base(), pd.DataFrame([prior, current, same_day, future])).frame
    pdt.assert_frame_equal(target, got)


def test_additions_preserve_baseline_and_morning_freeze_contains_only_sidecar_columns():
    source = base().assign(baseline_form=[3.2, 7.8], post_time="2026-11-08T03:00:00Z")
    built = build_features(source, pd.DataFrame([ob()])).frame
    pdt.assert_frame_equal(built[source.columns], source)
    freeze = make_morning_freeze(
        source,
        pd.DataFrame([ob()]),
        day="2026-11-08",
        started_at="2026-11-07T23:59:00Z",
        completed_at="2026-11-08T00:01:00Z",
    )
    assert "baseline_form" not in freeze.frame and "post_time" not in freeze.frame
    pdt.assert_frame_equal(
        freeze.frame[["race_id", "horse_id", "horse_number", "race_date"]],
        source[["race_id", "horse_id", "horse_number", "race_date"]],
    )
