from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179.availability import (
    eligible_observation,
    morning_cutoff,
    operational_available_at,
    select_observations,
)


def obs(**kw):
    return {
        "kind": "KYI",
        "race_id": "202605050201",
        "horse_id": "2020000001",
        "horse_number": 1,
        "observation_id": "a",
        "evidence_class": "ORIGINAL_OBSERVED",
        "observed_at": "2026-11-07T11:00:00Z",
        "ready_at": "2026-11-07T11:01:00Z",
        **kw,
    }


def test_cutoff_and_max_dependency_time():
    cutoff = morning_cutoff("2026-11-08")
    assert cutoff == dt.datetime(2026, 11, 8, tzinfo=dt.UTC)
    assert operational_available_at(obs()) == dt.datetime(2026, 11, 7, 11, 1, tzinfo=dt.UTC)
    assert not eligible_observation(obs(ready_at="2026-11-08T00:00:01Z"), cutoff).eligible


def test_publication_proof_does_not_replace_local_ready_time():
    x = obs(
        evidence_class="ORIGINAL_PUBLICATION_PROVEN",
        published_proven_at="2026-11-07T00:00:00Z",
        observed_at="2026-11-08T01:00:00Z",
        ready_at="2026-11-08T01:00:01Z",
    )
    assert not eligible_observation(x, morning_cutoff("2026-11-08")).eligible
    assert not eligible_observation(obs(ready_at=None), morning_cutoff("2026-11-08")).eligible


def test_historical_mode_is_explicit_and_never_promotes_evidence():
    x = obs(
        evidence_class="HISTORICAL_REVISED",
        observed_at="2026-11-10T00:00:00Z",
        ready_at="2026-11-10T01:00:00Z",
        assumed_available_at="2026-11-08T01:00:00Z",
    )
    assert not eligible_observation(x, morning_cutoff("2026-11-08")).eligible
    # Assumption after cutoff remains unusable even for the proxy.
    assert not eligible_observation(
        x, morning_cutoff("2026-11-08"), mode="historical_revised"
    ).eligible
    x["assumed_available_at"] = "2026-11-07T14:59:59Z"
    decision = eligible_observation(x, morning_cutoff("2026-11-08"), mode="historical_revised")
    assert decision.eligible and decision.proxy
    assert x["evidence_class"] == "HISTORICAL_REVISED"


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="timezone"):
        operational_available_at(obs(ready_at="2026-11-07T11:01:00"))


def test_late_revision_cannot_change_earlier_selection():
    early = obs(validated_values={"blinker_code": "1"})
    late = obs(
        observation_id="b", ready_at="2026-11-08T01:00:00Z", validated_values={"blinker_code": "2"}
    )
    result = select_observations(pd.DataFrame([early, late]), morning_cutoff("2026-11-08"))
    assert list(result.frame.observation_id) == ["a"]
    assert result.audit["ineligible"] == 1


def test_tied_different_versions_are_quarantined():
    result = select_observations(
        pd.DataFrame(
            [
                obs(validated_values={"blinker_code": "1"}),
                obs(observation_id="b", validated_values={"blinker_code": "2"}),
            ]
        ),
        morning_cutoff("2026-11-08"),
    )
    assert result.frame.empty
    assert result.audit["ambiguous_versions"] == 1
