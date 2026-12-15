import copy

import pytest

from horseracing_training.source_exclusive180.contract import (
    CONTRACT_SHA,
    VERSION,
    native_person_id,
    require_model_contract,
    validate_policy,
)


def policy():
    return {
        "source_contract_version": VERSION,
        "allowed_sources": ["jrdb", "jra_official"],
        "netkeiba_enabled": False,
        "jrdb_enabled": True,
        "near_post_source": "jra_official",
        "jrdb_interval_seconds": 5,
        "jra_official_interval_seconds": 10,
    }


def test_positive_policy_cannot_reenable_third_party_on_missing_or_invalid_configuration():
    good = policy()
    assert validate_policy(good) == good
    for key in good:
        changed = copy.deepcopy(good)
        changed.pop(key)
        with pytest.raises(ValueError):
            validate_policy(changed)
    for changed in (
        {**good, "netkeiba_enabled": True},
        {**good, "near_post_source": "netkeiba"},
        {**good, "allowed_sources": ["jrdb", "jra_official", "netkeiba"]},
    ):
        with pytest.raises(ValueError, match="SOURCE_POLICY_NOT_EXCLUSIVE"):
            validate_policy(changed)


def test_person_code_is_a_provider_namespace_and_not_a_guessed_jra_id():
    assert native_person_id("jockey", "00123") == "jrdb:jockey:00123"
    assert native_person_id("trainer", "00123") == "jrdb:trainer:00123"
    assert native_person_id("jockey", None) is None
    assert native_person_id("jockey", "00000") is None
    for value in (123, "nk:123", "001234", "five"):
        with pytest.raises(ValueError):
            native_person_id("jockey", value)


def test_legacy_saved_model_is_not_a_source_only_fallback():
    with pytest.raises(ValueError, match="MODEL_SOURCE_NOT_EXCLUSIVE"):
        require_model_contract({"version": "mev-ens15-jrdb-v5"})
    require_model_contract(
        {
            "source_contract_sha": CONTRACT_SHA,
            "source_contract_version": VERSION,
            "legacy_mapping_dependency": False,
        }
    )
