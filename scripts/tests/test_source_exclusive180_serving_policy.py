"""Spec 206: serving owns the JRA official floor (5 s); the training contract keeps the rest."""

import json
from pathlib import Path

import pytest

from scripts.source_exclusive180.serving_policy import validate_serving_policy

ROOT = Path(__file__).resolve().parents[2]


def policy(**change):
    value = json.loads((ROOT / "config/source-operations.json").read_text())
    return {**value, **change}


@pytest.mark.parametrize("interval", [5, 5.0, 7.5, 10, 60])
def test_jra_interval_from_five_seconds_is_accepted_unchanged(interval):
    value = policy(jra_official_interval_seconds=interval)
    assert validate_serving_policy(value) is value
    assert value["jra_official_interval_seconds"] == interval


@pytest.mark.parametrize("interval", [4.99, 0, -1, float("nan"), float("inf"), "5", None, True])
def test_jra_interval_below_five_or_not_a_number_is_refused(interval):
    with pytest.raises(ValueError, match="SOURCE_INTERVAL_INVALID"):
        validate_serving_policy(policy(jra_official_interval_seconds=interval))


def test_every_other_field_is_still_judged_by_the_training_contract():
    with pytest.raises(ValueError, match="SOURCE_POLICY_NOT_EXCLUSIVE"):
        validate_serving_policy(policy(jra_official_interval_seconds=5, netkeiba_enabled=True))
    with pytest.raises(ValueError, match="SOURCE_INTERVAL_INVALID"):
        validate_serving_policy(policy(jra_official_interval_seconds=5, jrdb_interval_seconds=4))
