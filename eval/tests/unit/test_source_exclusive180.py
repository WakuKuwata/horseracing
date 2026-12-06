import datetime as dt

import pytest

from horseracing_eval import source_exclusive180 as C


def policy():
    return {
        "source_contract_version": C.VERSION,
        "allowed_sources": ["jrdb", "jra_official"],
        "netkeiba_enabled": False,
        "jrdb_enabled": True,
        "near_post_source": "jra_official",
        "jrdb_interval_seconds": 5,
        "jra_official_interval_seconds": 10,
    }


def test_exclusive_marker_requires_all_positive_source_guards():
    assert C.source_only_mode({}) is False
    assert C.source_only_mode(policy()) is True
    for key in policy():
        wrong = policy()
        wrong.pop(key)
        with pytest.raises(ValueError):
            C.source_only_mode(wrong)


def test_unavailable_has_no_legacy_fallback_version():
    result = C.unavailable("SOURCE_MODEL_MISSING")
    assert result["effective_model_version"] is None
    assert result["legacy_fallback_allowed"] is False


def test_source_policy_pinned_json_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text('{"source_contract_version":"a","source_contract_version":"b"}')
    with pytest.raises(ValueError, match="DUPLICATE"):
        C.load_policy(path)


def test_missing_activation_never_selects_a_legacy_model():
    with pytest.raises(ValueError, match="ACTIVATION_INVALID"):
        C.validate_activation(
            {}, policy=policy(), quality={}, quality_file_sha="a" * 64, day=dt.date(2026, 11, 21)
        )


@pytest.mark.parametrize(("interval", "accepted"), [(5, True), (4.99, False)])
def test_official_interval_floor_is_five_seconds(interval, accepted):
    value = {**policy(), "jra_official_interval_seconds": interval}
    if accepted:
        assert C.source_only_mode(value) is True
    else:
        with pytest.raises(ValueError, match="SOURCE_INTERVAL_INVALID"):
            C.source_only_mode(value)
