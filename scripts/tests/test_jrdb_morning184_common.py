"""Automation authorization/source pins use only synthetic files; no secrets or DB."""

import copy
from pathlib import Path

import pytest
from horseracing_eval import source_exclusive180 as N

from scripts.jrdb_morning184 import common as C


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)

    def put(name, value):
        path = tmp_path / name
        C.write(path, value)
        return path

    policy = put(
        "config/policy.json",
        {
            "schema_version": "172-v1",
            "collection_paused": False,
            "shared_limiter_enabled": True,
            "source_contract_version": N.VERSION,
            "allowed_sources": ["jrdb", "jra_official"],
            "netkeiba_enabled": False,
            "jrdb_enabled": True,
            "near_post_source": "jra_official",
            "jrdb_interval_seconds": 5,
            "jra_official_interval_seconds": 10,
        },
    )
    quality, promotion, calendar, anchor = [
        put(f"artifacts/{name}.json", value)
        for name, value in (
            ("quality", {"status": "PASS"}),
            ("promotion", {"status": "PROMOTED"}),
            ("calendar", {"status": "OFFICIAL_CALENDAR_VERIFIED", "source": "jra_official"}),
            ("anchor", {"test": "public-only"}),
        )
    ]
    program = tmp_path / "program.py"
    program.write_text("# frozen synthetic native source\n")
    inference = {str(program): C.file_sha(program)}
    config = {
        "status": "ACTIVE",
        "deployment_release": "source-adoption183",
        "source_contract_version": N.VERSION,
        "source_contract_sha": N.CONTRACT_SHA,
        "registration_sha": "registered",
        "quality_path": str(quality),
        "quality_file_sha": C.file_sha(quality),
        "jrdb112_adoption": {
            "promotion_path": str(promotion),
            "promotion_file_sha": C.file_sha(promotion),
        },
        "official_calendar_path": str(calendar),
        "official_calendar_file_sha": C.file_sha(calendar),
        "official_calendar": C.read(calendar),
        "code_hashes": inference,
    }
    config_path = put("config/model.json", C.seal(config, "activation_sha"))
    value = {
        "schema_version": C.VERSION,
        "authorization": C.AUTHORIZATION,
        "owner_root": str(tmp_path),
        "enabled": True,
        "artifact_root": str(tmp_path / "artifacts/jrdb-morning184/runs"),
        "model_config_path": str(config_path),
        "policy_path": str(policy),
        "policy_file_sha": C.file_sha(policy),
        "database_profile": str(tmp_path / "config/private.env"),
        "anchor_path": str(anchor),
        "anchor_file_sha": C.file_sha(anchor),
        "public_cas_root": str(tmp_path / "artifacts/public"),
        "capture_slots": ["07:30", "08:00", "08:30", "08:45"],
        "capture_deadline": "08:55",
        "prediction_offsets_minutes": [15, 5],
        "results_offsets_minutes": [15, 45],
        "code_hashes": {
            str(p.resolve()): C.file_sha(p) for p in Path(C.__file__).parent.glob("*.py")
        },
        "inference_code_hashes": inference,
        "model_registration_sha": "registered",
        "quality_file_sha": C.file_sha(quality),
        "promotion_file_sha": C.file_sha(promotion),
        "calendar_file_sha": C.file_sha(calendar),
    }
    path = put("config/settings.json", C.seal(value, "settings_sha"))
    return path, value, config, program


def test_authorized_controls_are_read_without_a_credential_profile(settings):
    path, value, config, _ = settings
    got, native, policy = C.load_settings(path)
    assert got["authorization"] == C.AUTHORIZATION
    assert native["registration_sha"] == config["registration_sha"]
    assert policy["netkeiba_enabled"] is False
    assert not Path(value["database_profile"]).exists()


@pytest.mark.parametrize(
    "field,new,reason",
    [
        ("authorization", "UNAPPROVED", "AUTOMATION_SETTINGS_NOT_AUTHORIZED"),
        ("model_registration_sha", "different-model", "AUTOMATION_MODEL_BINDING_CHANGED"),
        ("capture_deadline", "09:30", "AUTOMATION_SCHEDULE_CHANGED"),
        ("quality_file_sha", "0" * 64, "AUTOMATION_MODEL_BINDING_CHANGED"),
    ],
)
def test_setting_changes_cannot_switch_models_or_weaken_time_contract(settings, field, new, reason):
    path, value, _, _ = settings
    updated = copy.deepcopy(value)
    updated[field] = new
    C.write(path, C.seal(updated, "settings_sha"))
    with pytest.raises(C.AutomationNotReady, match=reason):
        C.load_settings(path)


def test_model_source_drift_and_missing_automation_pin_refuse_before_network(settings):
    path, value, _, program = settings
    original = program.read_bytes()
    program.write_text("changed source")
    with pytest.raises(C.AutomationNotReady, match="AUTOMATION_INFERENCE_SOURCE_CHANGED"):
        C.load_settings(path)
    program.write_bytes(original)
    value["code_hashes"].pop(str(Path(C.__file__).resolve()))
    C.write(path, C.seal(value, "settings_sha"))
    with pytest.raises(C.AutomationNotReady, match="AUTOMATION_SOURCE_PINS_MISSING"):
        C.load_settings(path)


def test_unsealed_setting_and_symlink_refuse(settings):
    path, value, _, _ = settings
    C.write(path, value)
    with pytest.raises(C.AutomationNotReady, match="AUTOMATION_SEAL_CHANGED"):
        C.load_settings(path)
    linked = path.parent / "linked.json"
    linked.symlink_to(path)
    with pytest.raises(C.AutomationNotReady, match="AUTOMATION_REGULAR_FILE_REQUIRED"):
        C.load_settings(linked)
