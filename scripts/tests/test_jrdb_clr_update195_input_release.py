"""Input-only release mutation scope; pure fixtures, no install/process/network/DB."""

import copy

import pytest
from scripts.jrdb_clr_update195 import input_release as R


def fixtures():
    pins = {f"/source/{i}.py": "a" * 64 for i in range(111)}
    pins["/live.py"] = "b" * 64
    old = R.seal(
        {
            "deployment_release": "source-adoption191",
            "code_hashes": pins,
            "model_version": "mev-ens15-native191-clr-v1",
            "weights": list(range(81)),
            "promotion": {"immutable": "hash"},
            "quality": {"immutable": "hash"},
            "activation_clock": "unchanged",
        },
        "activation_sha",
    )
    own = {f"/automation/{i}.py": "c" * 64 for i in range(83)}
    own["/live.py"] = "b" * 64
    settings = R.seal(
        {
            "code_hashes": own,
            "inference_code_hashes": pins,
            "model_config_path": "/same/config",
            "capture_slots": ["07:30", "08:00", "08:30", "08:45"],
            "prediction_offsets_minutes": [15, 5],
            "results_offsets_minutes": [15, 45],
        },
        "settings_sha",
    )
    return old, settings


def compose(old, settings):
    return R.compose(
        old,
        settings,
        live_path="/live.py",
        canonical_path="/canonical.py",
        live_sha="d" * 64,
        canonical_sha="e" * 64,
        trace={"schema": "generated input-only trace"},
    )


def test_only_live_pin_canonical_pin_trace_and_seals_change():
    old, settings = fixtures()
    before = copy.deepcopy((old, settings))
    new, automatic = compose(old, settings)
    assert (old, settings) == before
    assert len(new["code_hashes"]) == 113 and len(automatic["code_hashes"]) == 85
    assert (
        new["weights"] == list(range(81))
        and new["promotion"] == old["promotion"]
        and new["quality"] == old["quality"]
    )
    assert (
        automatic["capture_slots"] == settings["capture_slots"]
        and automatic["model_config_path"] == settings["model_config_path"]
    )
    assert (
        new["code_hashes"]["/live.py"] == "d" * 64
        and automatic["code_hashes"]["/live.py"] == "d" * 64
    )
    assert automatic["inference_code_hashes"] == new["code_hashes"]


@pytest.mark.parametrize(
    "field,value", [("weights", []), ("promotion", {}), ("model_version", "new")]
)
def test_model_or_promotion_change_is_rejected(field, value):
    old, settings = fixtures()
    new, automatic = compose(old, settings)
    new[field] = value
    new = R.seal(new, "activation_sha")
    with pytest.raises(ValueError, match="INPUT195_MODEL_OR_ADOPTION_CHANGED"):
        R.verify_invariants(
            old,
            settings,
            new,
            automatic,
            live_path="/live.py",
            canonical_path="/canonical.py",
        )


def test_clock_schedule_change_is_rejected():
    old, settings = fixtures()
    new, automatic = compose(old, settings)
    automatic["capture_slots"] = ["09:00"]
    automatic = R.seal(automatic, "settings_sha")
    with pytest.raises(ValueError, match="INPUT195_AUTOMATION_SCHEDULE_CHANGED"):
        R.verify_invariants(
            old,
            settings,
            new,
            automatic,
            live_path="/live.py",
            canonical_path="/canonical.py",
        )


def test_unapproved_extra_source_pin_is_rejected():
    old, settings = fixtures()
    new, automatic = compose(old, settings)
    new["code_hashes"]["/other.py"] = "f" * 64
    new = R.seal(new, "activation_sha")
    with pytest.raises(ValueError, match="INPUT195_INFERENCE_PIN_SCOPE_CHANGED"):
        R.verify_invariants(
            old,
            settings,
            new,
            automatic,
            live_path="/live.py",
            canonical_path="/canonical.py",
        )


def test_canonical_cannot_already_be_in_legacy_pins():
    old, settings = fixtures()
    old["code_hashes"]["/canonical.py"] = "e" * 64
    old = R.seal(old, "activation_sha")
    with pytest.raises(ValueError):
        compose(old, settings)


def test_changed_old_semantic_seal_is_rejected():
    old, settings = fixtures()
    old["weights"] = []
    with pytest.raises(ValueError, match="INPUT195_SEAL_CHANGED"):
        compose(old, settings)


def test_private_artifacts_are_exclusive_and_owner_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "BASE", tmp_path)
    p = R.private_json(tmp_path / "new/file.json", {"status": "generated"})
    assert p.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        R.private_json(p, {"overwritten": True})
    with pytest.raises(ValueError, match="INPUT195_OUTPUT_OUTSIDE_OWNER"):
        R.private_json(tmp_path.parent / "outside.json", {})


def test_missing_pin_or_changed_settings_inference_binding_rejected():
    old, settings = fixtures()
    settings["inference_code_hashes"] = {}
    settings = R.seal(settings, "settings_sha")
    with pytest.raises(ValueError, match="INPUT195_PIN_BASELINE_INVALID"):
        compose(old, settings)
