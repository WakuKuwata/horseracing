"""Feature 180 (T016): the autopilot's three optional policy keys pass the 172 wrapper's startup
validation when well formed, are rejected when not, and are absent from the committed file
(absent = the autopilot is stopped)."""

import json

import pytest
from scripts.source_operations_172 import AUTOPILOT_STAGES, CONFIG, load_policy

STAGES_OFF = {s: False for s in AUTOPILOT_STAGES}


def policy_file(tmp_path, **changes):
    value = json.loads(CONFIG.read_text())
    value.update(changes)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(value))
    return path


def test_the_committed_policy_has_no_autopilot_keys_yet():
    # the rollout writes them only after this reader is merged (research D12)
    policy = load_policy(CONFIG)
    assert not {"autopilot_enabled", "autopilot_mode", "autopilot_stages"} & set(policy)


def test_well_formed_keys_pass(tmp_path):
    path = policy_file(
        tmp_path, autopilot_enabled=False, autopilot_mode="record", autopilot_stages=STAGES_OFF
    )
    assert load_policy(path)["autopilot_mode"] == "record"


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"autopilot_enabled": "yes"}, "autopilot_enabled_not_boolean"),
        ({"autopilot_mode": "dry"}, "autopilot_mode_invalid"),
        ({"autopilot_stages": []}, "autopilot_stages_not_object"),
        ({"autopilot_stages": {**STAGES_OFF, "extra": True}}, "autopilot_stages_names_invalid"),
        (
            {"autopilot_stages": {k: v for k, v in STAGES_OFF.items() if k != "masters"}},
            "autopilot_stages_names_invalid",
        ),
        ({"autopilot_stages": {**STAGES_OFF, "entries": 1}}, "autopilot_stage_not_boolean"),
    ],
)
def test_malformed_keys_are_rejected(tmp_path, changes, code):
    with pytest.raises(ValueError, match=code):
        load_policy(policy_file(tmp_path, **changes))


def test_an_unknown_key_is_still_rejected(tmp_path):
    with pytest.raises(ValueError, match="policy_keys_invalid"):
        load_policy(policy_file(tmp_path, autopilot_unknown=True))
