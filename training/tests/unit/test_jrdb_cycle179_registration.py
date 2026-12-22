import copy

import pytest

from horseracing_training.jrdb_feature_cycle179.records import ContractError
from horseracing_training.jrdb_feature_cycle179.registration import (
    DEFAULT_LIMITS,
    DEFAULT_PARAMS,
    ExperimentLedger,
    freeze_registration,
    validate_registration,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore


def definition():
    return {
        "schema_version": "179-v1",
        "mode": "historical_revised",
        "years": [2022, 2023, 2024, 2025, 2026],
        "ready_groups": ["M1"],
        "feature_groups": {"M1": ["jrdb179_stable_days"]},
        "params": DEFAULT_PARAMS,
        "limits": DEFAULT_LIMITS,
        "dataset_manifest_sha": "a" * 64,
        "dataset_path": "/data/manifest.json",
        "code_hashes": {"source": "b" * 64},
        "runtime": {"python": "3.12.13"},
        "created_at": "2026-11-11T00:00:00Z",
        "read_exposure": "previously_read",
        "seeds_screen": [1, 2, 3],
        "seeds_full": list(range(1, 16)),
    }


def test_registration_is_explicit_and_bounded(tmp_path):
    reg = definition()
    validate_registration(reg)
    bad = copy.deepcopy(reg)
    bad["params"]["num_threads"] = 2
    with pytest.raises(ContractError):
        validate_registration(bad)
    bad = {**reg, "password": "never-record"}
    with pytest.raises(ContractError):
        validate_registration(bad)
    store = ArtifactStore(tmp_path / "artifacts", owner_root=tmp_path)
    frozen = freeze_registration(reg, store, "registration.json")
    assert frozen["registration_sha"]
    assert freeze_registration(reg, store, "registration.json") == frozen


def test_event_chain_failure_resume_and_no_discard(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts", owner_root=tmp_path)
    ledger = ExperimentLedger(store, "batch")
    with pytest.raises(ContractError):
        ledger.append("RUNNING", "skipped-registration")
    ledger.append("REGISTERED", "frozen")
    ledger.append("RUNNING", "screen")
    ledger.append("FAILED", "interrupted")
    with pytest.raises(ContractError):
        ledger.append("RUNNING", "pretend-no-failure")
    ledger.append("RUNNING", "RESUME")
    assert len(ledger.events()) == 4
    assert ledger.state == "RUNNING"
    first = store.path("batch/events").glob("000001-*.json")
    next(first).write_text("{}")
    with pytest.raises(ContractError):
        ledger.events()
