"""190 cycle boundaries, without a real fit or production I/O."""

import json
from pathlib import Path

import pytest

from scripts.jrdb_race_probe190 import cycle as C


def seal(value, key):
    return {**value, key: C.identity_sha(value)}


def fixture(tmp_path, monkeypatch, *, selected="CL128"):
    manifest = tmp_path / "data-manifest.json"
    manifest.write_text("{}")
    reg = {
        "registration_sha": "reg",
        "dataset_manifest_path": str(manifest),
        "dataset_manifest_file_sha": C.runner.file_sha(manifest),
        "artifact_root": str(tmp_path / "training"),
    }
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            seal(
                {
                    "status": "PASS",
                    "registration_sha": "reg",
                    "dataset_manifest_file_sha": reg["dataset_manifest_file_sha"],
                },
                "review_sha",
            )
        )
    )
    monkeypatch.setattr(C.runner, "validate_registration", lambda _: reg)
    monkeypatch.setattr(C, "production_unchanged", lambda _: True)
    choice = {
        "status": "SELECTED" if selected else "NO_SELECTION",
        "selected_arm": selected,
    }
    monkeypatch.setattr(C.evaluate, "selection", lambda _: choice)
    monkeypatch.setattr(C.evaluate, "select_screen", lambda *_: choice)
    calls = []

    def train(path, stage, *, selection_path=None):
        calls.append((stage, selection_path))
        return {
            "stage_sha": stage,
            "jobs": 27 if stage == "screen" else 6 if stage == "confirm" else 15,
            "budget": {},
        }

    monkeypatch.setattr(C.runner, "run_stage", train)
    monkeypatch.setattr(
        C.evaluate,
        "evaluate_stage",
        lambda _, stage: {
            "report_sha": stage,
            "overall_conclusion": {
                "status": "NOT_SUPPORTED",
                "improvement_supported": False,
            },
        },
    )
    monkeypatch.setattr(
        C.runner,
        "budget",
        lambda *_: {
            "actual_starts": 27 if selected is None else 48,
            "charged_starts": 33 if selected is None else 54,
            "charged_worker_seconds": 5000,
            "failed_starts": 0,
        },
    )
    return reg, review, calls


def test_selected_new_screen_arm_trains_confirmation_and_final_in_new_ledger(
    tmp_path, monkeypatch
):
    reg, review, calls = fixture(tmp_path, monkeypatch)
    result = C.run(tmp_path / "registration.json", review)
    assert [stage for stage, _ in calls] == ["screen", "confirm", "final"]
    assert calls[0][1] is None
    assert calls[1][1] == calls[2][1] == Path(reg["artifact_root"]) / "selection.json"
    assert result["budget"]["actual_starts"] == 48 and not result["automatic_adoption"]
    assert (
        result["HTTP"]
        == result["database_connections"]
        == result["database_writes"]
        == 0
    )


def test_no_development_candidate_stops_without_confirm_or_final(tmp_path, monkeypatch):
    _, review, calls = fixture(tmp_path, monkeypatch, selected=None)
    result = C.run(tmp_path / "registration.json", review)
    assert [stage for stage, _ in calls] == ["screen"]
    assert result["overall_conclusion"]["reason"] == "NO_DEVELOPMENT_CANDIDATE"


def test_changed_independent_review_never_starts_model(tmp_path, monkeypatch):
    _, review, calls = fixture(tmp_path, monkeypatch)
    value = json.loads(review.read_bytes())
    value["registration_sha"] = "wrong"
    value.pop("review_sha")
    review.write_text(json.dumps(seal(value, "review_sha")))
    with pytest.raises(
        C.runner.ProbeRefused, match="INDEPENDENT_PREFIT_REVIEW_REQUIRED"
    ):
        C.run(tmp_path / "registration.json", review)
    assert calls == []


def test_production_snapshot_drift_stops_research_before_completion_receipt(
    tmp_path, monkeypatch
):
    reg, review, _ = fixture(tmp_path, monkeypatch)
    checks = iter([True, False])
    monkeypatch.setattr(C, "production_unchanged", lambda _: next(checks))
    with pytest.raises(C.runner.ProbeRefused, match="PRODUCTION_SNAPSHOT_CHANGED"):
        C.run(tmp_path / "registration.json", review)
    root = Path(reg["artifact_root"])
    assert not (root / "cycle-complete.json").exists()
    assert (
        json.loads((root / "cycle-failures/000001.json").read_bytes())[
            "automatic_retry"
        ]
        is False
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("actual_starts", 49),
        ("charged_starts", 55),
        ("charged_worker_seconds", 36001),
        ("failed_starts", 1),
    ],
)
def test_budget_or_failed_start_cannot_seal_completion(
    tmp_path, monkeypatch, field, value
):
    reg, review, _ = fixture(tmp_path, monkeypatch)
    good = {
        "actual_starts": 48,
        "charged_starts": 54,
        "charged_worker_seconds": 5000,
        "failed_starts": 0,
    }
    monkeypatch.setattr(C.runner, "budget", lambda *_: {**good, field: value})
    with pytest.raises(C.runner.ProbeRefused, match="CYCLE_BUDGET_INVALID"):
        C.run(tmp_path / "registration.json", review)
    assert not (Path(reg["artifact_root"]) / "cycle-complete.json").exists()
    failure = json.loads(
        (Path(reg["artifact_root"]) / "cycle-failures/000001.json").read_bytes()
    )
    assert failure["automatic_retry"] is False


def test_production_drift_before_start_never_allocates_any_fit(tmp_path, monkeypatch):
    reg, review, calls = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(C, "production_unchanged", lambda _: False)
    with pytest.raises(C.runner.ProbeRefused, match="PRODUCTION_SNAPSHOT_CHANGED"):
        C.run(tmp_path / "registration.json", review)
    assert calls == []
    assert not (Path(reg["artifact_root"]) / "cycle-launches").exists()
