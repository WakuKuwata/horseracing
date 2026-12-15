"""192 cycle boundaries, without a real fit or production I/O."""

import json
from pathlib import Path

import pytest

from scripts.jrdb_clr_probe192 import cycle as C


def seal(value, key):
    return {**value, key: C.identity_sha(value)}


def fixture(tmp_path, monkeypatch):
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
    monkeypatch.setattr(C, "protected_research_unchanged", lambda _: True)
    calls = []

    def train(path, stage, *, selection_path=None):
        calls.append((stage, selection_path))
        return {
            "stage_sha": stage,
            "jobs": 27 if stage == "screen" else 18 if stage == "confirm" else 45,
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
            "actual_starts": 108,
            "actual_outer_starts": 90,
            "actual_inner_starts": 18,
            "charged_starts": 114,
            "charged_worker_seconds": 5000,
            "failed_starts": 0,
        },
    )
    return reg, review, calls


def test_all_three_fixed_arms_run_every_phase_with_nested_budget(tmp_path, monkeypatch):
    reg, review, calls = fixture(tmp_path, monkeypatch)
    result = C.run(tmp_path / "registration.json", review)
    assert [stage for stage, _ in calls] == ["screen", "confirm", "final"]
    assert calls[0][1] is None
    assert calls[1][1] is calls[2][1] is None
    assert result["budget"]["actual_starts"] == 108 and not result["automatic_adoption"]
    assert (
        result["HTTP"]
        == result["database_connections"]
        == result["database_writes"]
        == 0
    )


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
        ("actual_starts", 109),
        ("charged_starts", 115),
        ("charged_worker_seconds", 18001),
        ("failed_starts", 1),
    ],
)
def test_budget_or_failed_start_cannot_seal_completion(
    tmp_path, monkeypatch, field, value
):
    reg, review, _ = fixture(tmp_path, monkeypatch)
    good = {
        "actual_starts": 108,
        "actual_outer_starts": 90,
        "actual_inner_starts": 18,
        "charged_starts": 114,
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


def test_previous_research_guard_drift_refuses_before_any_model_or_launch(
    tmp_path, monkeypatch
):
    reg, review, calls = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(C, "protected_research_unchanged", lambda _: False)
    with pytest.raises(C.runner.ProbeRefused, match="PROTECTED_RESEARCH_CHANGED"):
        C.run(tmp_path / "registration.json", review)
    assert calls == [] and not (Path(reg["artifact_root"]) / "cycle-launches").exists()
