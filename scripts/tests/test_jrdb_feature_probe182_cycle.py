"""Controller checks never launch a real fit or access business data."""

import json
from pathlib import Path

import pytest
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from scripts.jrdb_feature_probe182 import cycle as C


def sealed(value, key):
    return {**value, key: identity_sha(value)}


@pytest.fixture
def context(tmp_path, monkeypatch):
    config, policy, code, data = [tmp_path / n for n in ("config", "policy", "code", "manifest")]
    for path in (config, policy, code, data):
        path.write_text(path.name)
    reg = {"registration_sha": "r", "artifact_root": str(tmp_path / "training"),
           "dataset_manifest_path": str(data), "dataset_manifest_file_sha": C.runner.file_sha(data),
           "production_snapshot": {"config_path": str(config), "config_file_sha": C.runner.file_sha(config),
                                   "policy_path": str(policy), "policy_file_sha": C.runner.file_sha(policy),
                                   "code_hashes": {str(code): C.runner.file_sha(code)}}}
    review = tmp_path / "review.json"
    review.write_text(json.dumps(sealed({"status": "PASS", "registration_sha": "r", "dataset_manifest_file_sha": reg["dataset_manifest_file_sha"]}, "review_sha")))
    monkeypatch.setattr(C.runner, "validate_registration", lambda _: reg)
    counts = []
    budget = {"charged_starts": 42, "charged_worker_seconds": 1200, "failed_starts": 0}
    monkeypatch.setattr(C.runner, "budget", lambda *_: budget)

    def train(_path, stage):
        counts.append(stage)
        return {"stage_sha": stage, "jobs": 21 if stage == "historical" else 15, "budget": budget}

    def score(_path, stage):
        doc = {"report_sha": stage, "overall_conclusion": "NOT_SUPPORTED"}
        C.ArtifactStore(reg["artifact_root"]).write_json(f"evaluation/{stage}/report.json", doc)
        return doc

    monkeypatch.setattr(C.runner, "run_stage", train)
    monkeypatch.setattr(C.evaluate, "evaluate_stage", score)
    return reg, review, counts, budget


def test_all_36_are_completed_even_when_historical_does_not_improve(context):
    reg, review, counts, _budget = context
    value = C.run("unused", review)
    assert counts == ["historical", "final"]
    assert value["status"] == "RESEARCH_CYCLE_COMPLETE"
    assert value["overall_conclusion"] == "NOT_SUPPORTED"
    assert value["production_snapshot_matches"]
    assert value["automatic_adoption"] is False
    assert sum(x["jobs"] for x in value["phases"].values()) == 36
    with pytest.raises(ValueError, match="CYCLE_ALREADY_COMPLETE"):
        C.run("unused", review)


def test_bad_review_or_manifest_never_launches(context):
    reg, review, counts, _budget = context
    saved = review.read_text()
    value = json.loads(saved)
    value["status"] = "PASS_TAMPERED"
    review.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="INDEPENDENT_PREFIT_REVIEW_REQUIRED"):
        C.run("unused", review)
    review.write_text(saved)
    Path(reg["dataset_manifest_path"]).write_text("changed")
    with pytest.raises(ValueError, match="DATA_MANIFEST_CHANGED"):
        C.run("unused", review)
    assert counts == []


def test_fit_error_is_recorded_without_retry(context, monkeypatch):
    reg, review, counts, _budget = context

    def fail(_path, stage):
        counts.append(stage)
        raise ValueError("TEST_STOP")

    monkeypatch.setattr(C.runner, "run_stage", fail)
    with pytest.raises(ValueError, match="TEST_STOP"):
        C.run("unused", review)
    assert counts == ["historical"]
    proof = json.loads((Path(reg["artifact_root"]) / "cycle-failures/000001.json").read_text())
    assert proof["automatic_retry"] is False


def test_changed_production_or_failed_budget_prevents_complete(context):
    reg, review, _counts, budget = context
    budget["failed_starts"] = 1
    with pytest.raises(ValueError, match="CYCLE_BUDGET_INVALID"):
        C.run("unused", review)
    assert not (Path(reg["artifact_root"]) / "cycle-complete.json").exists()
