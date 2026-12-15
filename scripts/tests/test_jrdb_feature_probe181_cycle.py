"""Cycle orchestration is fake-only; no model, database or network is started."""

import json
from pathlib import Path

import pytest

from scripts.jrdb_feature_probe181 import cycle as C


def setup(tmp_path, monkeypatch, selected):
    root = tmp_path / "training"
    root.mkdir()
    policy, config, source = [tmp_path / n for n in ("policy", "config", "source")]
    for path in (policy, config, source):
        path.write_text("unchanged")
    reg = {"artifact_root": str(root), "registration_sha": "r" * 64,
           "production_snapshot": {"config_path": str(config), "config_file_sha": C.runner.file_sha(config),
                                   "policy_path": str(policy), "policy_file_sha": C.runner.file_sha(policy),
                                   "code_hashes": {str(source): C.runner.file_sha(source)}}}
    calls, budgets = [], []
    monkeypatch.setattr(C.runner, "validate_registration", lambda path: reg)
    def training(_path, stage, selection):
        calls.append(("train", stage))
        jobs = 27 if stage == "screen" else (6 if stage == "confirm" else 15) if selected else 0
        budgets.append(jobs)
        return {"stage_sha": stage, "jobs": jobs, "budget": {}}
    def scoring(_path, stage, selection):
        calls.append(("score", stage))
        out = Path(reg["artifact_root"]) / f"evaluation/{stage}"
        out.mkdir(parents=True)
        result = {"status": "SCORED", "selected_arm": selected, "report_sha": stage,
                  "overall_conclusion": {"improvement_supported": False, "automatic_adoption": False}}
        (out / "report.json").write_text(json.dumps(result))
        return result
    monkeypatch.setattr(C.runner, "run_stage", training)
    monkeypatch.setattr(C.evaluate, "evaluate_stage", scoring)
    monkeypatch.setattr(C.runner, "budget", lambda *a: {"actual_starts": sum(budgets), "charged_starts": sum(budgets) + 6,
                                                       "charged_worker_seconds": 120, "failed_starts": 0})
    return reg, calls


@pytest.mark.parametrize("selected,expected", [("P", 48), (None, 27)])
def test_fixed_order_and_no_selection_terminates_without_replacement(tmp_path, monkeypatch, selected, expected):
    reg, calls = setup(tmp_path, monkeypatch, selected)
    result = C.run(tmp_path / "registration.json")
    assert calls == [(kind, stage) for stage in ["screen", "confirm", "final"] for kind in ["train", "score"]]
    assert result["budget"]["actual_starts"] == expected
    assert result["production_snapshot_matches"]
    assert not result["automatic_adoption"]
    assert (Path(reg["artifact_root"]) / "cycle-complete.json").is_file()


def test_failure_retains_audit_and_never_runs_following_phases_or_prints_exception_text(tmp_path, monkeypatch, capsys):
    reg, calls = setup(tmp_path, monkeypatch, "P")
    def failed(*args):
        calls.append(("train", "screen"))
        raise ValueError("PRIVATE_MEMBER_TOKEN_123")
    monkeypatch.setattr(C.runner, "run_stage", failed)
    with pytest.raises(ValueError):
        C.run(tmp_path / "registration.json")
    assert calls == [("train", "screen")]
    failure = Path(reg["artifact_root"]) / "cycle-failure.json"
    assert json.loads(failure.read_text())["automatic_retry"] is False
    assert "PRIVATE_MEMBER" not in failure.read_text() + capsys.readouterr().out
    assert not (Path(reg["artifact_root"]) / "cycle-complete.json").exists()
