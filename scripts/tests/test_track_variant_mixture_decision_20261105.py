"""Continuation and statistical support remain distinct and need a bound audit."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "track_variant_mixture_decision_test",
    ROOT / "scripts/roi_explore/track_variant_mixture_20261105/decision.py",
)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def score():
    return {"decision": {"continuation_points_pass": True, "accuracy_increment_supported": True,
                         "historical_roi_increment_supported": False,
                         "can_adopt": False, "eligible_for_verdict": False}}


def test_point_continuation_does_not_claim_joint_support_or_adoption():
    value = score()
    decision = M.evaluate(value, True)
    assert decision["continuation_allowed"] and not decision["joint_accuracy_roi_supported"]
    assert not decision["can_adopt"] and not decision["eligible_for_verdict"]
    assert "continuation_allowed" not in value["decision"]
    value["decision"]["historical_roi_increment_supported"] = True
    assert M.evaluate(value, True)["joint_accuracy_roi_supported"]


def test_independent_audit_is_required_for_both_verdicts():
    value = score()
    value["decision"]["historical_roi_increment_supported"] = True
    decision = M.evaluate(value, False)
    assert not decision["continuation_allowed"] and not decision["joint_accuracy_roi_supported"]


def files(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "AUDIT", tmp_path / "audit.json")
    out = tmp_path / "out"
    out.mkdir()
    (out / "protocol.json").write_text("{}")
    (out / "score-report.json").write_text(json.dumps(score()))
    audit = {"status": "PASS", "frozen": {"protocol_sha256": M.sha(out / "protocol.json"),
                                           "score_sha256": M.sha(out / "score-report.json")}}
    M.AUDIT.write_text(json.dumps(audit))
    monkeypatch.setattr(sys, "argv", ["decision.py", "--out", str(out)])
    return out, audit


def test_audit_must_bind_this_protocol_and_score(tmp_path, monkeypatch):
    out, audit = files(tmp_path, monkeypatch)
    audit["frozen"]["score_sha256"] = "different-score"
    M.AUDIT.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="bind the current"):
        M.main()
    assert not (out / "decision.json").exists()


def test_matching_audit_finalizes_once_and_keeps_evidence(tmp_path, monkeypatch):
    out, _ = files(tmp_path, monkeypatch)
    monkeypatch.setattr(M, "__file__", str(M.AUDIT))
    M.main()
    result = json.loads((out / "decision.json").read_text())
    assert result["continuation_allowed"] and len(result["evidence_sha256"]) == 3
    with pytest.raises(FileExistsError):
        M.main()


def test_failed_audit_cannot_finalize(tmp_path, monkeypatch):
    out, audit = files(tmp_path, monkeypatch)
    audit["status"] = "FAIL"
    M.AUDIT.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="must pass first"):
        M.main()
    assert not (out / "decision.json").exists()
