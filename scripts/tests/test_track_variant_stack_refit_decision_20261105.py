"""A finite research verdict requires an audit of this exact saved result."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/track_variant_stack_refit_20261105/decision.py"
spec = importlib.util.spec_from_file_location("vstack_decision_test", PATH)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def score():
    return {"decision": {"joint_accuracy_roi_supported_before_independent_audit": True,
                         "can_adopt": False, "eligible_for_verdict": False, "extension_fits": 0}}


def test_independent_support_and_all_real_optimizer_costs_are_separate():
    original = score()
    assert not M.evaluate(original, False)["joint_accuracy_roi_supported"]
    result = M.evaluate(original, True)
    assert result["joint_accuracy_roi_supported"] and not result["can_adopt"]
    assert result["total_numerical_coefficient_optimizations"] == 25+5+25+4
    assert result["new_booster_fits"] == result["new_isotonic_fits"] == result["extension_fits"] == 0
    assert "total_numerical_coefficient_optimizations" not in original["decision"]


def files(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "AUDIT", tmp_path / "audit.json")
    monkeypatch.setattr(M, "__file__", str(M.AUDIT))
    out = tmp_path / "out"
    out.mkdir()
    (out / "protocol.json").write_text("{}")
    (out / "score-report.json").write_text(json.dumps(score()))
    audit = {"status": "PASS", "frozen": {"protocol_sha256": M.sha(out / "protocol.json"),
                                           "score_sha256": M.sha(out / "score-report.json")}}
    monkeypatch.setattr(sys, "argv", ["decision.py", "--out", str(out)])
    return out, audit


@pytest.mark.parametrize("change", ["FAIL", "different_score", "different_protocol"])
def test_wrong_or_failed_audit_cannot_write_a_verdict(tmp_path, monkeypatch, change):
    out, audit = files(tmp_path, monkeypatch)
    if change == "FAIL":
        audit["status"] = "FAIL"
    else:
        audit["frozen"]["score_sha256" if change == "different_score" else "protocol_sha256"] = "other"
    M.AUDIT.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="bind this"):
        M.main()
    assert not (out / "decision.json").exists()


def test_matching_audit_finalizes_only_once(tmp_path, monkeypatch):
    out, audit = files(tmp_path, monkeypatch)
    M.AUDIT.write_text(json.dumps(audit))
    M.main()
    assert json.loads((out / "decision.json").read_text())["independent_validation_pass"]
    with pytest.raises(FileExistsError):
        M.main()
