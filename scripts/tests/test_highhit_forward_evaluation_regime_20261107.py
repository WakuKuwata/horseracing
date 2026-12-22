from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/"scripts/roi_explore/highhit_forward_evaluation_20261107/run.py"
RETRY = OLD.with_name("retry01.py")
SPEC = importlib.util.spec_from_file_location("forward_evaluation_regime_retry", RETRY)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
FIXTURE_SPEC = importlib.util.spec_from_file_location("forward_evaluation_regime_fixture", Path(__file__).with_name("test_highhit_forward_evaluation_20261107.py"))
fixture = importlib.util.module_from_spec(FIXTURE_SPEC)
FIXTURE_SPEC.loader.exec_module(fixture)
original_module = fixture.m


def good_audit(n=6):
    return {"regime": "preweight", "n_started": n, "n_weighed_before": 0,
            "weight_normalised": False, "diagnostic_only": False}


def prediction():
    return {"regime": good_audit(), "audit": good_audit(), "rows": [{} for _ in range(6)]}


def ast_evidence():
    old, retry = ast.parse(OLD.read_text()), ast.parse(RETRY.read_text())

    def dump(node):
        return ast.dump(node, include_attributes=False)

    old_functions = {node.name: node for node in old.body if isinstance(node, ast.FunctionDef)}
    new_functions = {node.name: node for node in retry.body if isinstance(node, ast.FunctionDef)}
    assert set(new_functions)-set(old_functions) == {"valid_preweight_regime"}
    unchanged = [name for name in old_functions if name != "verified_capture"]
    assert all(dump(old_functions[name]) == dump(new_functions[name]) for name in unchanged)

    class RestorePredicate(ast.NodeTransformer):
        changes = 0

        def visit_UnaryOp(self, node):
            if (isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Call)
                    and isinstance(node.operand.func, ast.Name) and node.operand.func.id == "valid_preweight_regime"):
                assert dump(node) == dump(ast.parse("not valid_preweight_regime(prediction)", mode="eval").body)
                self.changes += 1
                return ast.parse('prediction["regime"] != "preweight"', mode="eval").body
            return self.generic_visit(node)

    restored = copy.deepcopy(new_functions["verified_capture"])
    transformer = RestorePredicate()
    restored = transformer.visit(restored)
    assert transformer.changes == 1 and dump(restored) == dump(old_functions["verified_capture"])
    retry.body = [restored if isinstance(node, ast.FunctionDef) and node.name == "verified_capture" else node
                  for node in retry.body if not (isinstance(node, ast.FunctionDef) and node.name == "valid_preweight_regime")]
    assert dump(retry) == dump(old)
    return {"status": "PASS", "original_source_sha256": hashlib.sha256(OLD.read_bytes()).hexdigest(),
            "retry_source_sha256": hashlib.sha256(RETRY.read_bytes()).hexdigest(),
            "unchanged_functions": unchanged, "modified_function": "verified_capture",
            "predicate_changes": 1, "added_helper": "valid_preweight_regime",
            "complete_module_identical_after_predicate_normalization": True,
            "probability_price_receipt_clock_policy_settlement_and_gate_code_unchanged": True}


def test_only_regime_type_predicate_is_changed():
    proof = ast_evidence()
    assert proof["original_source_sha256"] == "b4174a5db84212aaf641495c9e58e6145f12262f2b20b89d89441e33638b8baa"


def test_strict_preweight_audit_mapping_is_valid():
    assert m.valid_preweight_regime(prediction())


@pytest.mark.parametrize("fault", ["string", "missing_key", "extra_key", "wrong_mode", "count", "bool_count",
                                  "weighed", "bool_weighed", "normalised", "integer_flag", "diagnostic", "audit_mismatch"])
def test_invalid_mapping_or_flags_are_rejected(fault):
    value = prediction()
    if fault == "string":
        value["regime"] = "preweight"
    elif fault == "missing_key":
        del value["regime"]["n_started"]
    elif fault == "extra_key":
        value["regime"]["unknown"] = 1
    elif fault == "wrong_mode":
        value["regime"]["regime"] = "serving"
    elif fault == "count":
        value["regime"]["n_started"] = 5
    elif fault == "bool_count":
        value["regime"]["n_started"] = True
    elif fault == "weighed":
        value["regime"]["n_weighed_before"] = 1
    elif fault == "bool_weighed":
        value["regime"]["n_weighed_before"] = False
    elif fault == "normalised":
        value["regime"]["weight_normalised"] = True
    elif fault == "integer_flag":
        value["regime"]["weight_normalised"] = 0
    elif fault == "diagnostic":
        value["regime"]["diagnostic_only"] = True
    else:
        value["audit"]["n_started"] = 5
    assert not m.valid_preweight_regime(value)


def capture_with_mapping(tmp_path, monkeypatch):
    monkeypatch.setattr(fixture, "m", m)
    registration, capture, protocol = fixture.make_capture(tmp_path, monkeypatch)
    rid = "202608050111"

    def load(name):
        return json.loads((capture/name).read_text())

    def write(name, value):
        (capture/name).write_text(json.dumps(value))

    value = load(f"prediction-{rid}.json")
    value["regime"] = good_audit(len(value["rows"]))
    value["audit"] = {**good_audit(len(value["rows"])), "original_native_audit_retained": True}
    write(f"prediction-{rid}.json", value)
    aggregate = load("predictions.json")
    aggregate["predictions"] = [value]
    write("predictions.json", aggregate)
    ready = load("ready.json")
    ready["prediction_file"]["sha256"] = m.base.sha(capture/"predictions.json")
    write("ready.json", ready)
    decision = load(f"decision-{rid}.json")
    decision["prediction_sha256"] = m.base.sha(capture/f"prediction-{rid}.json")
    write(f"decision-{rid}.json", decision)
    status = load(f"decision-status-{rid}.json")
    status["decision_durable_receipt"]["sha256"] = m.base.sha(capture/f"decision-{rid}.json")
    write(f"decision-status-{rid}.json", status)
    completion = load(f"admission-completion-{rid}.json")
    completion["status_durable_receipt"]["sha256"] = m.base.sha(capture/f"decision-status-{rid}.json")
    write(f"admission-completion-{rid}.json", completion)
    manifest = load("files-sha256.json")
    write("files-sha256.json", {name: m.base.sha(capture/name) for name in manifest})
    registration_body = json.loads(registration.read_text())
    registration_body["inputs_and_source_sha256"] = {name: m.base.sha(Path(name)) for name in registration_body["inputs_and_source_sha256"]}
    registration.write_text(json.dumps(registration_body))
    audit = json.loads(m.AUDIT.read_text())
    audit_protocol = tmp_path/audit["protocol_path"]
    audit_document = json.loads(audit_protocol.read_text())
    audit_document["inputs_and_source_sha256"] = {name: m.base.sha(Path(name)) for name in audit_document["inputs_and_source_sha256"]}
    audit_protocol.write_text(json.dumps(audit_document))
    audit["protocol_sha256"] = m.base.sha(audit_protocol)
    audit["capture_files_manifest_sha256"] = m.base.sha(capture/"files-sha256.json")
    m.AUDIT.write_text(json.dumps(audit))
    protocol["inputs_and_source_sha256"] = {name: m.base.sha(Path(name)) for name in protocol["inputs_and_source_sha256"]}
    protocol["inputs_and_source_sha256"][str(RETRY)] = m.base.sha(RETRY)
    return registration, capture, protocol


def test_full_saved_capture_guard_accepts_mapping_and_preserves_numeric_inputs(tmp_path, monkeypatch):
    registration, capture, protocol = capture_with_mapping(tmp_path, monkeypatch)
    frame, targets, _ = m.verified_capture(registration, capture, protocol)
    expected, _ = fixture.forecasts(False)
    columns = ["p_win", "p_top2", "p_top3", "p_place", "saved_win_odds", "saved_place_low", "saved_place_high"]
    assert frame[columns].equals(expected[columns])
    assert targets[0]["saved_post"] == fixture.moment(45).isoformat()
    assert m.select_bets(frame).equals(original_module.select_bets(frame))


def test_future_registration_and_bad_durable_times_remain_rejected(tmp_path, monkeypatch):
    registration, capture, protocol = capture_with_mapping(tmp_path, monkeypatch)
    body = json.loads(registration.read_text())
    body["registered_at_utc"] = fixture.moment(45).isoformat()
    registration.write_text(json.dumps(body))
    protocol["inputs_and_source_sha256"][str(registration)] = m.base.sha(registration)
    with pytest.raises(ValueError, match="registration_not_before_saved_post"):
        m.verified_capture(registration, capture, protocol)
