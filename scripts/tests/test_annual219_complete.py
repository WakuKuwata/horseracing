"""219 第 2 段 b: G3 を通った一覧の完成(scripts/rollover219/annual/complete.py)。合成の run・台帳・手順で確かめる。"""

from __future__ import annotations

import json

import pytest

from scripts import validation_ledger as L
from scripts.rollover219.annual import complete as K
from scripts.rollover219.annual import manifest as M
from scripts.tests.test_annual219_manifest import fake_run


def interval(point, low, high):
    return {"point": point, "ci95_low": low, "ci95_high": high}


@pytest.fixture
def world(tmp_path):
    run, activation, evidence = fake_run(tmp_path)
    pending_path, pending = M.build(run, year=2027, evidence=evidence, activation_path=activation)
    protocol = tmp_path / "g3-protocol.json"
    protocol.write_text(json.dumps({
        "kind": K.PROTOCOL_KIND, "manifest_annual_sha": pending["annual_sha"],
        "window": K.WINDOW, "stop_rule": K.STOP_RULE,
    }))
    ledger = tmp_path / "ledger.json"
    L.write({"schema": L.SCHEMA, "reservations": [], "entries": []}, ledger)
    L.register({
        "id": "219-g3", "recorded": "2026-12-28", "family": "native-win", "surfaces": ["flat"],
        "role": "diagnostic", "question": "2027 models clearly worse than 2026 on 11-09..12-27?",
        "periods": [{"from": "2026-11-09", "until": "2026-12-28"}], "comparisons": 1,
        "protocol": {"path": str(protocol), "sha": M.sha(protocol)}, "frozen_before_scoring": True,
        "result": None, "decision": None, "source": "specs/219", "approximate": False, "note": None,
    }, ledger)

    def result(**changes):
        body = {
            "kind": K.RESULT_KIND, "manifest_annual_sha": pending["annual_sha"], "window": K.WINDOW,
            "baseline": "2026", "candidate": "2027", "meeting_days": 16, "races": 498,
            "ledger_entry": "219-g3", "computed_at": "2026-12-28T15:00:00+09:00",
            "differences": {
                "winner_nll": interval(-0.002, -0.006, 0.002),
                "top2_bce": interval(-0.001, -0.002, 0.0),
                "top3_bce": interval(-0.001, -0.002, 0.0),
            },
        }
        body.update(changes)
        body.pop("result_sha", None)
        body["result_sha"] = M.digest(body)
        path = tmp_path / "g3-result.json"
        path.write_text(json.dumps(body))
        return path

    return pending_path, pending, result, ledger, protocol


def test_a_passing_g3_completes_a_new_manifest_and_leaves_the_pending_one(world):
    pending_path, pending, result, ledger, _ = world
    before = pending_path.read_bytes()
    out, doc = K.complete(pending_path, result(), ledger_path=ledger)
    assert pending_path.read_bytes() == before and out.name == "annual-2027.complete.json"
    checked, problems = K.check_complete(out)
    assert problems == [] and checked["status"] == "COMPLETE" and checked["g3"]["verdict"] == "PASS"
    assert checked["completes"]["annual_sha"] == pending["annual_sha"] != checked["annual_sha"]
    assert checked["models"] == pending["models"] and checked["code"] == pending["code"]
    with pytest.raises(K.NotComplete, match="ANNUAL_COMPLETE_EXISTS"):
        K.complete(pending_path, result(), ledger_path=ledger)


def test_clearly_worse_stops_whatever_the_result_says(world):
    pending_path, _, result, ledger, _ = world
    worse = {"winner_nll": interval(0.012, 0.004, 0.02), "top2_bce": interval(0, 0, 0), "top3_bce": interval(0, 0, 0)}
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_STOP"):
        K.complete(pending_path, result(differences=worse, verdict="PASS"), ledger_path=ledger)
    assert not pending_path.with_name("annual-2027.complete.json").exists()


@pytest.mark.parametrize("win", [interval(0.012, -0.001, 0.02), interval(0.009, 0.002, 0.015)])
def test_worse_but_not_clearly_completes(world, win):
    pending_path, _, result, ledger, _ = world
    differences = {"winner_nll": win, "top2_bce": interval(0, 0, 0), "top3_bce": interval(0, 0, 0)}
    K.complete(pending_path, result(differences=differences), ledger_path=ledger)


@pytest.mark.parametrize("change", [
    {"manifest_annual_sha": "0" * 64}, {"window": {"from": "2026-11-09", "through": "2026-12-20"}},
    {"races": 0}, {"candidate": "2026"}, {"differences": {"winner_nll": interval(0, 0, 0)}},
])
def test_a_result_for_something_else_is_refused(world, change):
    pending_path, _, result, ledger, _ = world
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_RESULT_INVALID"):
        K.complete(pending_path, result(**change), ledger_path=ledger)


def test_a_tampered_result_is_refused(world):
    pending_path, _, result, ledger, _ = world
    path = result()
    body = json.loads(path.read_text())
    body["races"] = 600
    path.write_text(json.dumps(body))
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_RESULT_INVALID"):
        K.complete(pending_path, path, ledger_path=ledger)


def test_the_g3_must_be_registered_before_it_is_scored(world):
    pending_path, _, result, ledger, protocol = world
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_NOT_IN_LEDGER"):
        K.complete(pending_path, result(ledger_entry="other"), ledger_path=ledger)
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_PROTOCOL_DIFFERS"):  # scored before it was recorded
        K.complete(pending_path, result(computed_at="2026-12-27T15:00:00+09:00"), ledger_path=ledger)
    protocol.write_text(protocol.read_text().replace("0.01", "0.02"))
    with pytest.raises(K.NotComplete, match="ANNUAL_G3_PROTOCOL_CHANGED"):
        K.complete(pending_path, result(), ledger_path=ledger)


def test_a_pending_manifest_whose_files_changed_cannot_be_completed(world, tmp_path):
    pending_path, _, result, ledger, _ = world
    (tmp_path / "run" / "C112" / "seed=2" / "model.txt").write_text("other")
    with pytest.raises(K.NotComplete, match="ANNUAL_MANIFEST_NOT_VALID"):
        K.complete(pending_path, result(), ledger_path=ledger)


def test_the_complete_check_catches_a_changed_g3_file(world):
    pending_path, _, result, ledger, _ = world
    path = result()
    out, _ = K.complete(pending_path, path, ledger_path=ledger)
    path.write_text(path.read_text() + " ")
    _, problems = K.check_complete(out)
    assert problems == [f"ANNUAL_REF_CHANGED:{M.rel(path)}"]
