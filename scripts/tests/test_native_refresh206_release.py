"""Spec 206 phase-0 release: all-or-nothing apply, rollback only over its own writes. No real config."""

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts.jrdb_morning184 import common as C
from scripts.native_refresh206 import release as X

MONDAY, SATURDAY = dt.date(2026, 12, 7), dt.date(2026, 12, 5)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "spec").mkdir(parents=True)
    (root / "config").mkdir()
    code = root / "code.py"
    code.write_text("INTERVAL_FLOOR = 10\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "code.py"], cwd=root, check=True)
    code.write_text("INTERVAL_FLOOR = 5\n")
    after = sha(code)
    serving = root / "serving_policy.py"
    serving.write_text("FLOOR = 5\n")
    subprocess.run(["git", "add", "-N", "serving_policy.py"], cwd=root, check=True)
    diff = subprocess.run(["git", "diff"], cwd=root, check=True, capture_output=True).stdout
    subprocess.run(["git", "rm", "-q", "--cached", "serving_policy.py"], cwd=root, check=True)
    serving.unlink()
    code.write_text("INTERVAL_FLOOR = 10\n")
    (root / "spec/phase0.patch").write_bytes(diff)
    (root / "spec/base.txt").write_text(f"{sha(code)}  code.py\n")
    (root / "spec/after.txt").write_text(
        f"{after}  code.py\n{hashlib.sha256(b'FLOOR = 5\n').hexdigest()}  serving_policy.py\n"
    )

    policy = root / "config/policy.json"
    policy.write_text('{\n  "jra_official_interval_seconds": 10,\n  "capture_only_dates": ["2026-12-05"]\n}\n')
    model = C.seal(
        {
            "code_hashes": {str(code): sha(code)},
            "official_calendar": {"venues_by_day": {"2026-12-05": ["06"]}},
            "entry_receipts": {"2026-12-05": {}},
            "quality_path": str(policy),
            "quality_file_sha": "unused",
        },
        "activation_sha",
    )
    model_path = C.write(root / "config/model.json", model)
    settings = C.seal(
        {
            "artifact_root": str(root / "runs"),
            "code_hashes": {str(code): sha(code)},
            "inference_code_hashes": model["code_hashes"],
            "policy_file_sha": sha(policy),
        },
        "settings_sha",
    )
    settings_path = C.write(root / "config/settings.json", settings)
    for name, value in {
        "ROOT": root, "PATCH": root / "spec/phase0.patch", "BASE_SHAS": root / "spec/base.txt",
        "AFTER_SHAS": root / "spec/after.txt", "POLICY": policy, "MODEL": model_path,
        "SETTINGS": settings_path, "MODEL_LOCK": root / "config/model.lock",
    }.items():
        monkeypatch.setattr(X, name, value)
    monkeypatch.setattr(X.contract, "load_policy", lambda p: json.loads(p.read_text()))
    monkeypatch.setattr(X.contract, "validate_activation", lambda *a, **k: None)
    monkeypatch.setattr(X.C, "load_settings", lambda p: C.sealed(C.read(p), "settings_sha"))
    monkeypatch.setattr(X, "_verify_fresh", lambda today: X.verify(today))
    monkeypatch.setattr(X, "_load_production", lambda model: None)
    monkeypatch.setattr(X, "_validate_serving", lambda policy: None)
    serving = root / "serving_policy.py"
    monkeypatch.setattr(X, "SERVING_POLICY", serving)
    snapshot = {p: p.read_bytes() for p in (code, policy, model_path, settings_path)}
    return root, code, snapshot


def test_apply_patches_repins_and_records(tree):
    root, code, snapshot = tree
    result = X.apply(root / "out", today=MONDAY)
    assert code.read_text() == "INTERVAL_FLOOR = 5\n"
    assert json.loads(X.POLICY.read_text())["jra_official_interval_seconds"] == 5
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    serving = root / "serving_policy.py"
    assert model["code_hashes"] == {str(code): sha(code), str(serving): sha(serving)}
    assert settings["code_hashes"] == {str(code): sha(code)}
    assert settings["inference_code_hashes"] == model["code_hashes"]
    assert settings["policy_file_sha"] == sha(X.POLICY)
    assert result["stale_pins"] == [] and result["tree"] == "base"
    assert X.check(today=MONDAY)["tree"] == "patched"


def test_meeting_day_is_refused_without_touching_anything(tree):
    root, _, snapshot = tree
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        X.apply(root / "out", today=SATURDAY)
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())


def test_failure_after_writes_restores_every_file_and_reverses_the_patch(tree, monkeypatch):
    root, _, snapshot = tree

    def broken(path):
        raise RuntimeError("load_settings failed")

    monkeypatch.setattr(X.C, "load_settings", broken)
    with pytest.raises(RuntimeError):
        X.apply(root / "out", today=MONDAY)
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())


def test_unrelated_pinned_change_is_refused(tree):
    root, _, snapshot = tree
    other = root / "other.py"
    other.write_text("x = 1\n")
    model = C.read(X.MODEL)
    model["code_hashes"][str(other)] = "0" * 64
    C.write(X.MODEL, C.seal(model, "activation_sha"))
    settings = C.read(X.SETTINGS)
    settings["inference_code_hashes"] = model["code_hashes"]
    C.write(X.SETTINGS, C.seal(settings, "settings_sha"))
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_UNRELATED_PINNED_CODE_CHANGED"):
        X.apply(root / "out", today=MONDAY)


def test_rollback_restores_bytes_and_refuses_after_a_later_registration(tree):
    root, _, snapshot = tree
    X.apply(root / "out", today=MONDAY)
    model = C.read(X.MODEL)
    model["entry_receipts"]["2026-12-12"] = {}
    later = C.write(X.MODEL, C.seal(model, "activation_sha")).read_bytes()
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "out", today=MONDAY)
    assert X.MODEL.read_bytes() == later


def test_rollback_returns_to_base_bytes(tree):
    root, _, snapshot = tree
    X.apply(root / "out", today=MONDAY)
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        X.rollback(root / "out", today=SATURDAY)
    assert X.rollback(root / "out", today=MONDAY) == {"status": "ROLLED_BACK"}
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())
    assert not (root / "serving_policy.py").exists()


def _day_state(root, settings_sha):
    path = root / "runs/2026-12-05/scheduler-state.json"
    events = {"prediction-r1-abc-90": {"kind": "prediction", "status": "COMPLETED"}}
    C.write(path, C.seal({"day": "2026-12-05", "settings_sha": settings_sha, "events": events}, "state_sha"))
    return path, events


def test_same_day_apply_moves_the_day_state_binding_and_keeps_events(tree):
    root, _, _ = tree
    old = C.read(X.SETTINGS)["settings_sha"]
    path, events = _day_state(root, old)
    result = X.apply(root / "out", today=SATURDAY, allow_meeting_day=True)
    state = C.sealed(C.read(path), "state_sha")
    assert state["settings_sha"] == C.read(X.SETTINGS)["settings_sha"] == result["settings_sha_after"] != old
    assert state["events"] == events
    assert (root / "out/day-state.before.json").is_file()
    assert X.rollback(root / "out", today=SATURDAY, allow_meeting_day=True) == {"status": "ROLLED_BACK"}
    assert C.sealed(C.read(path), "state_sha")["settings_sha"] == old


def test_same_day_failure_restores_the_day_state(tree, monkeypatch):
    root, _, snapshot = tree
    path, _ = _day_state(root, C.read(X.SETTINGS)["settings_sha"])
    before = path.read_bytes()
    monkeypatch.setattr(X, "_move_day_state", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        X.apply(root / "out", today=SATURDAY, allow_meeting_day=True)
    assert path.read_bytes() == before
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())


def test_same_day_apply_refuses_a_day_state_bound_elsewhere(tree):
    root, _, snapshot = tree
    _day_state(root, "f" * 64)
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_DAY_STATE_BINDING_DIFFERS"):
        X.apply(root / "out", today=SATURDAY, allow_meeting_day=True)
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())


def test_a_training_registration_that_no_longer_validates_undoes_the_release(tree, monkeypatch):
    # 2026-12-05: the patch changed a training source pinned by the registration; serving then
    # refused every race with TRAINING_REGISTRATION_NOT_VALID. The release must refuse instead.
    root, _, snapshot = tree

    def stale(model):
        raise ValueError("TRAINING_SOURCE_CHANGED")

    monkeypatch.setattr(X, "_load_production", stale)
    with pytest.raises(ValueError, match="TRAINING_SOURCE_CHANGED"):
        X.apply(root / "out", today=MONDAY)
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())


def test_a_failed_release_record_undoes_the_release(tree, monkeypatch):
    root, _, snapshot = tree
    real = C.write

    def write(path, value, **kwargs):
        if Path(path).name == "release.json":
            raise OSError("disk full")
        return real(path, value, **kwargs)

    monkeypatch.setattr(X.C, "write", write)
    with pytest.raises(OSError):
        X.apply(root / "out", today=MONDAY)
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())
    assert not (root / "serving_policy.py").exists()


def _amend_patch(root, code, monkeypatch):
    applied = code.read_text()
    (root / "code.orig").write_text(applied)
    code.write_text(applied + "# amended\n")
    amended = sha(code)
    diff = subprocess.run(
        ["git", "diff", "--no-index", "code.orig", "code.py"], cwd=root, capture_output=True
    ).stdout.replace(b"a/code.orig", b"a/code.py")
    code.write_text(applied)
    (root / "code.orig").unlink()
    (root / "spec/amend.patch").write_bytes(diff)
    (root / "spec/amend-base.txt").write_text(f"{sha(code)}  code.py\n")
    (root / "spec/amend-after.txt").write_text(f"{amended}  code.py\n")
    monkeypatch.setattr(X, "AMEND", root / "spec/amend.patch")
    monkeypatch.setattr(X, "AMEND_BASE", root / "spec/amend-base.txt")
    monkeypatch.setattr(X, "AMEND_AFTER", root / "spec/amend-after.txt")
    return amended


def test_amend_patches_a_released_tree_and_repins(tree, monkeypatch):
    root, code, _ = tree
    old = C.read(X.SETTINGS)["settings_sha"]
    path, events = _day_state(root, old)
    X.apply(root / "out", today=SATURDAY, allow_meeting_day=True)
    amended = _amend_patch(root, code, monkeypatch)
    result = X.amend(root / "amend", today=SATURDAY)
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    assert model["code_hashes"][str(code)] == amended == settings["code_hashes"][str(code)]
    assert settings["inference_code_hashes"] == model["code_hashes"]
    assert C.sealed(C.read(path), "state_sha")["settings_sha"] == settings["settings_sha"] == result["settings_sha_after"]
    assert C.sealed(C.read(path), "state_sha")["events"] == events


def test_a_failed_amend_restores_everything(tree, monkeypatch):
    root, code, _ = tree
    X.apply(root / "out", today=MONDAY)
    _amend_patch(root, code, monkeypatch)
    snapshot = {p: p.read_bytes() for p in (code, X.POLICY, X.MODEL, X.SETTINGS)}
    monkeypatch.setattr(X, "_load_production", lambda model: (_ for _ in ()).throw(ValueError("BROKEN")))
    with pytest.raises(ValueError, match="BROKEN"):
        X.amend(root / "amend", today=MONDAY)
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())
