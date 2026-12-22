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
    # Never the real LaunchAgents: production may run the resident scheduler.
    monkeypatch.setattr(X, "PLIST", tmp_path / "absent.plist")
    monkeypatch.setattr(X, "SERVER_PLIST", tmp_path / "absent-server.plist")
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
        # Never the real 10 o'clock release.
        "TEN_AM_RELEASE": root / "tenam/release.json", "RELEASE206_OUT": root,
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


def _phase1_patch(root, code, monkeypatch):
    """Phase 1 against the phase-0 tree: one more code edit, and a resident module to pin."""
    resident = root / "resident.py"
    resident.write_text("LOOP = 1\n")
    applied = code.read_text()
    (root / "code.orig").write_text(applied)
    code.write_text(applied + "MEMO = None\n")
    memo = sha(code)
    diff = subprocess.run(
        ["git", "diff", "--no-index", "code.orig", "code.py"], cwd=root, capture_output=True
    ).stdout.replace(b"a/code.orig", b"a/code.py")
    code.write_text(applied)
    (root / "code.orig").unlink()
    (root / "spec/phase1.patch").write_bytes(diff)
    (root / "spec/phase1-base.txt").write_text(f"{sha(code)}  code.py\n")
    (root / "spec/phase1-after.txt").write_text(f"{memo}  code.py\n")
    monkeypatch.setattr(X, "PHASE1", root / "spec/phase1.patch")
    monkeypatch.setattr(X, "PHASE1_BASE", root / "spec/phase1-base.txt")
    monkeypatch.setattr(X, "PHASE1_AFTER", root / "spec/phase1-after.txt")
    monkeypatch.setattr(X, "RESIDENT", resident)
    return memo, resident


def test_phase1_patches_repins_and_pins_the_resident_module(tree, monkeypatch):
    root, code, _ = tree
    X.apply(root / "out", today=MONDAY)
    memo, resident = _phase1_patch(root, code, monkeypatch)
    result = X.phase1(root / "phase1", today=MONDAY)
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    assert result["kind"] == "NATIVE_REFRESH206_PHASE1_V1"
    assert model["code_hashes"][str(code)] == memo == settings["code_hashes"][str(code)]
    assert settings["code_hashes"][str(resident)] == sha(resident)
    assert str(resident) not in model["code_hashes"]
    assert settings["inference_code_hashes"] == model["code_hashes"]


def test_phase1_is_refused_on_a_meeting_day_and_on_a_tree_without_phase0(tree, monkeypatch):
    root, code, snapshot = tree
    _phase1_patch(root, code, monkeypatch)
    with pytest.raises(ValueError, match="RELEASE206_NOT_PATCHED"):
        X.phase1(root / "early", today=MONDAY)
    X.apply(root / "out", today=MONDAY)
    with pytest.raises(ValueError, match="RELEASE206_MEETING_DAY"):
        X.phase1(root / "saturday", today=SATURDAY)


def test_phase1_rollback_reverses_only_phase1(tree, monkeypatch):
    root, code, _ = tree
    X.apply(root / "out", today=MONDAY)
    phase0 = {p: p.read_bytes() for p in (code, X.POLICY, X.MODEL, X.SETTINGS)}
    _phase1_patch(root, code, monkeypatch)
    X.phase1(root / "phase1", today=MONDAY)
    assert X.rollback(root / "phase1", today=MONDAY) == {"status": "ROLLED_BACK"}
    assert {p: p.read_bytes() for p in phase0} == phase0


def test_a_failed_phase1_restores_everything(tree, monkeypatch):
    root, code, _ = tree
    X.apply(root / "out", today=MONDAY)
    _phase1_patch(root, code, monkeypatch)
    snapshot = {p: p.read_bytes() for p in (code, X.POLICY, X.MODEL, X.SETTINGS)}
    monkeypatch.setattr(X, "_load_production", lambda model: (_ for _ in ()).throw(ValueError("BROKEN")))
    with pytest.raises(ValueError, match="BROKEN"):
        X.phase1(root / "phase1", today=MONDAY)
    assert all(p.read_bytes() == raw for p, raw in snapshot.items())
    assert not (root / "phase1/release.json").exists()


PER_MINUTE = {
    "Label": "jp.horseracing.jrdb-morning184",
    "ProgramArguments": ["/py", "-m", "scripts.jrdb_morning184.scheduler", "--settings", "/s.json", "--send"],
    "RunAtLoad": True,
    "StartInterval": 60,
    "EnvironmentVariables": {"OMP_NUM_THREADS": "1"},
    "WorkingDirectory": "/repo",
}


def test_resident_plist_keeps_everything_but_the_schedule():
    new = X.resident_plist(PER_MINUTE)
    assert new["ProgramArguments"] == [
        "/py", "-m", "scripts.native_refresh206.resident", "--settings", "/s.json", "--send",
    ]
    assert new["KeepAlive"] is True and new["ThrottleInterval"] == 30 and "StartInterval" not in new
    assert new["ExitTimeOut"] > 590
    assert {k: new[k] for k in ("RunAtLoad", "WorkingDirectory", "Label")} == {
        k: PER_MINUTE[k] for k in ("RunAtLoad", "WorkingDirectory", "Label")
    }
    env = new["EnvironmentVariables"]
    assert env["OMP_NUM_THREADS"] == "1" and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert not Path(env["PYTHONPYCACHEPREFIX"]).exists()
    with pytest.raises(ValueError, match="RELEASE206_PLIST_UNEXPECTED"):
        X.resident_plist(new)


@pytest.fixture
def launchd_tree(tree, monkeypatch):
    import plistlib

    root, code, _ = tree
    X.apply(root / "out", today=MONDAY)
    _phase1_patch(root, code, monkeypatch)
    X.phase1(root / "phase1", today=MONDAY)
    plist = root / "agent.plist"
    args = [*PER_MINUTE["ProgramArguments"]]
    args[4] = str(X.SETTINGS)
    plist.write_bytes(plistlib.dumps({**PER_MINUTE, "ProgramArguments": args}))
    monkeypatch.setattr(X, "PLIST", plist)
    calls = []

    def launchctl(*args):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1 if args[0] == "print" else 0, "", "")

    return root, plist, calls, launchctl


def test_launchd_switch_and_switch_back(launchd_tree):
    import plistlib

    root, plist, calls, launchctl = launchd_tree
    before = plist.read_bytes()
    X.launchd(root / "sw", mode="resident", today=MONDAY, launchctl=launchctl)
    assert plistlib.loads(plist.read_bytes())["KeepAlive"] is True
    assert [c[0] for c in calls] == ["bootout", "print", "bootstrap"]
    X.launchd(root / "back", mode="interval", source=root / "sw", today=MONDAY, launchctl=launchctl)
    assert plist.read_bytes() == before


def test_launchd_switch_needs_phase1_and_waits_for_the_tick(launchd_tree, monkeypatch):
    root, plist, calls, launchctl = launchd_tree
    before = plist.read_bytes()
    with pytest.raises(ValueError, match="RELEASE206_MEETING_DAY"):
        X.launchd(root / "sat", mode="resident", today=SATURDAY, launchctl=launchctl)
    X.RESIDENT.write_text("LOOP = 2\n")
    with pytest.raises(ValueError, match="RELEASE206_RESIDENT_NOT_PINNED"):
        X.launchd(root / "unpinned", mode="resident", today=MONDAY, launchctl=launchctl)
    X.RESIDENT.write_text("LOOP = 1\n")
    busy = iter([True, True, False])
    real_lock = X.C.lock

    def lock(path):
        if next(busy):
            raise X.C.AutomationNotReady("AUTOMATION_ALREADY_ACTIVE")
        return real_lock(path)

    monkeypatch.setattr(X.C, "lock", lock)
    pauses = []
    X.launchd(root / "sw", mode="resident", today=MONDAY, launchctl=launchctl, sleep=pauses.append)
    assert pauses == [2.0, 2.0] and plist.read_bytes() != before


def test_a_failed_bootstrap_puts_the_old_plist_back(launchd_tree):
    root, plist, calls, _ = launchd_tree
    before = plist.read_bytes()

    def launchctl(*args):
        calls.append(args)
        failed = args[0] == "print" or (
            args[0] == "bootstrap" and len([c for c in calls if c[0] == "bootstrap"]) == 1
        )
        return subprocess.CompletedProcess(args, 1 if failed else 0, "", "")

    with pytest.raises(ValueError, match="RELEASE206_LAUNCHD_BOOTSTRAP_FAILED"):
        X.launchd(root / "sw", mode="resident", today=MONDAY, launchctl=launchctl)
    assert plist.read_bytes() == before
    assert [c[0] for c in calls] == ["bootout", "print", "bootstrap"] * 2
    assert not (root / "sw/launchd.json").exists()


def test_a_failed_recovery_is_reported_as_such(launchd_tree):
    root, plist, calls, _ = launchd_tree

    def launchctl(*args):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1, "", "")

    with pytest.raises(ValueError, match="RELEASE206_LAUNCHD_RECOVERY_FAILED"):
        X.launchd(root / "sw", mode="resident", today=MONDAY, launchctl=launchctl)


def test_preconditions_are_judged_again_under_the_lock(launchd_tree, monkeypatch):
    root, plist, calls, launchctl = launchd_tree
    before = plist.read_bytes()
    real_lock = X.C.lock
    attempts = []

    def lock(path):
        attempts.append(1)
        if len(attempts) == 1:
            X.RESIDENT.write_text("LOOP = 2\n")  # changed while waiting
            raise X.C.AutomationNotReady("AUTOMATION_ALREADY_ACTIVE")
        return real_lock(path)

    monkeypatch.setattr(X.C, "lock", lock)
    with pytest.raises(ValueError, match="RELEASE206_RESIDENT_NOT_PINNED"):
        X.launchd(root / "sw", mode="resident", today=MONDAY, launchctl=launchctl, sleep=lambda s: None)
    assert plist.read_bytes() == before and calls == []


def test_a_plist_for_other_settings_is_refused(launchd_tree):
    import plistlib

    root, plist, calls, launchctl = launchd_tree
    plist.write_bytes(plistlib.dumps(PER_MINUTE))  # --settings /s.json
    with pytest.raises(ValueError, match="RELEASE206_PLIST_SETTINGS_DIFFER"):
        X.launchd(root / "sw", mode="resident", today=MONDAY, launchctl=launchctl)


def test_phase1_rollback_is_refused_while_the_resident_job_is_installed(launchd_tree):
    root, plist, calls, launchctl = launchd_tree
    X.launchd(root / "sw", mode="resident", today=MONDAY, launchctl=launchctl)
    with pytest.raises(ValueError, match="RELEASE206_RESIDENT_STILL_INSTALLED"):
        X.rollback(root / "phase1", today=MONDAY)
    X.launchd(root / "back", mode="interval", source=root / "sw", today=MONDAY, launchctl=launchctl)
    assert X.rollback(root / "phase1", today=MONDAY) == {"status": "ROLLED_BACK"}


def _phase1b_patch(root, monkeypatch):
    """Phase 1b patches a file of its own (the worker) and pins three modules with inference."""
    extra = {}
    for name in ("SERVER", "SPOOL_CLIENT", "RESIDENT"):
        path = root / f"{name.lower()}.py"
        path.write_text(f"{name} = 1\n")
        monkeypatch.setattr(X, name, path)
        extra[name] = path
    worker = root / "worker.py"
    worker.write_text("LAUNCH = None\n")
    before = sha(worker)
    (root / "worker.orig").write_text(worker.read_text())
    worker.write_text("LAUNCH = 'resident'\n")
    after = sha(worker)
    diff = subprocess.run(
        ["git", "diff", "--no-index", "worker.orig", "worker.py"], cwd=root, capture_output=True
    ).stdout.replace(b"a/worker.orig", b"a/worker.py")
    worker.write_text("LAUNCH = None\n")
    (root / "worker.orig").unlink()
    (root / "spec/phase1b.patch").write_bytes(diff)
    (root / "spec/phase1b-base.txt").write_text(f"{before}  worker.py\n")
    (root / "spec/phase1b-after.txt").write_text(f"{after}  worker.py\n")
    monkeypatch.setattr(X, "PHASE1B", root / "spec/phase1b.patch")
    monkeypatch.setattr(X, "PHASE1B_BASE", root / "spec/phase1b-base.txt")
    monkeypatch.setattr(X, "PHASE1B_AFTER", root / "spec/phase1b-after.txt")
    return worker, before, after, extra


def test_phase1b_needs_phase1_then_pins_the_server_modules_with_inference(tree, monkeypatch):
    root, code, _ = tree
    X.apply(root / "out", today=MONDAY)
    worker, before, after, extra = _phase1b_patch(root, monkeypatch)
    phase1 = root / "spec/phase1-now.txt"
    phase1.write_text(f"{'0' * 64}  code.py\n")
    monkeypatch.setattr(X, "PHASE1_AFTER", phase1)
    with pytest.raises(ValueError, match="RELEASE206_PHASE1_NOT_RELEASED"):
        X.phase1b(root / "early", today=MONDAY)
    phase1.write_text(f"{sha(code)}  code.py\n")  # phase 1 released (its file is as phase 1 left it)
    with pytest.raises(ValueError, match="RELEASE206_MEETING_DAY"):
        X.phase1b(root / "saturday", today=SATURDAY)
    pins_before = set(C.read(X.MODEL)["code_hashes"])
    result = X.phase1b(root / "phase1b", today=MONDAY)
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    assert result["kind"] == "NATIVE_REFRESH206_PHASE1B_V1" and sha(worker) == after
    for path in extra.values():
        assert model["code_hashes"][str(path)] == sha(path)
    assert settings["inference_code_hashes"] == model["code_hashes"]
    assert X.rollback(root / "phase1b", today=MONDAY) == {"status": "ROLLED_BACK"}
    assert sha(worker) == before
    assert set(C.read(X.MODEL)["code_hashes"]) == pins_before


def test_worker_environment_replays_the_wrapper_policy_on_the_start_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "POLICY", tmp_path / "p.json")
    monkeypatch.setattr(X, "MODEL", tmp_path / "m.json")
    seen = {}

    def run(args, **options):
        if args[0] == "ps":
            return subprocess.CompletedProcess(args, 0, (
                "/ops/python /repo/scripts/source_operations_172.py worker --policy x "
                "HORSERACING_SHARED_LIMITER=1 HOME=/u HORSERACING_SOURCE180_DATABASE_PROFILE=/db.env\n"
            ), "")
        seen.update(options["env"])
        return subprocess.CompletedProcess(args, 0, json.dumps({
            **{k: v for k, v in options["env"].items() if k.startswith("HORSERACING_")},
            "HORSERACING_JRA_MIN_INTERVAL_S": "5",
            "HORSERACING_SOURCE_POLICY_PATH": str(tmp_path / "p.json"),
        }) + "\n", "")

    environment = X.worker_environment(123, run=run)
    assert seen == {"HORSERACING_SHARED_LIMITER": "1", "HORSERACING_SOURCE180_DATABASE_PROFILE": "/db.env",
                    "PATH": "/usr/bin:/bin"}
    assert environment["HORSERACING_JRA_MIN_INTERVAL_S"] == "5" and "HOME" not in environment

    def not_worker(args, **options):
        return subprocess.CompletedProcess(args, 0, "/usr/bin/python other.py\n", "")

    with pytest.raises(ValueError, match="RELEASE206_NOT_THE_OPS_WORKER"):
        X.worker_environment(123, run=not_worker)


def test_server_install_and_remove(tree, monkeypatch):
    import plistlib

    root, code, _ = tree
    after = root / "spec/after-now.txt"
    after.write_text(f"{sha(code)}  code.py\n")
    monkeypatch.setattr(X, "PHASE1_AFTER", after)
    monkeypatch.setattr(X, "SERVER_PLIST", root / "server.plist")
    calls = []

    def launchctl(*args):
        calls.append(args[0])
        return subprocess.CompletedProcess(args, 1 if args[0] == "print" else 0, "", "")

    environment = {
        "HORSERACING_SOURCE180_DATABASE_PROFILE": "/db.env",
        "HORSERACING_SOURCE180_MODEL_CONFIG": str(X.MODEL),
        "HORSERACING_JRA_MIN_INTERVAL_S": "5",
    }
    X.server(root / "install", mode="install", launchctl=launchctl, environment=environment)
    plist = plistlib.loads((root / "server.plist").read_bytes())
    assert plist["ProgramArguments"][1:3] == ["-m", "scripts.native_refresh206.server"]
    assert plist["ProgramArguments"][4] == "/db.env" and plist["KeepAlive"] is True
    assert plist["EnvironmentVariables"]["HORSERACING_JRA_MIN_INTERVAL_S"] == "5"
    assert plist["EnvironmentVariables"]["OMP_NUM_THREADS"] == "1"
    with pytest.raises(ValueError, match="RELEASE206_SERVER_ALREADY_INSTALLED"):
        X.server(root / "again", mode="install", launchctl=launchctl, environment=environment)
    X.server(root / "remove", mode="remove", launchctl=launchctl)
    assert not (root / "server.plist").exists() and (root / "remove/server.plist.before").exists()
    assert calls == ["bootout", "bootstrap", "bootout", "print"]


def test_phase2_patches_repins_both_configs_and_rolls_back(tree, monkeypatch):
    root, code, _ = tree
    X.apply(root / "out", today=MONDAY)
    applied = sha(code)
    amended = _amend_patch(root, code, monkeypatch)
    for name in ("", "_BASE", "_AFTER"):
        monkeypatch.setattr(X, f"PHASE2{name}", getattr(X, f"AMEND{name}"))
    with pytest.raises(ValueError, match="RELEASE206_MEETING_DAY"):
        X.phase2(root / "saturday", today=SATURDAY)
    result = X.phase2(root / "phase2", today=MONDAY)
    model = C.sealed(C.read(X.MODEL), "activation_sha")
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    assert result["kind"] == "NATIVE_REFRESH206_PHASE2_V1" and sha(code) == amended
    assert model["code_hashes"][str(code)] == amended == settings["code_hashes"][str(code)]
    assert settings["inference_code_hashes"] == model["code_hashes"]
    assert X.check(today=MONDAY)["tree"] == "patched"  # phase 2's bytes supersede phase 0's
    assert X.rollback(root / "phase2", today=MONDAY) == {"status": "ROLLED_BACK"}
    assert sha(code) == applied and X.check(today=MONDAY)["tree"] == "patched"



NOON = dt.datetime(2026, 12, 7, 12, 0, tzinfo=X.JST)


def _ten_am_release(root, policy_sha):
    impl = root / "tenam_code.py"
    impl.write_text("TEN = 10\n")
    release = C.seal({
        "status": "ACTIVE", "first_day": "2026-11-28", "last_day": "2026-12-31",
        "source_policy": {"path": str(X.POLICY), "sha256": policy_sha},
        "implementation": {"path": str(impl), "sha256": sha(impl)},
        "purchase_rule": {"default_threshold": 1.2},
    }, "release_sha")
    C.write(X.TEN_AM_RELEASE, release)
    return release


def _phase0_then_ten_am(tree):
    root, _code, _snapshot = tree
    before_sha = sha(X.POLICY)
    X.apply(root / "out", today=MONDAY)
    return root, _ten_am_release(root, before_sha)


def test_ten_am_repin_moves_only_the_policy_pin_phase0_broke_and_rolls_back(tree):
    root, old = _phase0_then_ten_am(tree)
    raw = X.TEN_AM_RELEASE.read_bytes()
    assert X.check(today=MONDAY)["ten_am_policy_pin"] == "stale"
    record = X.ten_am(root / "t", mode="install", today=MONDAY, now=NOON)
    new = C.sealed(C.read(X.TEN_AM_RELEASE), "release_sha")
    assert new["source_policy"] == {"path": str(X.POLICY), "sha256": sha(X.POLICY)}
    moved = {"source_policy", "previous_release", "previous_implementation", "release_sha"}
    assert {k: v for k, v in new.items() if k not in moved} == {k: v for k, v in old.items() if k not in moved}
    archive = X.TEN_AM_RELEASE.parent / "revisions" / old["release_sha"]
    assert (archive / "release.json").read_bytes() == raw
    assert new["previous_release"]["sha256"] == sha(archive / "release.json")
    assert record["release_sha_before"] == old["release_sha"] != record["release_sha_after"]
    assert record["evidence"] == str(root / "out/release.json")
    assert X.check(today=MONDAY)["ten_am_policy_pin"] == "current"
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_OUTPUT_EXISTS|RELEASE206_TEN_AM_PIN_ALREADY_CURRENT"):
        X.ten_am(root / "t2", mode="install", today=MONDAY, now=NOON)
    # The policy is still at 5 s: restoring the old pin would break the job again.
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_TEN_AM_POLICY_NOT_RESTORED"):
        X.ten_am(root / "t", mode="remove", today=MONDAY, now=NOON)
    X.rollback(root / "out", today=MONDAY)
    assert X.check(today=MONDAY)["ten_am_policy_pin"] == "stale"
    assert X.ten_am(root / "t", mode="remove", today=MONDAY, now=NOON)["ten_am_pin"] == "current"
    assert X.TEN_AM_RELEASE.read_bytes() == raw


def test_ten_am_repin_is_refused_on_a_meeting_day_and_in_the_job_window(tree):
    root, _old = _phase0_then_ten_am(tree)
    raw = X.TEN_AM_RELEASE.read_bytes()
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        X.ten_am(root / "t1", mode="install", today=SATURDAY, now=NOON)
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_TEN_AM_JOB_WINDOW"):
        X.ten_am(root / "t2", mode="install", today=MONDAY, now=NOON.replace(hour=9, minute=57))
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_TEN_AM_NEVER_ON_A_MEETING_DAY"):
        X.main(["tenam", "--mode", "install", "--out", str(root / "t3"), "--allow-meeting-day"])
    assert X.TEN_AM_RELEASE.read_bytes() == raw and not (root / "t1").exists() and not (root / "t2").exists()


def test_ten_am_repin_refuses_a_policy_changed_beyond_the_interval(tree):
    root, _old = _phase0_then_ten_am(tree)
    raw = X.TEN_AM_RELEASE.read_bytes()
    policy = json.loads(X.POLICY.read_text())
    X.POLICY.write_text(json.dumps({**policy, "collection_paused": True}))
    settings = C.read(X.SETTINGS)
    C.write(X.SETTINGS, C.seal({**settings, "policy_file_sha": sha(X.POLICY)}, "settings_sha"))
    # Today's policy is no longer the one the phase-0 record left, so no record vouches for the pin.
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_TEN_AM_POLICY_NOT_FROM_206"):
        X.ten_am(root / "t", mode="install", today=MONDAY, now=NOON)
    assert X.TEN_AM_RELEASE.read_bytes() == raw and not (root / "t").exists()


def test_ten_am_repin_refuses_unproven_pins_unreleased_policy_and_changed_code(tree):
    root, _old = _phase0_then_ten_am(tree)
    stray = root / "stray"
    stray.mkdir()
    (stray / "policy.before.json").write_bytes(X.POLICY.read_bytes() + b" ")
    _ten_am_release(root, sha(stray / "policy.before.json"))
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_TEN_AM_POLICY_NOT_FROM_206"):
        X.ten_am(root / "t1", mode="install", today=MONDAY, now=NOON)
    release = _ten_am_release(root, sha(root / "out/policy.before.json"))
    Path(release["implementation"]["path"]).write_text("TEN = 11\n")
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_TEN_AM_CODE_CHANGED"):
        X.ten_am(root / "t2", mode="install", today=MONDAY, now=NOON)
    _ten_am_release(root, sha(root / "out/policy.before.json"))
    X.POLICY.write_text(X.POLICY.read_text() + " ")
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_POLICY_NOT_RELEASED"):
        X.ten_am(root / "t3", mode="install", today=MONDAY, now=NOON)


def test_an_interrupted_ten_am_repin_is_finished_by_a_rerun(tree, monkeypatch):
    root, _old = _phase0_then_ten_am(tree)
    write = X.C.write

    def crash_on_record(path, value, **kwargs):
        if Path(path).name == "release.json" and Path(path).parent == root / "t":
            raise KeyboardInterrupt
        return write(path, value, **kwargs)

    monkeypatch.setattr(X.C, "write", crash_on_record)
    with pytest.raises(KeyboardInterrupt):
        X.ten_am(root / "t", mode="install", today=MONDAY, now=NOON)
    assert X.check(today=MONDAY)["ten_am_policy_pin"] == "current" and not (root / "t/release.json").exists()
    monkeypatch.setattr(X.C, "write", write)
    record = X.ten_am(root / "t", mode="install", today=MONDAY, now=NOON)
    assert C.sealed(C.read(root / "t/release.json"), "release_sha")["after_file_sha"] == record["after_file_sha"]


def test_ten_am_remove_checks_the_backup_before_writing(tree):
    root, _old = _phase0_then_ten_am(tree)
    X.ten_am(root / "t", mode="install", today=MONDAY, now=NOON)
    X.rollback(root / "out", today=MONDAY)
    current = X.TEN_AM_RELEASE.read_bytes()
    backup = root / "t/ten-am-release.before.json"
    backup.chmod(0o600)
    backup.write_bytes(backup.read_bytes().replace(b"ACTIVE", b"PAUSED"))
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_TEN_AM_BACKUP_DIFFERS"):
        X.ten_am(root / "t", mode="remove", today=MONDAY, now=NOON)
    assert X.TEN_AM_RELEASE.read_bytes() == current


def test_the_phase0_expectation_follows_the_219_releases_that_changed_its_files():
    """219's extension rewrites two phase-0 files; without this every later release is refused."""
    phase0 = X._shas(X.AFTER_SHAS)
    extension = X._shas(X.ROOT / X.SUPERSEDING_LISTS[0])
    base = X._shas(X.ROOT / X.SUPERSEDING_LISTS[0].replace(".after-", ".base-"))
    changed = {p for p in set(phase0) & set(extension) if phase0[p] != extension[p]}
    # 219's own two; the rest are later 206 releases' files, listed unchanged by the patch: once 219
    # is applied no 206 list matches whole any more, so 219's list has to know their bytes.
    assert {p.name for p in changed if base.get(p) != extension[p]} == {"scheduler.py", "source_exclusive180.py"}
    if X._matches(X.ROOT / X.SUPERSEDING_LISTS[0].replace(".after-", ".base-")):
        assert {p for p, sha in X._phase0_after_now().items() if sha != phase0[p]} <= set(extension)
    # A subsequent release can keep the current version or replace these files again.
    now = X._phase0_after_now()
    applied = [
        X._shas(X.ROOT / name)
        for name in reversed(X.SUPERSEDING_LISTS)
        if (X.ROOT / name).is_file() and X._matches(X.ROOT / name)
    ]
    for path in changed:
        expected = next((listing[path] for listing in applied if path in listing), phase0[path])
        assert now[path] == expected
    assert set(now) == set(phase0)  # nothing of 219's own joins what may be re-pinned
