"""Service orchestration is exercised with process fakes; never signal real services."""

import json
import os
from types import SimpleNamespace

import pytest

from scripts.source_exclusive180 import cutover as C


def records():
    return [
        {"pid": index, "component": component,
         "argv": ["/fake/python", str(C.ROOT / "scripts/source_operations_172.py"), component],
         "uid": os.getuid(), "started_at": "Mon Nov 16 01:00:00 2026",
         "environment": {"PATH": "/fake/bin", "DATABASE_URL": "private-fixture-value"}}
        for index, component in enumerate(("api", "ops-api", "worker"), 100)
    ]


def snapshot(path, source=None):
    path.write_text(json.dumps({"status": "PRIVATE_SERVICE_ENVIRONMENT_SNAPSHOT", "processes": source or records()}))
    path.chmod(0o600)
    return path


def test_snapshot_holds_private_environment_but_returns_only_safe_identifiers(tmp_path, monkeypatch):
    source = records()
    monkeypatch.setattr(C, "process_record", lambda pid: next(r for r in source if r["pid"] == pid))
    path = tmp_path / "private" / "processes.json"
    safe = C.save_processes([100, 101, 102], path)
    assert all(set(row) == {"pid", "component"} for row in safe)
    assert "private-fixture-value" not in json.dumps(safe)
    assert json.loads(path.read_text())["processes"] == source
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    with pytest.raises(FileExistsError):
        C.save_processes([100, 101, 102], path)


def test_wrong_service_set_is_refused_before_snapshot_write(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "process_record", lambda pid: records()[0])
    path = tmp_path / "bad.json"
    with pytest.raises(ValueError, match="EXACT_SERVICE_SET_REQUIRED"):
        C.save_processes([100, 101, 102], path)
    assert not path.exists()


def test_pid_component_change_refuses_all_signals(tmp_path, monkeypatch):
    path = tmp_path / "processes.json"
    snapshot(path)
    monkeypatch.setattr(C, "process_record", lambda pid: {"component": "other"})
    signals = []
    monkeypatch.setattr(C.os, "kill", lambda *args: signals.append(args))
    with pytest.raises(ValueError, match="SERVICE_PID_CHANGED"):
        C.stop_services(path)
    assert signals == []


def test_stop_orders_worker_first_and_confirms_exit_without_real_signals(tmp_path, monkeypatch):
    source = records()
    path = tmp_path / "processes.json"
    snapshot(path, source)
    monkeypatch.setattr(C, "process_record", lambda pid: next(r for r in source if r["pid"] == pid))
    signals = []

    def fake_signal(pid, signal):
        if not signal:
            raise ProcessLookupError
        signals.append((pid, signal))

    monkeypatch.setattr(C.os, "kill", fake_signal)
    stages = []
    monkeypatch.setattr(C, "snapshot_database", lambda profile, out: stages.append(out.name) or {"active_jobs": []})
    C.stop_services(path)
    assert signals[0] == (102, C.signal.SIGTERM)
    assert {pid for pid, _ in signals} == {100, 101, 102}
    assert [pid for pid, _ in signals] == [102, 101, 100]
    assert stages == ["before-stop.json", "after-worker-stop.json", "after-all-stop.json"]


@pytest.mark.parametrize("native", [True, False])
def test_restart_uses_explicit_policy_and_private_logs_with_fake_processes(tmp_path, monkeypatch, native):
    source = records()
    path = tmp_path / "processes.json"
    snapshot(path, source)
    calls = []

    def fake_start(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(pid=300 + len(calls))

    monkeypatch.setattr(C.subprocess, "Popen", fake_start)
    monkeypatch.setenv("HORSERACING_SOURCE_CONTRACT", "inherited-mode")
    monkeypatch.setenv("HORSERACING_SOURCE_POLICY_PATH", "/injected/policy.json")
    monkeypatch.setenv("UNSAVED_VALUE", "caller-must-not-be-inherited")
    out = tmp_path / "restart"
    result = C.start_services(path, out, native=native)
    assert len(result) == 3
    for argv, options in calls:
        assert argv[1] == str(C.ROOT / "scripts/source_operations_172.py")
        assert argv[argv.index("--policy") + 1] == str(C.ROOT / "config/source-operations.json")
        assert options["cwd"] == C.ROOT and options["start_new_session"] is True
        assert options["env"]["DATABASE_URL"] == "private-fixture-value"
        assert (options["env"].get("HORSERACING_SOURCE_CONTRACT") == "jrdb-jra-native180-v1") is native
        assert "UNSAVED_VALUE" not in options["env"]
        if native:
            assert options["env"]["HORSERACING_SOURCE_POLICY_PATH"] == str(C.ROOT / "config/source-operations.json")
        else:
            assert options["env"] == source[0]["environment"]
    assert "private-fixture-value" not in json.dumps(result)
    assert all((out / (r["component"] + ".log")).stat().st_mode & 0o777 == 0o600 for r in source)
    assert json.loads((out / "launch.json").read_text())["processes"] == result


@pytest.mark.parametrize("change", ["permissions", "hardlink", "duplicate", "wrong_script", "old_schema"])
def test_unsafe_snapshot_refused_before_launch(tmp_path, monkeypatch, change):
    path = snapshot(tmp_path / "processes.json")
    if change == "permissions":
        path.chmod(0o644)
    elif change == "hardlink":
        os.link(path, tmp_path / "alias.json")
    else:
        value = json.loads(path.read_text())
        if change == "duplicate":
            value["processes"][1] = value["processes"][0]
        elif change == "wrong_script":
            value["processes"][0]["argv"][1] = "/unrelated/source_operations_172.py"
        else:
            value["processes"][0].pop("started_at")
        path.write_text(json.dumps(value))
    calls = []
    monkeypatch.setattr(C.subprocess, "Popen", lambda *a, **k: calls.append(1))
    with pytest.raises(ValueError):
        C.start_services(path, tmp_path / "out", native=True)
    assert calls == []


@pytest.mark.parametrize("changed", ["argv", "uid", "started_at"])
def test_reused_pid_identity_refused_before_db_or_signal(tmp_path, monkeypatch, changed):
    path = snapshot(tmp_path / "processes.json")
    current = records()[0]
    current[changed] = {"argv": ["changed"], "uid": -1, "started_at": "new process"}[changed]
    monkeypatch.setattr(C, "process_record", lambda pid: current)
    monkeypatch.setattr(C, "snapshot_database", lambda *a: pytest.fail("no DB before identity check"))
    monkeypatch.setattr(C.os, "kill", lambda *a: pytest.fail("no signal on identity mismatch"))
    with pytest.raises(ValueError, match="SERVICE_PID_CHANGED"):
        C.stop_services(path)


@pytest.mark.parametrize("busy_at", [0, 1, 2])
def test_each_stop_stage_refuses_active_jobs(tmp_path, monkeypatch, busy_at):
    source = records()
    path = snapshot(tmp_path / "processes.json", source)
    monkeypatch.setattr(C, "process_record", lambda pid: next(r for r in source if r["pid"] == pid))
    signals, stages = [], []

    def fake_signal(pid, signal):
        if not signal:
            raise ProcessLookupError
        signals.append(pid)

    def gate(profile, output):
        stages.append(output.name)
        return {"active_jobs": [{"count": 1}] if len(stages) - 1 == busy_at else []}

    monkeypatch.setattr(C.os, "kill", fake_signal)
    monkeypatch.setattr(C, "snapshot_database", gate)
    with pytest.raises(ValueError, match="ACTIVE_JOBS_PREVENT_CUTOVER"):
        C.stop_services(path)
    assert len(stages) == busy_at + 1
    assert signals == [[], [102], [102, 101, 100]][busy_at]


def test_partial_launch_failure_stops_every_new_process_and_preserves_receipts(tmp_path, monkeypatch):
    path = snapshot(tmp_path / "processes.json")
    processes, cleanup = [], []

    class FakeProcess:
        def __init__(self, pid):
            self.pid = pid

        def terminate(self):
            cleanup.append((self.pid, "terminate"))

        def wait(self, timeout):
            cleanup.append((self.pid, "wait"))

    def fake_start(argv, **kwargs):
        if len(processes) == 2:
            raise OSError("private exception details must never be persisted")
        value = FakeProcess(300 + len(processes))
        processes.append(value)
        return value

    monkeypatch.setattr(C.subprocess, "Popen", fake_start)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="SERVICE_START_FAILED_ROLLED_BACK"):
        C.start_services(path, out, native=True)
    assert cleanup == [(301, "terminate"), (301, "wait"), (300, "terminate"), (300, "wait")]
    assert (out / "api-launch.json").is_file() and (out / "ops-api-launch.json").is_file()
    value = json.loads((out / "launch-failure.json").read_text())
    assert all(row["status"] == "STOPPED" for row in value["cleanup"])
    assert "private exception" not in json.dumps(value)

