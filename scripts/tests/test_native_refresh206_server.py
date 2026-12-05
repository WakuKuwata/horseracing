"""Spec 206 phase 1b: the resident native service server. Fake ``service``; no DB, no HTTP."""

import importlib.util
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from scripts.native_refresh206 import resident as R
from scripts.native_refresh206 import server as V

ROOT = Path(__file__).resolve().parents[2]
JOB = "7c0e1b6a-0000-4000-8000-000000000001"


def load_client():
    """The ops client is stdlib only; load it by path (the ops venv is not this one)."""
    spec = importlib.util.spec_from_file_location(
        "native_spool206_for_test", ROOT / "ops/src/horseracing_ops/native_spool206.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tree(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    monkeypatch.setattr(V, "OPS_OUTPUT", ops)
    out = ops / JOB / ("a" * 32)
    out.mkdir(parents=True)
    profile, policy, model = tmp_path / "db.env", tmp_path / "p.json", tmp_path / "m.json"
    monkeypatch.setenv("HORSERACING_SOURCE_CONTRACT", "v1")
    return tmp_path, out, profile, policy, model


def argv(out, profile, policy, model, **overrides):
    values = {"--action": "refresh", "--date": "2026-12-12", "--database-profile": str(profile),
              "--policy": str(policy), "--model-config": str(model), "--out": str(out),
              "--race-id": "202606050101"}
    values.update(overrides)
    result = []
    for key, value in values.items():
        result += [key, value]
    return [*result, "--send"]


def request(out, profile, policy, model, *, now, **overrides):
    return {"argv": argv(out, profile, policy, model, **overrides), "created_at_epoch": now,
            "environment": V.service_environment()}


def check(tree, value, now=1000.0):
    _, out, profile, policy, model = tree
    return V.validate(value, profile=profile, policy=policy, model_config=model,
                      environment=V.service_environment(), now_epoch=now)


def test_an_exact_race_refresh_is_accepted(tree):
    _, out, profile, policy, model = tree
    assert check(tree, request(out, profile, policy, model, now=999.0)) is None


@pytest.mark.parametrize("change, reason", [
    ({"--action": "quote"}, "ARGV_NOT_RACE_REFRESH"),
    ({"--race-id": "2026"}, "ARGV_NOT_RACE_REFRESH"),
    ({"--date": "12/12"}, "ARGV_DATE"),
    ({"--policy": "/other.json"}, "ARGV_BINDING_DIFFERS"),
    ({"--database-profile": "/other.env"}, "ARGV_BINDING_DIFFERS"),
    ({"--out": "/tmp/" + "a" * 32}, "ARGV_OUTPUT_INVALID"),
])
def test_anything_else_is_refused(tree, change, reason):
    _, out, profile, policy, model = tree
    assert check(tree, request(out, profile, policy, model, now=999.0, **change)) == reason


def test_old_foreign_environment_extra_flags_and_non_empty_output_are_refused(tree):
    _, out, profile, policy, model = tree
    assert check(tree, request(out, profile, policy, model, now=900.0)) == "REQUEST_TOO_OLD"
    other = request(out, profile, policy, model, now=999.0)
    other["environment"] = {**other["environment"], "HORSERACING_SHARED_LIMITER": "0"}
    assert check(tree, other) == "ENVIRONMENT_DIFFERS"
    extra = request(out, profile, policy, model, now=999.0)
    extra["argv"] += ["--collect-entries"]
    assert check(tree, extra) == "ARGV_SHAPE"
    (out / "result.json").write_text("{}")
    assert check(tree, request(out, profile, policy, model, now=999.0)) == "ARGV_OUTPUT_INVALID"


class FakeService:
    HISTORY_PROOF_COUNTS = {"full": 0, "memo": 0}

    def __init__(self, code=0, action=None):
        self.code, self.action, self.calls = code, action, []

    def main(self, argv):
        self.calls.append(list(argv))
        if self.action:
            self.action(argv)
        os.environ["HORSERACING_JRA_MIN_INTERVAL_S"] = "5"  # what validate_startup does
        return self.code


def make_server(tree, service, **kwargs):
    root, out, profile, policy, model = tree
    clock = kwargs.pop("clock", time.time)
    return V.Server(profile=profile, policy=policy, model_config=model, spool=root / "spool",
                    service=service, clock=clock, **kwargs)


def submit(server, value, name="00000000000000000001-x"):
    path = server.spool / "requests" / f"{name}.json"
    path.write_text(json.dumps({**value, "id": name}))
    return name


def test_a_request_runs_once_and_restores_the_environment(tree, monkeypatch):
    _, out, profile, policy, model = tree
    monkeypatch.delenv("HORSERACING_JRA_MIN_INTERVAL_S", raising=False)
    service = FakeService(code=0)
    server = make_server(tree, service)
    name = submit(server, request(out, profile, policy, model, now=time.time()))
    claimed = server.next_request()
    server.serve(claimed)
    done = json.loads((server.spool / "done" / f"{name}.json").read_text())
    assert done["executed"] is True and done["returncode"] == 0 and done["id"] == name
    assert done["out"] == str(out) and len(service.calls) == 1
    assert "HORSERACING_JRA_MIN_INTERVAL_S" not in os.environ
    assert server.next_request() is None


def test_a_refused_request_is_never_run(tree):
    _, out, profile, policy, model = tree
    service = FakeService()
    server = make_server(tree, service)
    name = submit(server, request(out, profile, policy, model, now=time.time(), **{"--action": "quote"}))
    server.serve(server.next_request())
    done = json.loads((server.spool / "done" / f"{name}.json").read_text())
    assert done == {**done, "executed": False, "refused": "ARGV_NOT_RACE_REFRESH"}
    assert service.calls == []


def test_the_oldest_request_is_claimed_first_and_a_withdrawn_one_is_skipped(tree):
    _, out, profile, policy, model = tree
    server = make_server(tree, FakeService())
    value = request(out, profile, policy, model, now=time.time())
    submit(server, value, "00000000000000000002-b")
    submit(server, value, "00000000000000000001-a")
    assert server.next_request().name == "00000000000000000001-a.json"


def test_service_exit_codes_match_the_old_child_process():
    class Exits:
        def __init__(self, error):
            self.error = error

        def main(self, argv):
            raise self.error

    assert V.run_service(Exits(SystemExit(2)), []) == 2
    assert V.run_service(Exits(ValueError("x")), []) == 1
    assert V.run_service(FakeService(code=None), []) == 0


def test_the_watchdog_is_armed_for_the_run_and_cancelled_after():
    events = []
    with V.Watchdog(610, arm=lambda s: events.append(("arm", s)), cancel=lambda: events.append("cancel")):
        events.append("run")
    assert events == [("arm", 610), "run", "cancel"]


def test_the_watchdog_ends_a_process_stuck_in_c_code_holding_the_gil():
    """Codex #8: a C call that never releases the GIL (here: a huge regex backtrack) blocks
    Python threads and SIGALRM handlers; the faulthandler watchdog still exits the process."""
    code = (
        "import re, sys; sys.path.insert(0, %r)\n"
        "from scripts.native_refresh206.server import Watchdog\n"
        "with Watchdog(1):\n"
        "    re.match(r'(a+)+$', 'a' * 40 + 'b')\n"
        "print('NOT_REACHED')\n"
    ) % str(ROOT)
    began = time.monotonic()
    done = subprocess.run([os.sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode != 0 and "NOT_REACHED" not in done.stdout
    assert time.monotonic() - began < 30


def test_a_request_claimed_after_a_code_change_is_refused_and_stops_the_server(tree):
    """Codex #8: the code on disk changed between the loop's check and the claim."""
    _, out, profile, policy, model = tree

    class Changed:
        def changed(self):
            return "SOURCE_CHANGED:x.py"

    service = FakeService()
    server = make_server(tree, service, watch=Changed())
    name = submit(server, request(out, profile, policy, model, now=time.time()))
    server.serve(server.next_request())
    done = json.loads((server.spool / "done" / f"{name}.json").read_text())
    assert done["executed"] is False and done["refused"] == "SERVER_CODE_CHANGED"
    assert service.calls == [] and server.state["stop"] is True


def test_sigterm_waits_from_the_claim_until_done_is_written(tree, monkeypatch):
    """Codex #8: ``in_request`` covers the claim and the ``done`` write, not only ``main``."""
    root, out, profile, policy, model = tree
    monkeypatch.setattr(R, "EAGER", ())
    seen = []
    server = None

    def act(argv):
        seen.append(server.state["in_request"])

    service = FakeService(action=act)
    server = make_server(tree, service)
    real_next, real_write = server.next_request, V._write

    def next_request():
        claimed = real_next()
        if claimed is not None:
            seen.append(("claim", server.state["in_request"]))
        return claimed

    def write(path, value):
        if path.parent.name == "done":
            seen.append(("done", server.state["in_request"]))
        return real_write(path, value)

    server.next_request = next_request
    monkeypatch.setattr(V, "_write", write)
    submit(server, request(out, profile, policy, model, now=time.time()))
    server.loop(max_hours=1, max_rss_mb=10**9, max_requests=1, warm=False)
    assert seen == [("claim", True), True, ("done", True)]
    assert server.state["in_request"] is False


def test_the_ops_client_and_the_server_end_to_end(tree, monkeypatch):
    """The real client against the real server loop (fake service), as the worker would call it."""
    root, out, profile, policy, model = tree
    monkeypatch.setattr(R, "EAGER", ())
    client = load_client()

    def act(argv):
        Path(argv[argv.index("--out") + 1], "result.json").write_text('{"status": "OK"}')

    service = FakeService(code=0, action=act)
    server = make_server(tree, service)
    thread = threading.Thread(
        target=lambda: server.loop(max_hours=1, max_rss_mb=10**9, max_requests=1, warm=False),
        daemon=True,
    )
    thread.start()
    deadline = time.time() + 5
    while not (server.spool / "server.json").exists() and time.time() < deadline:
        time.sleep(0.05)
    command = ["/py", "-m", "scripts.source_exclusive180.service", *argv(out, profile, policy, model)]
    ran = []
    result = client.launch(command, cwd=str(root), env=dict(os.environ), timeout=600,
                           spool=server.spool, run=lambda *a, **k: ran.append(1))
    thread.join(5)
    assert result.returncode == 0 and ran == [] and len(service.calls) == 1
    assert json.loads((out / "result.json").read_text()) == {"status": "OK"}
