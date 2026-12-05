"""Spec 206 phase 1b: the ops side of the resident hand-off. No server process, no ML stack."""

import fcntl
import json
import os
import subprocess
import threading
from types import SimpleNamespace

import pytest

from horseracing_ops import native_spool206 as N

ENV = {"HORSERACING_SOURCE_POLICY_PATH": "/p.json", "HORSERACING_SOURCE_CONTRACT": "v1", "PATH": "/bin"}
OUT = "/repo/artifacts/source-exclusive180/ops/7c0e1b6a-0000-4000-8000-000000000001/" + "a" * 32
COMMAND = [
    "/py", "-m", "scripts.source_exclusive180.service", "--action", "refresh", "--date", "2026-12-12",
    "--database-profile", "/db.env", "--policy", "/p.json", "--model-config", "/m.json",
    "--out", OUT, "--send", "--race-id", "202606050101",
]


class Clock:
    def __init__(self):
        self.now = 1_000_000.0
        self.hooks = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        for hook in list(self.hooks):
            hook(self.now)


@pytest.fixture
def spool(tmp_path):
    for name in N.DIRECTORIES:
        (tmp_path / name).mkdir()
    return tmp_path


def heartbeat(spool, clock, **overrides):
    value = {"pid": 4242, "state": "idle", "request": None, "at_epoch": clock(),
             "environment": N.service_environment(ENV)}
    value.update(overrides)
    (spool / "server.json").write_text(json.dumps(value))


def drive(spool, clock, **kwargs):
    calls = []

    def run(command, **options):
        calls.append(options)
        return subprocess.CompletedProcess(command, 0)

    result = N.launch(COMMAND, cwd="/repo", env=ENV, timeout=600, spool=spool, clock=clock,
                      monotonic=clock, sleep=clock.sleep, run=run, stdin=subprocess.DEVNULL, **kwargs)
    return result, calls


def server_claims(spool, clock, *, at=0.4, done=None):
    """A fake server: claims the first request after ``at`` seconds and optionally answers."""
    start = clock()

    def hook(now):
        if now - start < at:
            return
        for path in sorted((spool / "requests").glob("*.json")):
            os.rename(path, spool / "claimed" / path.name)
            if done is not None:
                request = json.loads((spool / "claimed" / path.name).read_text())
                (spool / "done" / path.name).write_text(json.dumps(done(request)))
        clock.hooks.remove(hook)

    clock.hooks.append(hook)


def test_only_manual_race_clicks_use_the_server():
    manual = SimpleNamespace(job_type="refresh_race", summary={"refresh_origin": "manual_ui"})
    bulk = SimpleNamespace(job_type="refresh_race", summary={"refresh_origin": "daily_bulk"})
    day = SimpleNamespace(job_type="refresh_day", summary={"refresh_origin": "manual_ui"})
    assert N.launcher_for(manual) is N.launch
    assert N.launcher_for(bulk) is None and N.launcher_for(day) is None


def test_only_a_sending_race_refresh_is_a_request():
    assert N.request_for(COMMAND, ENV)["argv"] == COMMAND[3:]
    assert N.request_for(COMMAND, ENV)["environment"] == {
        k: v for k, v in ENV.items() if k.startswith("HORSERACING_")
    }
    quote = [*COMMAND]
    quote[quote.index("refresh")] = "quote"
    no_race = COMMAND[:-2]
    other = ["/py", "-m", "scripts.other", *COMMAND[3:]]
    assert N.request_for(quote, ENV) is None and N.request_for(no_race, ENV) is None
    assert N.request_for(other, ENV) is None


@pytest.mark.parametrize("server", [None, {"state": "busy"}, {"at_epoch": 0}, {"environment": {}}])
def test_without_an_idle_matching_fresh_server_the_subprocess_runs(spool, server):
    clock = Clock()
    if server is not None:
        heartbeat(spool, clock, **server)
    result, calls = drive(spool, clock)
    assert result.returncode == 0 and len(calls) == 1 and calls[0]["timeout"] == 600
    assert not list((spool / "requests").iterdir())


def test_a_claimed_request_returns_the_server_exit_code(spool):
    clock = Clock()
    heartbeat(spool, clock)
    server_claims(spool, clock, done=lambda r: {"id": r["id"], "out": OUT, "executed": True, "returncode": 3})
    result, calls = drive(spool, clock)
    assert result.returncode == 3 and calls == []
    assert json.loads((spool / "client.log").read_text().splitlines()[-1])["decision"] == "resident"


def test_an_environment_difference_is_logged_by_key_name_only(spool):
    clock = Clock()
    heartbeat(spool, clock, environment={**N.service_environment(ENV), "HORSERACING_SHARED_LIMITER": "0"})
    drive(spool, clock)
    log = (spool / "client.log").read_text()
    assert "environment_differs:HORSERACING_SHARED_LIMITER" in log and '"0"' not in log


def test_an_unclaimed_request_is_withdrawn_and_runs_as_a_subprocess(spool):
    clock = Clock()
    heartbeat(spool, clock)
    result, calls = drive(spool, clock)
    assert len(calls) == 1
    assert len(list((spool / "withdrawn").iterdir())) == 1 and not list((spool / "requests").iterdir())


def test_a_claim_that_wins_the_withdrawal_race_is_waited_for(spool):
    clock = Clock()
    heartbeat(spool, clock)
    # Claimed exactly at the claim deadline: the withdrawal rename then fails and ops must wait.
    server_claims(spool, clock, at=N.CLAIM_SECONDS)
    answer = {}

    def finish(now):
        claimed = list((spool / "claimed").glob("*.json"))
        if claimed and not answer:
            answer["id"] = claimed[0].stem
            (spool / "done" / claimed[0].name).write_text(json.dumps(
                {"id": claimed[0].stem, "out": OUT, "executed": True, "returncode": 0}))

    clock.hooks.append(finish)
    result, calls = drive(spool, clock)
    assert result.returncode == 0 and calls == [] and not list((spool / "withdrawn").iterdir())


def test_a_refusal_before_running_falls_back(spool):
    clock = Clock()
    heartbeat(spool, clock)
    server_claims(spool, clock, done=lambda r: {"id": r["id"], "out": OUT, "executed": False,
                                                 "refused": "ARGV_OUTPUT_INVALID"})
    result, calls = drive(spool, clock)
    assert len(calls) == 1


@pytest.mark.parametrize("answer", [
    lambda r: {"id": "other", "out": OUT, "executed": True, "returncode": 0},
    lambda r: {"id": r["id"], "out": "/elsewhere", "executed": True, "returncode": 0},
    lambda r: {"id": r["id"], "out": OUT, "executed": True},
])
def test_a_done_record_for_another_attempt_is_a_failure_not_a_fallback(spool, answer):
    clock = Clock()
    heartbeat(spool, clock)
    server_claims(spool, clock, done=answer)
    with pytest.raises(RuntimeError, match="NATIVE_RESIDENT_RESULT_INVALID"):
        drive(spool, clock)


def test_a_claimed_request_without_an_answer_times_out_without_a_subprocess(spool):
    clock = Clock()
    heartbeat(spool, clock)
    server_claims(spool, clock)
    calls = []
    with pytest.raises(subprocess.TimeoutExpired):
        N.launch(COMMAND, cwd="/repo", env=ENV, timeout=600, spool=spool, clock=clock,
                 monotonic=clock, sleep=clock.sleep, run=lambda *a, **k: calls.append(1))
    assert calls == [] and clock() >= 1_000_000 + 600 + N.DONE_GRACE_SECONDS


def test_a_held_slot_sends_a_concurrent_click_to_the_subprocess(spool):
    clock = Clock()
    heartbeat(spool, clock)
    fd = os.open(spool / "slot.lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        result, calls = drive(spool, clock)
    finally:
        os.close(fd)
    assert len(calls) == 1 and not list((spool / "requests").iterdir())


def test_two_threads_never_hand_off_at_once(spool):
    clock = Clock()
    heartbeat(spool, clock)
    inside = threading.Event()
    release = threading.Event()
    real = N._hand_off

    def slow(*args):
        inside.set()
        release.wait(5)
        return subprocess.CompletedProcess(COMMAND, 9)

    N._hand_off = slow
    try:
        first = []
        thread = threading.Thread(target=lambda: first.append(drive(spool, clock)[0]))
        thread.start()
        assert inside.wait(5)
        result, calls = drive(spool, clock)
        release.set()
        thread.join(5)
    finally:
        N._hand_off = real
    assert len(calls) == 1 and first[0].returncode == 9


def test_network_variables_are_compared_too():
    env = {**ENV, "HTTPS_PROXY": "http://proxy:3128"}
    assert N.request_for(COMMAND, env)["environment"]["HTTPS_PROXY"] == "http://proxy:3128"
    assert "PATH" not in N.request_for(COMMAND, env)["environment"]


def test_a_cleanup_error_after_publishing_is_not_a_fallback(spool, monkeypatch):
    """Codex #8: the request is linked (visible to the server); a failing unlink must not also
    start the subprocess, or the refresh could run twice."""
    clock = Clock()
    heartbeat(spool, clock)
    real_unlink = type(spool).unlink

    def unlink(self, *args, **kwargs):
        if self.name.startswith("."):
            raise PermissionError("cleanup")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(type(spool), "unlink", unlink)
    server_claims(spool, clock, done=lambda r: {"id": r["id"], "out": OUT, "executed": True, "returncode": 0})
    result, calls = drive(spool, clock)
    assert result.returncode == 0 and calls == []


def test_a_wall_clock_step_does_not_end_the_wait(spool):
    """Codex #8: waits are monotonic; a wall clock jumping a day ahead changes nothing."""
    clock = Clock()
    heartbeat(spool, clock)
    wall = {"now": clock()}
    server_claims(spool, clock, done=lambda r: {"id": r["id"], "out": OUT, "executed": True, "returncode": 0})

    def jump(now):
        wall["now"] += 86_400

    clock.hooks.append(jump)
    result = N.launch(COMMAND, cwd="/repo", env=ENV, timeout=600, spool=spool,
                      clock=lambda: wall["now"] if wall["now"] > clock() + 1 else clock(),
                      monotonic=clock, sleep=clock.sleep, run=lambda *a, **k: pytest.fail("ran"))
    assert result.returncode == 0


def test_a_fallback_error_is_not_mistaken_for_a_claim(spool):
    """Codex #8: only the withdrawal rename may mean "claimed"; the subprocess's own
    FileNotFoundError (a missing interpreter) must surface."""
    clock = Clock()
    heartbeat(spool, clock)

    def missing(*args, **kwargs):
        raise FileNotFoundError("/py")

    with pytest.raises(FileNotFoundError):
        N.launch(COMMAND, cwd="/repo", env=ENV, timeout=600, spool=spool, clock=clock,
                 monotonic=clock, sleep=clock.sleep, run=missing)
    assert len(list((spool / "withdrawn").iterdir())) == 1
