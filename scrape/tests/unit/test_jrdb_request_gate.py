import datetime
import json
import multiprocessing
import time

import pytest

from horseracing_scrape.jrdb.fetch import url_single, url_yearly
from horseracing_scrape.jrdb.request_gate import GateRefused, RequestGate, canonical_owner_root
from tests._jrdb_research179_synth import Clock, policy


def gate(tmp_path, clock=None, **kwargs):
    return RequestGate(
        tmp_path / "control",
        policy(tmp_path / "source-operations.json"),
        owner_root=tmp_path,
        clock=clock or Clock(),
        **kwargs,
    )


URL = url_single("CYB", datetime.date(2026, 11, 7))


@pytest.mark.parametrize("kind", ["CYB", "CHA"])
def test_metadata_index_is_exact_and_keeps_shared_policy(tmp_path, kind):
    from horseracing_scrape.jrdb.fetch import url_index
    from horseracing_scrape.jrdb.request_gate import request_target_year

    url = url_index(kind)
    assert request_target_year("GET", url, 2026) < 2026  # conservative blackout sentinel only
    clock = Clock()
    g = gate(tmp_path, clock=clock, sleep=clock.sleep)
    sent = []
    g.run("GET", url, lambda: sent.append(1), min_interval_s=5)
    g.run("HEAD", url, lambda: sent.append(2), min_interval_s=5)
    assert sent == [1, 2] and sum(clock.slept) >= 5
    for altered in [
        url + "?all=1",
        url + "#data",
        url.replace("index.html", "../index.html"),
        url.replace("index.html", "index.htm"),
        url.replace("https:", "http:"),
    ]:
        with pytest.raises(GateRefused):
            request_target_year("GET", altered, 2026)
    with pytest.raises(ValueError):
        url_index("KZA")


@pytest.mark.parametrize(
    "hour,minute,allowed", [(7, 59, True), (8, 0, False), (18, 59, False), (19, 0, True)]
)
def test_metadata_index_also_obeys_race_day_blackout(tmp_path, hour, minute, allowed):
    from horseracing_scrape.jrdb.fetch import url_index

    jst = datetime.timezone(datetime.timedelta(hours=9))
    clock = Clock(datetime.datetime(2026, 11, 8, hour, minute, tzinfo=jst))
    g = gate(tmp_path, clock=clock)
    policy(tmp_path / "source-operations.json", capture_only_dates=["2026-11-08"])
    sent = []
    if allowed:
        g.run("GET", url_index("CYB"), lambda: sent.append(1))
        assert sent == [1]
    else:
        with pytest.raises(GateRefused, match="blackout"):
            g.run("GET", url_index("CYB"), lambda: sent.append(1))
        assert not sent


def test_gate_checks_policy_after_wait_and_logs_no_secrets(tmp_path):
    clock = Clock()
    g = gate(tmp_path, clock=clock, sleep=clock.sleep)
    seen = []
    g.run("HEAD", URL, lambda: seen.append(1), min_interval_s=2)

    def stop_during_wait(seconds):
        clock.sleep(seconds)
        policy(tmp_path / "source-operations.json", jrdb_enabled=False)

    g.sleep = stop_during_wait
    with pytest.raises(GateRefused, match="disabled"):
        g.run("GET", URL, lambda: seen.append(2), min_interval_s=2)
    assert seen == [1]
    assert "jrdb.com" not in (tmp_path / "control" / "state.json").read_text()


def test_gate_finalizes_http_error_and_refuses_backwards_or_broken_state(tmp_path):
    clock = Clock()
    g = gate(tmp_path, clock=clock, sleep=clock.sleep)

    def fail():
        raise RuntimeError("fake http failure")

    with pytest.raises(RuntimeError):
        g.run("GET", URL, fail, min_interval_s=2)
    state = json.loads((tmp_path / "control" / "state.json").read_text())
    assert state["last_finished"]
    clock.now -= datetime.timedelta(seconds=1)
    with pytest.raises(GateRefused, match="backward"):
        g.run("GET", URL, lambda: None, min_interval_s=2)
    (tmp_path / "control" / "state.json").write_text("broken")
    with pytest.raises(GateRefused, match="state"):
        g.run("GET", URL, lambda: None, min_interval_s=2)


def test_blackout_and_unknown_request_are_refused_without_send(tmp_path):
    clock = Clock(datetime.datetime(2026, 11, 8, 3, tzinfo=datetime.UTC))
    g = gate(tmp_path, clock=clock)
    policy(tmp_path / "source-operations.json", capture_only_dates=["2026-11-08"])
    with pytest.raises(GateRefused, match="blackout"):
        g.run("GET", url_yearly("CYB", 2025), lambda: None)
    with pytest.raises(GateRefused, match="request"):
        g.run("POST", URL, lambda: None)


def _worker(control, pol, owner, queue):
    g = RequestGate(control, pol, owner_root=owner)
    g.run("GET", URL, lambda: queue.put(time.time()), min_interval_s=2)


def test_gate_serializes_distinct_processes(tmp_path):
    pol = policy(tmp_path / "source-operations.json")
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker, args=(str(tmp_path / "control"), str(pol), str(tmp_path), queue)
        )
        for _ in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(12)
        assert p.exitcode == 0
    times = sorted(queue.get(timeout=2) for _ in range(2))
    assert times[1] - times[0] >= 1.95


def test_git_common_directory_resolves_owner_for_worktree(tmp_path):
    root = tmp_path / "owner"
    root.mkdir()
    (root / ".git").mkdir()
    nested = root / "sub"
    nested.mkdir()
    assert canonical_owner_root(nested) == root.resolve()


def test_linked_worktree_uses_same_control_owner(tmp_path):
    root = tmp_path / "owner"
    meta = root / ".git" / "worktrees" / "research"
    meta.mkdir(parents=True)
    (meta / "commondir").write_text("../..\n")
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {meta}\n")
    assert canonical_owner_root(worktree) == root.resolve()


def test_locked_control_times_out_without_calling_sender(tmp_path):
    import fcntl
    import os

    g = gate(tmp_path, lock_timeout_s=0)
    g.control_dir.mkdir()
    held = os.open(g.control_dir / "request.lock", os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)
    try:
        with pytest.raises(GateRefused, match="lock_timeout"):
            g.run("GET", URL, lambda: pytest.fail("must not send"))
    finally:
        os.close(held)


def test_unresolved_crashed_request_never_sends_again(tmp_path):
    g = gate(tmp_path)
    g.control_dir.mkdir()
    g._write_state(g.clock(), in_flight=True, begun_at=g.clock())
    with pytest.raises(GateRefused, match="inflight"):
        g.run("GET", URL, lambda: pytest.fail("must not send after unresolved crash"))
