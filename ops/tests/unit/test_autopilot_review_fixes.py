"""180 codex implementation review (2026-11-16) fixes: same-command throttle, persistent failure
notices, refused re-checks, the child killed with the tick."""

from __future__ import annotations

import datetime
import os
import signal
import subprocess
import sys
import time

from horseracing_ops.autopilot import notify as N
from horseracing_ops.autopilot.stages import (
    Action,
    failing_verdicts,
    payouts,
    repeated_too_soon,
)

from .autopilot_fixtures import SAT, ctx, dc, ev, fv, races, t

R = races(SAT, 2)
ALL = set(R)


def test_same_command_is_throttled_even_after_a_progress_exit():  # #9
    a = Action("formal", SAT, "run", ("jrdb_ops.sh", "results", SAT.isoformat()))
    att = {a.attempt_key: {"outcome": "progress", "argv": list(a.argv),
                           "last_at": t(SAT, 16, plus=5).isoformat()}}
    assert repeated_too_soon(ctx(t(SAT, 16, 20, plus=5), attempts=att), a)
    assert not repeated_too_soon(ctx(t(SAT, 16, 31, plus=5), attempts=att), a)
    other = Action("formal", SAT, "run", ("jrdb_ops.sh", "fetch", SAT.isoformat()))
    assert not repeated_too_soon(ctx(t(SAT, 16, 20, plus=5), attempts=att), other)


def test_failure_notice_survives_the_retrying_tick():  # #10
    att = {f"{SAT}/payouts": {"outcome": "failed", "consecutive_failures": 3,
                              "last_at": t(SAT, 17).isoformat()}}
    ledger: dict = {}
    c = ctx(t(SAT, 17, 5), attempts=att)
    assert [m["kind"] for m in N.plan(failing_verdicts(c), ledger, c.now)] == ["stop"]
    c2 = ctx(t(SAT, 17, 25), attempts=att)  # the tick that retries: still failing → no new notice
    assert N.plan(failing_verdicts(c2), ledger, c2.now) == []
    assert not ledger[f"{SAT}/payouts/run_failing"]["cleared_at"]


def test_refused_recheck_is_not_retried_and_is_reported():  # #3
    cur = fv("HJC", "applied", applied=ALL)
    e = ev(SAT, R, results_rows=frozenset(ALL), files={"HJC": [cur]})
    e.file_races = {cur.file_id: frozenset(ALL)}
    key = f"{SAT}/payouts/recheck"
    att = {key: {"outcome": "refused", "config_fingerprint": [["p", 1]],
                 "last_at": t(SAT, 14).isoformat()}}
    c = ctx(t(SAT, 18), attempts=att)
    assert payouts(e, dc(SAT, ALL), c).action is None
    assert any(v.reason == "config_refused" and v.notify for v in failing_verdicts(c))
    c = ctx(t(SAT, 18), attempts=att, fingerprint=[["p", 2]])  # configuration changed
    assert payouts(e, dc(SAT, ALL), c).action is not None


def test_a_terminated_tick_takes_its_child_with_it(tmp_path):  # #1
    marker = tmp_path / "child.pid"
    child_script = tmp_path / "slow.sh"
    child_script.write_text(f"#!/bin/sh\nsleep 300 &\necho $! > {marker}\nwait\n")
    child_script.chmod(0o755)
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import os, sys\n"
        "from horseracing_ops.autopilot.__main__ import _install_signal_handlers\n"
        "from horseracing_ops.autopilot.actions import run_process\n"
        "_install_signal_handlers()\n"
        f"run_process(({str(child_script)!r},), argv=('slow.sh',), budget_s=300, env=dict(os.environ))\n"
    )
    p = subprocess.Popen([sys.executable, str(driver)])
    for _ in range(100):
        if marker.exists() and marker.read_text().strip():
            break
        time.sleep(0.1)
    grandchild = int(marker.read_text())
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)
    time.sleep(0.3)
    try:
        os.kill(grandchild, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive
    _ = datetime  # keep import for symmetry with the other tests
