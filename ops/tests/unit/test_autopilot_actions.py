"""180 T024: the executor — the wrappers' "log lines + JSON" output, the allow-list copy, the
budget kill of the whole process group, record and fixture executors (codex tasks #2・#8)."""

from __future__ import annotations

import json
import os
import time

from horseracing_ops.autopilot.actions import (
    FixtureExecutor,
    RecordExecutor,
    parse_output,
    run_process,
    summarize,
)

WRAPPER_LIKE = (
    "10:10:01 jrdb interval 5s per request (policy /x/config/source-operations.json; "
    "credentials from .env.jrdb: present)\n"
    + json.dumps({"command": "jrdb-fetch", "exit_code": 0, "error": None, "jobs": [
        {"file": "HJC261121.zip", "reason_code": "not_published", "written": 0, "skipped": 1,
         "files": [{"path": "/secret/path", "sha256": "abc"}]},
    ]}) + "\n"
)


def test_log_lines_then_json_and_allow_list():
    doc = parse_output(WRAPPER_LIKE)
    reasons, code, counts = summarize(doc)
    assert reasons == ["not_published"] and code is None
    assert counts == {"written": 0, "skipped": 1}  # files / paths / sha are not copied


def test_pretty_printed_json_and_error_code_head_only():
    out = "log\n" + json.dumps({"error": "busy: jrdb 20261121", "jobs": []}, indent=2)
    reasons, code, counts = summarize(parse_output(out))
    assert code == "busy"


def _script(tmp_path, name, body):
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(0o755)
    return p


def test_budget_kills_the_whole_group(tmp_path):
    marker = tmp_path / "child.pid"
    _script(tmp_path, "slow.sh", f"sleep 300 &\necho $! > {marker}\nwait\n")
    t0 = time.monotonic()
    r = run_process((str(tmp_path / "slow.sh"),), argv=("slow.sh",), budget_s=1.0,
                    env=dict(os.environ))
    assert r.timed_out and r.exit_code is None and time.monotonic() - t0 < 15
    child = int(marker.read_text())
    time.sleep(0.2)
    try:
        os.kill(child, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive  # the grandchild went with the group


def test_record_executor_runs_nothing():
    r = RecordExecutor().run(("jrdb_ops.sh", "fetch"), budget_s=60)
    assert r.refused == "record_mode" and r.exit_code is None


def test_fixture_executor_refuses_the_real_wrappers_and_passes_the_test_db(tmp_path):
    _script(tmp_path, "jrdb_ops.sh", 'echo "{\\"db\\": \\"$DATABASE_URL\\", \\"jobs\\": []}"\n')
    ex = FixtureExecutor(commands_dir=tmp_path, env={**os.environ, "DATABASE_URL": "postgresql://t"})
    r = ex.run(("jrdb_ops.sh", "fetch", "2026-11-21"), budget_s=10)
    assert r.exit_code == 0 and r.payload["db"] == "postgresql://t"
    assert ex.run(("jra_ops.sh", "results"), budget_s=10).refused  # not in the fixture dir
    real = FixtureExecutor(commands_dir=tmp_path.parents[0], env={})
    assert real.resolve("../../scripts/jrdb_ops.sh") is None


def test_log_view_has_no_paths():
    from horseracing_ops.autopilot.actions import ActionResult

    v = ActionResult(("jrdb_ops.sh", "persons", "--files-dir", "/abs/dir"), 0, 1.0).log_view()
    assert "/abs" not in v["cmd"]
