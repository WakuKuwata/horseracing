"""Running what the stages decided (research D8・D11).

* the existing wrappers (``scripts/jrdb_ops.sh`` / ``scripts/jra_ops.sh``) as subprocesses in
  their own process group, within the tick's remaining budget: at the limit the whole group gets
  SIGTERM, then SIGKILL 10 s later, and is reaped before the tick lock is released;
* the wrappers print log lines before the JSON; the LAST line that parses as a JSON object is the
  result. Only an allow-list of keys is copied out (FR-017);
* the race refresh through ops ``enqueue_race`` (origin ``daily_bulk``, ``force=True``).

``RecordExecutor`` refuses everything (record mode: no request, no write). ``FixtureExecutor`` is
the ``--now`` test mode: it runs only scripts from a given directory, never the real wrappers, and
always hands the child the test database."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import text

from . import WRAPPERS

GRACE_S = 10.0
#: the child currently running (its own session): a SIGTERM to the tick kills its group too
_CURRENT: list[subprocess.Popen] = []


def kill_current() -> None:
    """Called from the tick's SIGTERM/SIGINT handler (codex impl #1): the child runs in its own
    session, so launchd's process-group cleanup does not reach it."""

    for proc in list(_CURRENT):
        if proc.poll() is None:
            _kill_group(proc)
            proc.wait()
#: keys copied out of a wrapper's JSON (contracts/state-files.md)
_COUNT_KEYS = (
    "written",
    "skipped",
    "errors",
    "held",
    "awaiting_official_results",
    "official_wait_overridden_races",
    "not_published",
)


@dataclass
class ActionResult:
    argv: tuple[str, ...]
    exit_code: int | None
    elapsed_s: float
    timed_out: bool = False
    reason_codes: list[str] = field(default_factory=list)
    error_code: str | None = None
    counts: dict = field(default_factory=dict)
    payload: dict | None = None  # parsed JSON (used in-process only, never logged)
    refused: str | None = None  # the executor refused to run it

    def log_view(self) -> dict:
        return {
            "cmd": " ".join(a for a in self.argv if "/" not in a),  # no paths (FR-017)
            "exit_code": self.exit_code,
            "elapsed_s": round(self.elapsed_s, 1),
            "timed_out": self.timed_out,
            "reason_codes": self.reason_codes,
            "error_code": self.error_code,
            "counts": self.counts,
            "refused": self.refused,
        }


def parse_output(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(doc, dict):
            return doc
    # a pretty-printed document (several lines): try from the last line starting with "{"
    idx = stdout.rfind("\n{")
    start = idx + 1 if idx >= 0 else (0 if stdout.lstrip().startswith("{") else -1)
    if start >= 0:
        try:
            doc = json.loads(stdout[start:])
            return doc if isinstance(doc, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def summarize(doc: dict | None) -> tuple[list[str], str | None, dict]:
    if not doc:
        return [], None, {}
    reasons = [j["reason_code"] for j in doc.get("jobs") or [] if j.get("reason_code")]
    err = doc.get("error")
    code = str(err).split(":", 1)[0].strip() if err else None
    counts: dict = {}
    for j in doc.get("jobs") or []:
        for k in _COUNT_KEYS:
            v = j.get(k)
            if isinstance(v, bool):
                counts[k] = counts.get(k, False) or v
            elif isinstance(v, int | float):
                counts[k] = counts.get(k, 0) + v
    return reasons, code, counts


class SubprocessExecutor:
    """Runs the real wrappers (live mode)."""

    def __init__(self, *, env: dict[str, str]) -> None:
        self.env = env

    def resolve(self, name: str) -> Path | None:
        return WRAPPERS.get(name)

    def run(self, argv: tuple[str, ...], *, budget_s: float) -> ActionResult:
        exe = self.resolve(argv[0])
        if exe is None:
            return ActionResult(argv, None, 0.0, refused=f"unknown command {argv[0]}")
        return run_process((str(exe), *argv[1:]), argv=argv, budget_s=budget_s, env=self.env)


class FixtureExecutor(SubprocessExecutor):
    """``--now`` test mode: only scripts in ``commands_dir``; the real wrappers are refused."""

    def __init__(self, *, commands_dir: Path, env: dict[str, str]) -> None:
        super().__init__(env=env)
        self.commands_dir = commands_dir

    def resolve(self, name: str) -> Path | None:
        p = (self.commands_dir / name).resolve()
        real = {w.resolve() for w in WRAPPERS.values()}
        if p in real or not p.is_file() or self.commands_dir.resolve() not in p.parents:
            return None
        return p


class RecordExecutor:
    """Record mode: nothing is run."""

    def run(self, argv: tuple[str, ...], *, budget_s: float) -> ActionResult:
        return ActionResult(argv, None, 0.0, refused="record_mode")


def run_process(
    cmd: tuple[str, ...], *, argv: tuple[str, ...], budget_s: float, env: dict[str, str]
) -> ActionResult:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,  # wrappers log to stdout; stderr may carry a traceback only
        text=True,
        env=env,
        start_new_session=True,
    )
    _CURRENT.append(proc)
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=max(budget_s, 1.0))
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc)
        out, _ = proc.communicate()
    finally:
        if proc.poll() is None:  # never leave a child behind the tick lock
            _kill_group(proc)
            proc.wait()
        if proc in _CURRENT:
            _CURRENT.remove(proc)
    doc = parse_output(out or "")
    reasons, code, counts = summarize(doc)
    return ActionResult(
        argv,
        None if timed_out else proc.returncode,
        time.monotonic() - t0,
        timed_out=timed_out,
        reason_codes=reasons,
        error_code=code,
        counts=counts,
        payload=doc,
    )


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + GRACE_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def enqueue_refresh(
    session_factory, race_id: str, *, origin: str, trace_id: str
) -> tuple[str, bool]:
    """The ops race refresh, exactly as the day bulk queues it (``force=True``: a success older
    than the window must not be reused)."""

    from ..enqueue import enqueue_race

    with session_factory() as session:
        # enqueue_race takes a per-race advisory lock; never wait past the tick's budget for it
        session.execute(text("SET LOCAL lock_timeout = '10s'"))
        session.execute(text("SET LOCAL statement_timeout = '30s'"))
        job, reused = enqueue_race(
            session, race_id, origin=origin, force=origin == "daily_bulk", trace_id=trace_id
        )
        job_id = str(job.ingestion_job_id)
        session.commit()
    return job_id, reused


__all__ = [
    "ActionResult",
    "FixtureExecutor",
    "RecordExecutor",
    "SubprocessExecutor",
    "enqueue_refresh",
    "parse_output",
    "run_process",
    "summarize",
]
