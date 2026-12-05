"""Spec 206 phase 1: run the jrdb-morning184 scheduler tick in one long-lived process.

The per-minute launchd job paid ``load_runtime``'s full history proof (24 s of ~38 s) on every
prediction. This loop calls the unchanged ``scheduler.tick`` every ``--interval`` seconds from the
main thread (``runtime_deadline`` needs SIGALRM there) with ``service``'s opt-in history-proof memo
enabled. Every runtime input is still re-read and re-checked on every load; only the proof that a
given (file sha, fast frame sha) decodes to the pinned ``raw_rows_sha`` is remembered.

It exits 0 at a tick boundary, and launchd (KeepAlive) starts fresh code, when:
- any repository source file this process imported changed on disk (``SourceWatch``), because the
  per-tick pin checks read the disk, not the code already in memory;
- the JST day changed, the lifetime passed ``--max-hours``, or peak RSS passed ``--max-rss-mb``.

Before each tick it clears every ``functools`` cache in repository modules and puts
``os.environ`` back to its value at start, so a tick sees what the old fresh process saw:
``jrdb.vocab`` caches its translator unkeyed, and the JRA startup check writes the policy interval
into the environment on first use (kept, a later longer policy would be refused as "shortening").

    python -m scripts.native_refresh206.resident --settings config/jrdb-morning184-20261128.json --send
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import importlib
import json
import os
import resource
import signal
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
# Imported up front so that the watch covers them before the first tick, not after it.
EAGER = (
    "scripts.jrdb_morning184.scheduler",
    "scripts.jrdb_morning184.pipeline",
    "scripts.jrdb_morning184.t15_audit",
    "scripts.source_exclusive180.service",
    "scripts.source_exclusive180.morning",
    "scripts.jrdb_production183.morning",
    "scripts.jrdb_production187.past",
    "scripts.jrdb_production191.relative",
    "scripts.jrdb_production201.sources",
    "horseracing_eval.jrdb_production201",
    "horseracing_eval.stable_slots",
)


def _sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _repository_file(module):
    name = getattr(module, "__file__", None)
    if not name or not name.endswith(".py"):
        return None
    path = Path(name).resolve()
    if not path.is_relative_to(ROOT) or ".venv" in path.parts or "site-packages" in path.parts:
        return None
    return path


class SourceWatch:
    """Which repository source files are loaded, and the bytes each was loaded from.

    Only true while imports compile from source: ``main`` points the bytecode cache at an empty
    directory, since a ``.pyc`` written in the same second with the same size passes for current.
    """

    def __init__(self, modules=None):
        self._modules = sys.modules if modules is None else modules
        self.files: dict[Path, str] = {}
        self.error = self.observe(since_ns=None)

    def observe(self, *, since_ns):
        """Record newly imported files. One modified after ``since_ns`` may be newer than the code
        imported from it during the tick, so it is reported as changed instead of recorded."""
        for module in list(self._modules.values()):
            path = _repository_file(module)
            if path is None or path in self.files:
                continue
            try:
                if since_ns is not None and path.stat().st_mtime_ns >= since_ns:
                    return f"SOURCE_CHANGED_DURING_TICK:{path.relative_to(ROOT)}"
                self.files[path] = _sha(path)
            except OSError:
                return f"SOURCE_UNREADABLE:{path.relative_to(ROOT)}"
        return None

    def changed(self):
        for path, sha in self.files.items():
            try:
                if _sha(path) != sha:
                    return f"SOURCE_CHANGED:{path.relative_to(ROOT)}"
            except OSError:
                return f"SOURCE_UNREADABLE:{path.relative_to(ROOT)}"
        return None


def clear_function_caches(modules=None):
    cleared = 0
    for module in list((sys.modules if modules is None else modules).values()):
        if _repository_file(module) is None:
            continue
        for value in list(vars(module).values()):
            if callable(getattr(value, "cache_clear", None)) and hasattr(value, "cache_info"):
                value.cache_clear()
                cleared += 1
    return cleared


def restore_environment(snapshot):
    """Undo any environment write of the previous unit of work (exactly, keys and values)."""
    if dict(os.environ) != snapshot:
        os.environ.clear()
        os.environ.update(snapshot)


def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _emit(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")), flush=True)


def exit_reason(watch, *, started_day, started_at, max_hours, max_rss_mb, now, monotonic):
    if now.astimezone(JST).date() != started_day:
        return "DAY_CHANGED"
    if monotonic - started_at >= max_hours * 3600:
        return "LIFETIME_REACHED"
    if peak_rss_mb() >= max_rss_mb:
        return "RSS_LIMIT_REACHED"
    return watch.changed()


def run(settings, *, send, interval, max_hours, max_rss_mb, max_ticks=None,
        clock=lambda: dt.datetime.now(dt.UTC), monotonic=time.monotonic, sleep=time.sleep,
        tick=None, wall_ns=time.time_ns):
    for name in EAGER:
        importlib.import_module(name)
    from scripts.jrdb_morning184 import common as C
    from scripts.jrdb_morning184 import scheduler
    from scripts.source_exclusive180 import service

    tick = tick or scheduler.tick
    service.enable_history_proof_memo()
    watch = SourceWatch()
    if watch.error is not None:
        _emit({"resident206": "EXIT", "reason": watch.error, "ticks": 0, "at": clock().isoformat()})
        return 0
    environment = dict(os.environ)
    # launchd stops with SIGTERM: between ticks exit at once, inside one finish it first.
    state = {"in_tick": False, "stop": False}

    def terminate(_number, _frame):
        if not state["in_tick"]:
            raise SystemExit(0)
        state["stop"] = True

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        return _loop(settings, send=send, interval=interval, max_hours=max_hours,
                     max_rss_mb=max_rss_mb, max_ticks=max_ticks, clock=clock, monotonic=monotonic,
                     sleep=sleep, tick=tick, wall_ns=wall_ns, watch=watch, state=state, C=C,
                     service=service, environment=environment)
    finally:
        signal.signal(signal.SIGTERM, previous)
        restore_environment(environment)


def _loop(settings, *, send, interval, max_hours, max_rss_mb, max_ticks, clock, monotonic, sleep,
          tick, wall_ns, watch, state, C, service, environment):
    started_at = monotonic()
    started_day = clock().astimezone(JST).date()
    _emit({"resident206": "STARTED", "watched_files": len(watch.files), "at": clock().isoformat()})
    due = started_at
    ticks = 0
    while True:
        reason = exit_reason(
            watch, started_day=started_day, started_at=started_at, max_hours=max_hours,
            max_rss_mb=max_rss_mb, now=clock(), monotonic=monotonic(),
        )
        if reason is not None:
            _emit({"resident206": "EXIT", "reason": reason, "ticks": ticks, "at": clock().isoformat()})
            return 0
        clear_function_caches()
        restore_environment(environment)
        tick_started_ns = wall_ns()
        began = monotonic()
        state["in_tick"] = True
        try:
            result = tick(settings, send=send)
            print(C.canonical(result).decode(), flush=True)
        except Exception as error:
            print(C.canonical({
                "status": "NOT_READY", "reason": C.safe_reason(error), "error_type": type(error).__name__,
            }).decode(), flush=True)
        finally:
            state["in_tick"] = False
        ticks += 1
        _emit({
            "resident206": "TICK", "seconds": round(monotonic() - began, 1),
            "history_proofs": dict(service.HISTORY_PROOF_COUNTS), "peak_rss_mb": round(peak_rss_mb()),
        })
        gc.collect()
        late = watch.observe(since_ns=tick_started_ns)
        late = late or ("SIGTERM" if state["stop"] else None)
        if late is not None:
            _emit({"resident206": "EXIT", "reason": late, "ticks": ticks, "at": clock().isoformat()})
            return 0
        if max_ticks is not None and ticks >= max_ticks:
            return 0
        # Fixed cadence without a backlog: an overrun tick is followed at once, never twice.
        due = max(due + interval, monotonic())
        sleep(max(0.0, due - monotonic()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--max-rss-mb", type=float, default=6000.0)
    parser.add_argument("--max-ticks", type=int)
    args = parser.parse_args(argv)
    # Compile repository code from source on every start (see ``SourceWatch``); costs ~2 s.
    sys.dont_write_bytecode = True
    sys.pycache_prefix = tempfile.mkdtemp(prefix="resident206-no-pyc-")
    return run(
        args.settings, send=args.send, interval=args.interval, max_hours=args.max_hours,
        max_rss_mb=args.max_rss_mb, max_ticks=args.max_ticks,
    )


if __name__ == "__main__":
    raise SystemExit(main())
