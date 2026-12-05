"""Spec 206 phase 1b: run manual race refreshes in one long-lived process (the ops ``launch`` side
is ``ops/src/horseracing_ops/native_spool206.py``).

The ops worker used to start ``python -m scripts.source_exclusive180.service`` per click and pay
``load_runtime``'s full history proof every time. This server runs the same ``service.main(argv)``
in-process, from the main thread (``runtime_deadline`` needs SIGALRM), one request at a time, with
the history-proof memo on. ops still reads and verifies ``result.json`` and the receipts itself.

Spool (directory 0700): ``requests/`` -> claimed by renaming into ``claimed/`` -> ``done/<id>.json``.
A request is refused, never run, unless its argv is exactly a race refresh whose policy, model
config and database profile are this server's, its ``--out`` is an empty ops output directory,
it is younger than ``MAX_REQUEST_AGE_SECONDS``, and its ``HORSERACING_*`` environment equals this
process's. Before each request the environment and ``functools`` caches are reset (``resident``).
It exits 0 between requests for the same reasons as the resident scheduler (source changed, JST
day changed, lifetime, RSS) and launchd (KeepAlive) starts it again.

    python -m scripts.native_refresh206.server --database-profile <path> \\
        --policy config/source-operations.json --model-config config/source-exclusive-model180.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import faulthandler
import gc
import importlib
import json
import os
import re
import signal
import sys
import tempfile
import time
import uuid
from contextlib import redirect_stdout
from pathlib import Path

from . import resident as R

ROOT = R.ROOT
SPOOL = ROOT / "artifacts/native-refresh206/spool"
OPS_OUTPUT = ROOT / "artifacts/source-exclusive180/ops"
DIRECTORIES = ("requests", "claimed", "done", "withdrawn")
MAX_REQUEST_AGE_SECONDS = 15.0
# The race deadline inside service.main is 590 s and ops waits 600 + 30 s: past this the process
# exits by itself, as the old child would have been killed by subprocess.run's timeout.
WATCHDOG_SECONDS = 610.0
HEARTBEAT_SECONDS = 1.0
POLL_SECONDS = 0.2
FLAGS = {"--action", "--date", "--race-id", "--database-profile", "--policy", "--model-config", "--out"}


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(json.dumps(value, sort_keys=True).encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_spool(spool):
    spool = Path(spool)
    for name in ("", *DIRECTORIES):
        directory = spool / name
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if any(p.is_symlink() for p in (directory, *directory.parents)):
            raise SystemExit("NATIVE206_SPOOL_SYMLINK")
        os.chmod(directory, 0o700)
    return spool


#: Must match ``native_spool206.NETWORK_KEYS`` (ops side): what the JRA HTTP client reads.
NETWORK_KEYS = (
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "all_proxy",
    "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
)


def service_environment():
    return {k: v for k, v in os.environ.items() if k.startswith("HORSERACING_") or k in NETWORK_KEYS}


def validate(request, *, profile, policy, model_config, environment, now_epoch):
    """The refusal reason, or ``None`` when the request is exactly a race refresh for this server."""
    if not isinstance(request, dict) or not isinstance(request.get("argv"), list):
        return "REQUEST_MALFORMED"
    if now_epoch - float(request.get("created_at_epoch", 0)) > MAX_REQUEST_AGE_SECONDS:
        return "REQUEST_TOO_OLD"
    if request.get("environment") != environment:
        return "ENVIRONMENT_DIFFERS"
    argv = request["argv"]
    if not all(isinstance(a, str) for a in argv) or argv.count("--send") != 1:
        return "ARGV_SHAPE"
    rest = [a for a in argv if a != "--send"]
    if len(rest) != 2 * len(FLAGS):
        return "ARGV_SHAPE"
    pairs = dict(zip(rest[::2], rest[1::2]))
    if set(pairs) != FLAGS or len(pairs) != len(FLAGS):
        return "ARGV_SHAPE"
    if pairs["--action"] != "refresh" or re.fullmatch(r"\d{12}", pairs["--race-id"]) is None:
        return "ARGV_NOT_RACE_REFRESH"
    try:
        dt.date.fromisoformat(pairs["--date"])
    except ValueError:
        return "ARGV_DATE"
    if (pairs["--database-profile"], pairs["--policy"], pairs["--model-config"]) != (
        str(profile), str(policy), str(model_config)
    ):
        return "ARGV_BINDING_DIFFERS"
    out = Path(pairs["--out"])
    if not (
        out.is_absolute()
        and out.parent.parent == OPS_OUTPUT
        and re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", out.parent.name)
        and re.fullmatch(r"[a-f0-9]{32}", out.name)
        and out.is_dir()
        and not any(p.is_symlink() for p in (out, *out.parents))
        and not any(out.iterdir())
    ):
        return "ARGV_OUTPUT_INVALID"
    return None


class Watchdog:
    """Exits the process if one request outlives ``seconds``. ``faulthandler`` arms a C thread that
    needs no GIL, so a C call that holds it (where SIGALRM and Python threads both stall) still ends."""

    def __init__(self, seconds, arm=None, cancel=None):
        self.seconds = seconds
        self.arm = arm or (lambda s: faulthandler.dump_traceback_later(s, exit=True, file=sys.stderr))
        self.cancel = cancel or faulthandler.cancel_dump_traceback_later

    def __enter__(self):
        self.arm(self.seconds)
        return self

    def __exit__(self, *_):
        self.cancel()


def run_service(service, argv):
    """``service.main`` as the old child process would have exited (its stdout to the log)."""
    try:
        with redirect_stdout(sys.stderr):
            return int(service.main(argv) or 0)
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1
    except Exception:
        return 1


class Server:
    def __init__(self, *, profile, policy, model_config, spool=SPOOL, clock=time.time,
                 monotonic=time.monotonic, sleep=time.sleep, service=None, today=None,
                 watchdog_seconds=WATCHDOG_SECONDS, watchdog=Watchdog, watch=None):
        self.profile, self.policy, self.model_config = profile, policy, model_config
        self.spool = prepare_spool(spool)
        self.clock, self.monotonic, self.sleep = clock, monotonic, sleep
        self.service = service
        self.environment = dict(os.environ)
        self.horseracing_environment = service_environment()
        self.state = {"in_request": False, "stop": False}
        self.today = today or (lambda: dt.datetime.now(R.JST).date())
        self._beat_at = None
        self.watchdog_seconds, self.watchdog = watchdog_seconds, watchdog
        self.watch = watch

    def heartbeat(self, state, request=None):
        self._beat_at = self.monotonic()
        _write(self.spool / "server.json", {
            "pid": os.getpid(),
            "state": state,
            "request": request,
            "at_epoch": self.clock(),
            "environment": self.horseracing_environment,
        })

    def warm(self):
        """Prime the history-proof memo for today; any failure only means a slower first click."""
        self.heartbeat("warming")
        try:
            from scripts.source_exclusive180 import manual as M

            policy, _ = M.strict_policy(self.policy)
            self.service.load_runtime(self.model_config, day=self.today(), policy=policy)
        except Exception:
            pass
        finally:
            R.restore_environment(self.environment)
            gc.collect()

    def next_request(self):
        names = sorted(p.name for p in (self.spool / "requests").glob("*.json"))
        for name in names:
            claimed = self.spool / "claimed" / name
            try:
                os.rename(self.spool / "requests" / name, claimed)
            except FileNotFoundError:
                continue  # withdrawn by ops meanwhile
            return claimed
        return None

    def serve(self, claimed):
        request_id = claimed.stem
        self.heartbeat("busy", request_id)
        try:
            request = json.loads(claimed.read_bytes()[:1_000_000])
        except (OSError, ValueError):
            request = None
        reason = validate(
            request, profile=self.profile, policy=self.policy, model_config=self.model_config,
            environment=self.horseracing_environment, now_epoch=self.clock(),
        )
        if reason is None and request.get("id") != request_id:
            reason = "REQUEST_ID_DIFFERS"
        if reason is None and self.watch is not None and self.watch.changed() is not None:
            # Loaded code is older than the disk: refuse (ops runs it fresh) and exit after this.
            reason = "SERVER_CODE_CHANGED"
            self.state["stop"] = True
        out = None
        if isinstance(request, dict) and isinstance(request.get("argv"), list) and "--out" in request["argv"]:
            index = request["argv"].index("--out") + 1
            out = request["argv"][index] if index < len(request["argv"]) else None
        record = {"id": request_id, "out": out, "pid": os.getpid(), "started_at_epoch": self.clock()}
        if reason is not None:
            _write(self.spool / "done" / claimed.name, {**record, "executed": False, "refused": reason})
            R._emit({"server206": "REFUSED", "request": request_id, "reason": reason})
            return
        R.clear_function_caches()
        R.restore_environment(self.environment)
        try:
            with self.watchdog(self.watchdog_seconds):
                returncode = run_service(self.service, request["argv"])
        finally:
            R.restore_environment(self.environment)
        record.update(executed=True, returncode=returncode, finished_at_epoch=self.clock())
        _write(self.spool / "done" / claimed.name, record)
        R._emit({
            "server206": "DONE", "request": request_id, "returncode": returncode,
            "seconds": round(record["finished_at_epoch"] - record["started_at_epoch"], 1),
            "history_proofs": dict(getattr(self.service, "HISTORY_PROOF_COUNTS", {})),
        })

    def loop(self, *, max_hours, max_rss_mb, max_requests=None, warm=True):
        watch = self.watch = R.SourceWatch()
        if watch.error is not None:
            R._emit({"server206": "EXIT", "reason": watch.error})
            return 0
        started_at, started_day = self.monotonic(), self.today()
        if warm:
            self.warm()
        R._emit({"server206": "STARTED", "watched_files": len(watch.files)})
        served = 0
        while True:
            reason = (
                ("DAY_CHANGED" if self.today() != started_day else None)
                or R.exit_reason(
                    watch, started_day=dt.datetime.now(R.JST).date(), started_at=started_at,
                    max_hours=max_hours, max_rss_mb=max_rss_mb, now=dt.datetime.now(dt.UTC),
                    monotonic=self.monotonic(),
                )
                or ("SIGTERM" if self.state["stop"] else None)
            )
            if reason is not None:
                self.heartbeat("stopped")
                R._emit({"server206": "EXIT", "reason": reason, "served": served})
                return 0
            # From the claim until ``done`` is published, SIGTERM waits (``in_request``): a claimed
            # request is never left unanswered, nor a finished run without its ``done``.
            self.state["in_request"] = True
            claimed = self.next_request()
            if claimed is None:
                self.state["in_request"] = False
                if self.state["stop"]:
                    continue
                if self._beat_at is None or self.monotonic() - self._beat_at >= HEARTBEAT_SECONDS:
                    self.heartbeat("idle")
                self.sleep(POLL_SECONDS)
                continue
            began_ns = time.time_ns()
            try:
                self.serve(claimed)
            finally:
                self.state["in_request"] = False
            served += 1
            gc.collect()
            late = watch.observe(since_ns=began_ns)
            if late is not None:
                self.heartbeat("stopped")
                R._emit({"server206": "EXIT", "reason": late, "served": served})
                return 0
            if max_requests is not None and served >= max_requests:
                return 0
            self.heartbeat("idle")


def run(*, profile, policy, model_config, max_hours, max_rss_mb, spool=SPOOL, max_requests=None):
    for name in R.EAGER:
        importlib.import_module(name)
    from scripts.source_exclusive180 import service

    if not hasattr(service, "enable_history_proof_memo"):
        R._emit({"server206": "EXIT", "reason": "PHASE1_SERVICE_PATCH_MISSING"})
        time.sleep(300)  # KeepAlive would otherwise restart it every ThrottleInterval
        return 0
    service.enable_history_proof_memo()
    server = Server(profile=profile, policy=policy, model_config=model_config, spool=spool,
                    service=service)

    def terminate(_number, _frame):
        if not server.state["in_request"]:
            server.heartbeat("stopped")
            raise SystemExit(0)
        server.state["stop"] = True

    signal.signal(signal.SIGTERM, terminate)
    return server.loop(max_hours=max_hours, max_rss_mb=max_rss_mb, max_requests=max_requests)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-profile", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--spool", type=Path, default=SPOOL)
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--max-rss-mb", type=float, default=6000.0)
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    sys.pycache_prefix = tempfile.mkdtemp(prefix="server206-no-pyc-")
    return run(
        profile=args.database_profile.absolute(), policy=args.policy.absolute(),
        model_config=args.model_config.absolute(), max_hours=args.max_hours,
        max_rss_mb=args.max_rss_mb, spool=args.spool,
    )


if __name__ == "__main__":
    raise SystemExit(main())
