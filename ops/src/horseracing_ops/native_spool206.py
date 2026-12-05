"""Spec 206 phase 1b: hand a manual race refresh to the resident native service. stdlib only.

``dispatch_claimed`` runs ``python -m scripts.source_exclusive180.service ... --out <dir>`` through a
``launch`` callable and then verifies ``<dir>/result.json`` and the receipts itself. ``launch`` here
has ``subprocess.run``'s signature. It hands the same argv to the resident server
(``scripts/native_refresh206/server.py``) only when that is provably equivalent, and otherwise runs
the subprocess exactly as before:

- the job is a manual click (``refresh_race`` with ``refresh_origin == "manual_ui"``; bulk and
  backfill refreshes keep the subprocess, so they never occupy the server ahead of a click);
- this thread takes the single hand-off slot (a non-blocking ``flock``): a concurrent click runs as
  a subprocess, in parallel, as before;
- the server's heartbeat is fresh and says ``idle``;
- the argv is a race refresh (``--action refresh --race-id``) and every ``HORSERACING_*`` variable of
  the child environment equals the server's own (policy, profile, contract, intervals, limiter).

Hand-off is by atomic renames in the spool. A request the server has not claimed within
``CLAIM_SECONDS`` is withdrawn by renaming it away; only if that rename wins does the subprocess
run, so a request is executed at most once. A request the server refuses before running it (its
``done`` says ``executed: false``) also falls back. After a claim there is no other fallback:
errors propagate and the job fails. The server enforces the time limit on itself (a watchdog exits
the process), so ops never signals a process by a recorded pid.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPOOL = ROOT / "artifacts/native-refresh206/spool"
SERVICE_MODULE = "scripts.source_exclusive180.service"
HEARTBEAT_FRESH_SECONDS = 5.0
CLAIM_SECONDS = 5.0
POLL_SECONDS = 0.2
DONE_GRACE_SECONDS = 30.0
DIRECTORIES = ("requests", "claimed", "done", "withdrawn")


def launcher_for(job):
    """``dispatch_claimed``'s ``launch`` for this job; ``None`` keeps ``subprocess.run``."""
    summary = getattr(job, "summary", None)
    manual = isinstance(summary, dict) and summary.get("refresh_origin") == "manual_ui"
    return launch if getattr(job, "job_type", None) == "refresh_race" and manual else None


def _read(path):
    with open(path, "rb") as stream:
        return json.loads(stream.read(1_000_000))


def _publish(path, value):
    """Write a new file atomically (never replaces an existing one)."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(json.dumps(value, sort_keys=True).encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # the request may already be published: never report that as a failure


#: Outside ``HORSERACING_*``, what the JRA HTTP client reads: a subprocess inherited these.
NETWORK_KEYS = (
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "all_proxy",
    "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
)


def service_environment(env):
    return {k: v for k, v in env.items() if k.startswith("HORSERACING_") or k in NETWORK_KEYS}


def request_for(command, env):
    """The request this command would be, or ``None`` when it is not a resident-eligible refresh."""
    if len(command) < 4 or command[1:3] != ["-m", SERVICE_MODULE]:
        return None
    argv = list(command[3:])
    if argv.count("--send") != 1 or argv.count("--action") != 1 or argv.count("--race-id") != 1:
        return None
    if argv[argv.index("--action") + 1 : argv.index("--action") + 2] != ["refresh"]:
        return None
    return {"argv": argv, "environment": service_environment(env)}


def _server(spool, now):
    try:
        heartbeat = _read(spool / "server.json")
    except (OSError, ValueError):
        return None
    try:
        fresh = now - float(heartbeat["at_epoch"]) <= HEARTBEAT_FRESH_SECONDS
    except (KeyError, TypeError, ValueError):
        return None
    return heartbeat if fresh else None


def _ineligible(server, request):
    """Why this request may not go to the server (``None`` when it may)."""
    if server is None:
        return "no_fresh_server"
    if server.get("state") != "idle" or not isinstance(server.get("pid"), int):
        return f"server_{server.get('state')}"
    theirs, ours = server.get("environment") or {}, request["environment"]
    if theirs != ours:
        keys = sorted(k for k in set(theirs) | set(ours) if theirs.get(k) != ours.get(k))
        return "environment_differs:" + ",".join(keys)  # names only, never values
    return None


def _note(spool, decision, **fields):
    """One line per decision, so a switch can be checked; never raises, never logs values."""
    try:
        line = json.dumps({"at": time.time(), "decision": decision, **fields}, sort_keys=True)
        fd = os.open(spool / "client.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "a") as stream:
            stream.write(line + "\n")
    except (OSError, ValueError):
        pass


def _slot(spool):
    """The one hand-off slot, or ``None`` when another thread or process holds it."""
    try:
        fd = os.open(spool / "slot.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def launch(command, *, cwd=None, env=None, timeout=None, spool=None, clock=time.time, sleep=time.sleep,
           run=subprocess.run, monotonic=None, **kwargs):
    def fallback():
        return run(command, cwd=cwd, env=env, timeout=timeout, **kwargs)

    spool = Path(spool or SPOOL)
    request = request_for(command, os.environ if env is None else env)
    if request is None:
        return fallback()
    slot = _slot(spool)
    if slot is None:
        _note(spool, "subprocess", reason="slot_busy")
        return fallback()
    try:
        return _hand_off(command, request, spool, timeout, clock, monotonic or time.monotonic, sleep, fallback)
    finally:
        os.close(slot)  # releases the flock


def _hand_off(command, request, spool, timeout, clock, monotonic, sleep, fallback):
    reason = _ineligible(_server(spool, clock()), request)
    if reason is not None:
        _note(spool, "subprocess", reason=reason)
        return fallback()
    request_id = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
    pending = spool / "requests" / f"{request_id}.json"
    try:
        _publish(pending, {**request, "id": request_id, "created_at_epoch": clock(), "timeout": timeout})
    except OSError:
        if not pending.exists() and not (spool / "claimed" / pending.name).exists():
            _note(spool, "subprocess", reason="request_unwritable")
            return fallback()
    # Waits use the monotonic clock: a wall-clock step must not end a run the server still owns.
    deadline = monotonic() + CLAIM_SECONDS
    while pending.exists() and monotonic() < deadline:
        sleep(POLL_SECONDS)
    try:
        os.rename(pending, spool / "withdrawn" / pending.name)
        withdrawn = True
    except FileNotFoundError:
        withdrawn = False  # claimed: from here on the server owns the run
    if withdrawn:
        _note(spool, "subprocess", reason="not_claimed", request=request_id)
        return fallback()  # never claimed: withdrawn, so the server can no longer run it
    done = spool / "done" / pending.name
    limit = monotonic() + (timeout if timeout is not None else 3600) + DONE_GRACE_SECONDS
    while not done.exists():
        if monotonic() >= limit:
            raise subprocess.TimeoutExpired(command, timeout)
        sleep(POLL_SECONDS)
    record = _read(done)
    out = request["argv"][request["argv"].index("--out") + 1]
    if record.get("id") != request_id or record.get("out") != out:
        raise RuntimeError("NATIVE_RESIDENT_RESULT_INVALID")
    if record.get("executed") is False and record.get("refused") is not None:
        _note(spool, "subprocess", reason="refused:" + str(record["refused"]), request=request_id)
        return fallback()
    returncode = record.get("returncode")
    if record.get("executed") is not True or not isinstance(returncode, int):
        raise RuntimeError("NATIVE_RESIDENT_RESULT_INVALID")
    _note(spool, "resident", request=request_id, returncode=returncode)
    return subprocess.CompletedProcess(command, returncode)
