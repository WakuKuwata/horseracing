"""Spec 209: run the existing previous-day forecast for all flat races of tomorrow's meeting.

Nothing here computes a forecast. Entries are imported by calling the existing service CLI
synchronously (``--action refresh`` on the previous day only imports entries), and each race is
submitted to the same ops endpoint as the detail page button, one job at a time.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from scripts.jrdb_morning184 import common as C

ROOT = Path(__file__).resolve().parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
OPS = "http://127.0.0.1:8001/ops/v1"
OUT = ROOT / "artifacts/eve-auto209"
PYTHON = ROOT / "live/.venv/bin/python"
SCHEMA = "eve-auto209-v1"

LATEST_START = dt.time(23, 30)
ENTRY_TIMEOUT = 3600
QUEUE_WAIT = 15 * 60
RUN_WAIT = 660
POLL = 5
SUBMIT_GAP = 5
# Spec 209: first + 2 retries + 1 update at most.
MAX_ATTEMPTS = 4
MAX_RETRIES = 2

WAITING_REASONS = frozenset({
    "HISTORY_SELECTED_ENTRY_RAW_MISSING",
    "EVE_PRIOR_RACES_IN_PROGRESS",
    "EVE_PRIOR_RESULTS_UNAVAILABLE",
    "SOURCE_SCHEDULED_HISTORY_MISSING",
})
CONFLICT_REASONS = frozenset({
    "AUTOMATION_ALREADY_ACTIVE",
    "HISTORY_CONFIG_CONCURRENTLY_CHANGED",
})
RETRY_REASONS = WAITING_REASONS | CONFLICT_REASONS
TERMINAL = frozenset({"succeeded", "skipped", "failed", "partial", "cancelled"})
OBSTACLE = frozenset({"障", "障害"})
ENV_KEYS = (
    "HORSERACING_SOURCE180_DATABASE_PROFILE",
    "HORSERACING_SOURCE_POLICY_PATH",
    "HORSERACING_SOURCE180_MODEL_CONFIG",
)


class Stop(Exception):
    """A reason code that ends this round without guessing."""


def round_for(now):
    """Wake/resume runs only the round for the current time, never a backlog."""
    t = now.astimezone(JST).time()
    if dt.time(19) <= t < dt.time(20):
        return "first"
    if dt.time(20) <= t < dt.time(21, 30):
        return "retry"
    if dt.time(21, 30) <= t < LATEST_START:
        return "update"
    return None


def target(now):
    return now.astimezone(JST).date() + dt.timedelta(days=1)


def eligible(day, policy, config):
    """Same gates as the morning job; any miss means zero requests."""
    calendar = config.get("official_calendar", {})
    if policy.get("collection_paused") is not False:
        return "COLLECTION_PAUSED"
    if day.isoformat() not in calendar.get("venues_by_day", {}):
        return "NO_MEETING"
    if day.isoformat() not in policy.get("capture_only_dates", []):
        return "MEETING_NOT_APPROVED"
    return None


def receipt_rows(config, day):
    """The registered previous-day entry receipt, verified by file sha."""
    meta = config.get("entry_receipts", {}).get(day.isoformat())
    if meta is None:
        return None
    path = Path(meta["path"])
    if not path.is_file() or C.file_sha(path) != meta["file_sha"]:
        raise Stop("EVE_AUTO_ENTRY_RECEIPT_CHANGED")
    receipt = json.loads(path.read_text())
    return {
        (row["race_id"], row["horse_id"], int(row["horse_number"]), row["track_type"])
        for row in receipt["native_rows"]
    }


def entries_ready(config, day, db_rows):
    """Registered receipt and database agree on (race, horse, number); track spelling differs."""
    rows = receipt_rows(config, day)
    return rows is not None and bool(rows) and {r[:3] for r in rows} == db_rows


def flat_races(rows):
    """Flat/obstacle comes from the JRDB receipt; the database has stored jumps as turf."""
    return sorted({race for race, _, _, track in rows if track not in OBSTACLE})


def child_env(env):
    child = {k: v for k, v in env.items() if k not in {"DATABASE_URL", "DATABASE_URL_OWNER", "VIRTUAL_ENV"}}
    child["HORSERACING_SOURCE_CONTRACT"] = "jrdb-jra-native180-v1"
    return child


def import_entries(day, env, out, now, *, launch=subprocess.run):
    """Synchronous previous-day entry import; never left in a queue that could run on race day."""
    deadline = dt.datetime.combine(now.astimezone(JST).date(), LATEST_START, JST)
    budget = int(min(ENTRY_TIMEOUT, (deadline - now).total_seconds()))
    if budget <= 60 or day != target(now):
        raise Stop("EVE_AUTO_ENTRY_WINDOW_CLOSED")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    command = [
        str(PYTHON), "-m", "scripts.source_exclusive180.service",
        "--action", "refresh", "--date", day.isoformat(),
        "--database-profile", env["HORSERACING_SOURCE180_DATABASE_PROFILE"],
        "--policy", env["HORSERACING_SOURCE_POLICY_PATH"],
        "--model-config", env["HORSERACING_SOURCE180_MODEL_CONFIG"],
        "--out", str(out), "--send",
    ]
    try:
        launch(command, cwd=str(ROOT), env=child_env(env), stdin=subprocess.DEVNULL,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=budget,
               check=False, start_new_session=True)
    except subprocess.TimeoutExpired:
        return {"status": "UNCONFIRMED", "reason": "EVE_AUTO_ENTRY_TIMEOUT"}
    path = out / "result.json"
    if not path.is_file():
        return {"status": "UNCONFIRMED", "reason": "EVE_AUTO_ENTRY_RESULT_MISSING"}
    result = json.loads(path.read_text())
    if result.get("status") == "NATIVE_DAY_ENTRIES_READY":
        return {"status": "READY"}
    reasons = result.get("reasons") or ["EVE_AUTO_ENTRY_NOT_READY"]
    if result.get("business_write_state") == "NOT_STARTED":
        return {"status": "NOT_READY", "reason": reasons[0]}
    return {"status": "UNCONFIRMED", "reason": reasons[0]}


class Ops:
    """The same ops endpoints the detail page uses."""

    def __init__(self, base=OPS, opener=urllib.request.urlopen):
        self.base, self.opener = base, opener

    def _call(self, method, path):
        request = urllib.request.Request(self.base + path, method=method, data=b"" if method == "POST" else None)
        try:
            with self.opener(request, timeout=30) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                body = json.loads(error.read())
            except ValueError:
                body = {}
            raise Stop(str(body.get("code") or f"OPS_HTTP_{error.code}")) from None
        except (urllib.error.URLError, OSError, ValueError):
            raise Stop("EVE_AUTO_OPS_UNREACHABLE") from None

    def submit(self, race_id):
        return self._call("POST", f"/races/{race_id}/eve-forecast")

    def job(self, job_id):
        return self._call("GET", f"/jobs/{job_id}")


def due(state, races, name):
    """Races this round submits, with the attempt caps of spec 209."""
    chosen = []
    for race in races:
        attempts = state["races"].get(race, {}).get("attempts", [])
        if len(attempts) >= MAX_ATTEMPTS:
            continue
        last = attempts[-1] if attempts else None
        if last is None:
            chosen.append(race)
        elif last.get("status") is None:
            chosen.append(race)  # Resume: reconcile the unfinished attempt first.
        elif name == "update":
            if not any(a["round"] == "update" for a in attempts):
                chosen.append(race)
        elif last["status"] == "skipped" and last.get("reason") in RETRY_REASONS:
            if sum(a["round"] == "retry" for a in attempts) < MAX_RETRIES:
                chosen.append(race)
    return chosen


class Runner:
    def __init__(self, day, name, *, ops, clock, sleep=time.sleep, root=OUT):
        self.day, self.name, self.ops, self.clock, self.sleep = day, name, ops, clock, sleep
        self.folder = root / day.isoformat()
        path = self.folder / "state.json"
        self.state = json.loads(path.read_text()) if path.is_file() else {
            "schema_version": SCHEMA, "race_date": day.isoformat(), "races": {}, "entries": [],
        }

    def save(self):
        C.write(self.folder / "state.json", self.state)

    def open_window(self):
        now = self.clock()
        return target(now) == self.day and round_for(now) is not None

    def wait(self, job_id):
        started = self.clock()
        running_since = None
        while True:
            job = self.ops.job(job_id)
            status = job.get("status")
            if status in TERMINAL:
                return status, job.get("reason")
            now = self.clock()
            if status == "running":
                running_since = running_since or now
                if (now - running_since).total_seconds() > RUN_WAIT:
                    return None, "EVE_AUTO_RUN_TIMEOUT"
            elif (now - started).total_seconds() > QUEUE_WAIT:
                return None, "EVE_AUTO_QUEUE_TIMEOUT"
            self.sleep(POLL)

    def race(self, race_id):
        attempts = self.state["races"].setdefault(race_id, {"attempts": []})["attempts"]
        if attempts and attempts[-1].get("status") is None and attempts[-1].get("job_id"):
            attempt = attempts[-1]  # Resume waiting on the job already accepted.
        else:
            if attempts and attempts[-1].get("status") is None:
                attempts[-1].update(status="unconfirmed", reason="EVE_AUTO_POST_UNCONFIRMED")
            attempt = {"round": self.name, "intent_at": self.clock().isoformat(), "job_id": None, "status": None}
            attempts.append(attempt)
            self.save()
            accepted = self.ops.submit(race_id)
            attempt.update(job_id=str(accepted["job_id"]), reused=bool(accepted.get("reused")))
            self.save()
        status, reason = self.wait(attempt["job_id"])
        attempt.update(status=status or "unconfirmed", reason=reason, finished_at=self.clock().isoformat())
        self.save()
        return attempt

    def run(self, races):
        done = []
        for race_id in due(self.state, races, self.name):
            if not self.open_window():
                done.append({"race_id": race_id, "status": "not_started", "reason": "EVE_AUTO_WINDOW_CLOSED"})
                break
            attempt = self.race(race_id)
            done.append({"race_id": race_id, "status": attempt["status"], "reason": attempt.get("reason")})
            if attempt.get("reason") in {"EVE_AUTO_QUEUE_TIMEOUT", "EVE_AUTO_RUN_TIMEOUT"}:
                break  # Do not pile jobs onto a stalled worker.
            self.sleep(SUBMIT_GAP)
        return done


def _db_rows(env, day):
    from horseracing_db.models import Race, RaceHorse
    from sqlalchemy import select

    from scripts.source_exclusive180 import manual, service

    profile = manual.read_profile(env["HORSERACING_SOURCE180_DATABASE_PROFILE"])
    with service.bound_session(profile, read_only=True) as session:
        rows = session.execute(
            select(Race.race_id, RaceHorse.horse_id, RaceHorse.horse_number)
            .join(RaceHorse, RaceHorse.race_id == Race.race_id)
            .where(Race.race_date == day)
        ).all()
    return {(r, h, int(n)) for r, h, n in rows if n is not None}


def tick(*, send, env=None, clock=lambda: dt.datetime.now(dt.UTC), ops=None,
         launch=subprocess.run, db_rows=_db_rows, sleep=time.sleep, root=OUT):
    env = dict(os.environ if env is None else env)
    now = clock()
    day, name = target(now), round_for(now)
    summary = {"schema_version": SCHEMA, "observed_at": now.isoformat(), "race_date": day.isoformat(), "round": name}
    if name is None:
        return {**summary, "status": "OUTSIDE_WINDOW"}
    missing = [key for key in ENV_KEYS if not env.get(key)]
    if missing:
        return {**summary, "status": "NOT_READY", "reason": "EVE_AUTO_ENVIRONMENT_INCOMPLETE"}
    from scripts.source_exclusive180 import manual

    policy, _ = manual.strict_policy(env["HORSERACING_SOURCE_POLICY_PATH"])
    config = json.loads(Path(env["HORSERACING_SOURCE180_MODEL_CONFIG"]).read_text())
    blocked = eligible(day, policy, config)
    if blocked:
        return {**summary, "status": "NO_EVE_TARGET", "reason": blocked}
    if not send:
        return {**summary, "status": "PLAN_ONLY"}
    folder = root / day.isoformat()
    with C.lock(folder / "run.lock"):
        runner = Runner(day, name, ops=ops or Ops(), clock=clock, sleep=sleep, root=root)
        try:
            if any(e.get("status") == "UNCONFIRMED" for e in runner.state["entries"]):
                raise Stop("EVE_AUTO_ENTRY_COMMIT_UNCONFIRMED")
            rows = db_rows(env, day)
            if not entries_ready(config, day, rows):
                stamp = now.astimezone(JST).strftime("%H%M%S")
                result = import_entries(day, env, folder / "entries" / f"{name}-{stamp}", now, launch=launch)
                runner.state["entries"].append({"round": name, "at": now.isoformat(), **result})
                runner.save()
                if result["status"] != "READY":
                    raise Stop(result["reason"])
                config = json.loads(Path(env["HORSERACING_SOURCE180_MODEL_CONFIG"]).read_text())
                rows = db_rows(env, day)
                if not entries_ready(config, day, rows):
                    raise Stop("EVE_AUTO_ENTRIES_DIFFER_FROM_DATABASE")
            races = flat_races(receipt_rows(config, day))
            results = runner.run(races)
            report = {**summary, "status": "DONE", "flat_races": len(races), "results": results}
        except Stop as error:
            report = {**summary, "status": "STOPPED", "reason": str(error)}
        except C.AutomationNotReady as error:
            report = {**summary, "status": "STOPPED", "reason": C.safe_reason(error)}
        report["finished_at"] = clock().isoformat()
        stamp = now.astimezone(JST).strftime("%H%M%S")
        C.write(folder / "rounds" / f"{name}-{stamp}.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = tick(send=args.send)
    except Exception as error:  # noqa: BLE001 — launchd boundary reports a scrubbed reason only.
        report = {"status": "STOPPED", "reason": C.safe_reason(error)}
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
