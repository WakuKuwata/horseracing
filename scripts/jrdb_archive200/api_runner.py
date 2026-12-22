"""Schedule JRDB-API raw snapshots, range backfill, and master collection."""

from __future__ import annotations

import argparse
import calendar as month_calendar
import datetime as dt
import json
import os
from pathlib import Path
import sqlite3

import httpx
from scripts.jrdb_morning184 import common

from . import api_catalog as catalog, api_client as client, api_queue as queue, runner

BASE = runner.BASE
PROFILE = runner.ROOT / "config/.env.jrdb-api"
JST = runner.JST
MAX_PER_DAY = 72
BACKFILL_SLOT = "historical-month-window"


def _history_months(first, through, span):
    start = first
    while start <= through:
        end = min(
            through,
            start + dt.timedelta(days=span - 1),
            start.replace(day=month_calendar.monthrange(start.year, start.month)[1]),
        )
        yield start, end
        start = end + dt.timedelta(days=1)


def _add_range(conn, endpoint, start, end):
    queue.add(
        conn,
        endpoint,
        "history",
        catalog.history_body(endpoint, start, end),
        BACKFILL_SLOT,
        start=start,
        end=end,
    )


def _seed_history(conn, today, official):
    closed = today.replace(day=1) - dt.timedelta(days=1)
    stamp = closed.isoformat()
    if queue.get_control(conn, "closed_month_through") != stamp:
        for name, endpoint in catalog.HISTORY.items():
            for start, end in _history_months(
                endpoint.first_date, closed, endpoint.span_days
            ):
                _add_range(conn, name, start, end)
        queue.set_control(conn, "closed_month_through", stamp)
    settled_cutoff = today - dt.timedelta(days=7)
    for value in official["venues_by_day"]:
        day = dt.date.fromisoformat(value)
        if closed < day <= settled_cutoff:
            for endpoint in catalog.HISTORY:
                _add_range(conn, endpoint, day, day)


def _current_slots(config, now):
    today, hour = now.date(), now.hour
    race_days = config["official_calendar"]["venues_by_day"]
    morning_types = tuple(
        ep for ep in catalog.CURRENT if ep not in {"tpd", "tpd_gear", "tse", "thj"}
    )
    slots = []
    if 19 <= hour < 23 and str(today + dt.timedelta(days=1)) in race_days:
        slots.append((today + dt.timedelta(days=1), "prior-evening", morning_types))
    if str(today) not in race_days:
        return slots
    if 7 <= hour < 9:
        slots.append((today, "meeting-morning", morning_types))
    if 9 <= hour < 18:
        posts = runner.latest_posts(config, now)
        due = [
            post for post in posts.values() if 5 <= runner.minutes_to(post, now) <= 13
        ]
        if due:
            slots.append(
                (today, f"before-post-{min(due).isoformat()}", ("tpd", "tpd_gear"))
            )
    if 18 <= hour < 23:
        slots.append(
            (today, "meeting-evening", ("tse", "thj", "tpd", "tpd_gear", "tka"))
        )
    return slots


def _next_job(conn, config, now, attempts, *, history_only=False):
    with conn:
        queue.recover(conn, now)
        job_ids = []
        slots = [] if history_only else _current_slots(config, now)
        for day, phase, endpoints in slots:
            for endpoint in endpoints:
                job_ids.append(
                    queue.add(
                        conn,
                        endpoint,
                        "current",
                        catalog.current_body(endpoint, day),
                        phase,
                        start=day,
                        end=day,
                    )
                )
        if not history_only and runner.historical_window(
            now, config["official_calendar"]
        ):
            for endpoint in ("mjk", "mtn"):
                week = now.date().isocalendar()
                job_ids.append(
                    queue.add(conn, endpoint, "master", {}, f"{week.year}-W{week.week}")
                )
        for job_id in job_ids:
            job = conn.execute(
                "SELECT * FROM jobs WHERE job_id=? AND status='PENDING'", (job_id,)
            ).fetchone()
            if job:
                return job
        if not runner.historical_window(now, config["official_calendar"]):
            return None
        _seed_history(conn, now.date(), config["official_calendar"])
        if not history_only and attempts % 8 == 0:
            master = conn.execute(
                "SELECT * FROM jobs WHERE endpoint='muk' AND status='PENDING' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if master:
                return master
        return conn.execute(
            "SELECT * FROM jobs WHERE scope='history' AND status='PENDING' "
            "ORDER BY end_day DESC, endpoint, start_day DESC LIMIT 1"
        ).fetchone()


def _next_limited_job(conn, config, now):
    if not runner.historical_window(now, config["official_calendar"]):
        return None
    # Free access ignores the requested dates. Keep one raw sample per endpoint
    # and published free period instead of replaying equivalent monthly requests.
    sampled = (
        set(queue.get_control(conn, "limited_sampled_endpoints") or [])
        if queue.get_control(conn, "limited_sample_year") == now.year
        else set()
    )
    day = dt.date(now.year - 2, 1, 1)
    with conn:
        for endpoint in sorted(set(catalog.HISTORY) - sampled):
            job_id = queue.add(
                conn,
                endpoint,
                "history",
                catalog.history_body(endpoint, day, day),
                f"limited-plan-{now.year}",
            )
            job = conn.execute(
                "SELECT * FROM jobs WHERE job_id=? AND status='PENDING'", (job_id,)
            ).fetchone()
            if job:
                return job
    return None


def _split(conn, job):
    if job["scope"] != "history" or job["start_day"] == job["end_day"]:
        return False
    start, end = (dt.date.fromisoformat(job[key]) for key in ("start_day", "end_day"))
    for part_start, part_end in catalog.split_history(job["endpoint"], start, end):
        _add_range(conn, job["endpoint"], part_start, part_end)
    return True


def _finish_job(conn, job, profile, now, *, now_clock, transport=None):
    attempt = queue.reserve(conn, job, now)
    try:
        receipt, rows, retry_at = client.capture(
            job, profile, BASE / "api/raw", now_clock, transport=transport
        )
    except httpx.TransportError:
        with conn:
            state = "NEEDS_SPLIT" if _split(conn, job) else "ERROR"
            queue.finish(conn, job, attempt, state)
        return state
    with conn:
        state = receipt["status"]
        if state == "RATE_LIMITED":
            queue.finish(conn, job, attempt, "PENDING", receipt, retry_at=retry_at)
            queue.set_control(conn, "retry_after", retry_at.isoformat())
            return state
        if (
            state == "ACCESS_REFUSED"
            and receipt["http_status"] == 403
            and job["scope"] != "history"
        ):
            # A 403 on paid-only endpoints does not grant or rule out history access.
            queue.set_control(conn, "paid_only_profile_revision", profile.revision)
        elif state in {"ACCESS_REFUSED", "RESPONSE_CONTAINS_CREDENTIAL"}:
            queue.set_control(conn, "blocked_profile_revision", profile.revision)
        if receipt["membership_tier"] == "free members":
            same_period = (
                queue.get_control(conn, "limited_profile_revision") == profile.revision
                and queue.get_control(conn, "limited_sample_year") == now.year
            )
            sampled = (
                set(queue.get_control(conn, "limited_sampled_endpoints") or [])
                if same_period
                else set()
            )
            queue.set_control(conn, "limited_profile_revision", profile.revision)
            queue.set_control(conn, "limited_sample_year", now.year)
            queue.set_control(
                conn, "limited_sampled_endpoints", sorted(sampled | {job["endpoint"]})
            )
        if state == "PARTIAL" or receipt["http_status"] in {500, 502, 504}:
            if _split(conn, job):
                state = "NEEDS_SPLIT"
        if state == "COMPLETE":
            for endpoint, body in catalog.master_targets(job["endpoint"], rows):
                if endpoint == "muk":
                    queue.add(conn, endpoint, "master", body, "observed-id")
        queue.finish(conn, job, attempt, state, receipt)
    return state


def _status(conn, state, now):
    attempts, _ = queue.attempts_today(conn, now)
    return {
        "status": state,
        "observed_at": now.isoformat(),
        "attempts_today": attempts,
        "jobs": queue.counts(conn),
    }


def _tick(conn, *, send, now_clock, transport=None):
    now = runner.local_time(now_clock())
    profile = client.load_profile(PROFILE)
    if profile is None:
        return _status(conn, "WAITING_FOR_API_KEYS", now)
    if queue.get_control(conn, "blocked_profile_revision") == profile.revision:
        return _status(conn, "API_ACCESS_BLOCKED", now)
    if queue.get_control(conn, "blocked_profile_revision") is not None:
        with conn:
            conn.execute(
                "UPDATE jobs SET status='PENDING' WHERE status='ACCESS_REFUSED'"
            )
            queue.set_control(conn, "blocked_profile_revision", None)
    retry = queue.get_control(conn, "retry_after")
    if retry and now < dt.datetime.fromisoformat(retry):
        return _status(conn, "API_RATE_COOLDOWN", now)
    settings, config, _ = common.load_settings(runner.SETTINGS)
    runner.allow_policy(Path(settings["policy_path"]))
    attempts, last = queue.attempts_today(conn, now)
    if (
        attempts >= MAX_PER_DAY
        or last
        and now - dt.datetime.fromisoformat(last) < dt.timedelta(minutes=1)
    ):
        return _status(conn, "WAITING_FOR_NEXT_SLOT", now)
    limited = queue.get_control(conn, "limited_profile_revision") == profile.revision
    if limited:
        job = _next_limited_job(conn, config, now)
        if not job:
            return _status(conn, "API_HISTORY_PLAN_LIMITED", now)
    else:
        history_only = (
            queue.get_control(conn, "paid_only_profile_revision") == profile.revision
        )
        job = _next_job(conn, config, now, attempts, history_only=history_only)
    if not job or not send:
        return _status(conn, "PLAN_READY" if job else "WAITING_FOR_NEXT_SLOT", now)
    free = os.statvfs(BASE)
    if free.f_bavail * free.f_frsize < runner.MIN_FREE_BYTES:
        raise ValueError("API_ARCHIVE_DISK_SPACE_TOO_LOW")
    return _status(
        conn,
        _finish_job(conn, job, profile, now, now_clock=now_clock, transport=transport),
        now,
    )


def tick(*, send=False, now_clock=runner.clock, transport=None):
    os.umask(0o077)
    if any(path.is_symlink() for path in (BASE, *BASE.parents)):
        raise ValueError("API_ARCHIVE_ROOT_MUST_BE_PRIVATE")
    BASE.mkdir(mode=0o700, exist_ok=True)
    database = BASE / "api-jobs.sqlite3"
    if (
        database.is_symlink()
        or BASE.stat().st_mode & 0o077
        or BASE.stat().st_uid != os.getuid()
    ):
        raise ValueError("API_ARCHIVE_ROOT_MUST_BE_PRIVATE")
    try:
        with common.lock(BASE / "api.lock"), queue.connect(database) as conn:
            result = _tick(conn, send=send, now_clock=now_clock, transport=transport)
            if send:
                common.write(
                    BASE / "api-latest.json", common.seal(result, "status_sha")
                )
            return result
    except common.AutomationNotReady as error:
        if str(error) == "AUTOMATION_ALREADY_ACTIVE":
            return {"status": "API_ALREADY_RUNNING"}
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    try:
        summary = tick(send=args.send)
    except (OSError, sqlite3.Error, ValueError, RuntimeError):
        print(json.dumps({"status": "API_LOCAL_CHECK_FAILED"}))
        raise SystemExit(2) from None
    if not args.send or summary["status"] not in {
        "API_ALREADY_RUNNING",
        "WAITING_FOR_API_KEYS",
        "WAITING_FOR_NEXT_SLOT",
        "API_RATE_COOLDOWN",
        "API_HISTORY_PLAN_LIMITED",
    }:
        print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
