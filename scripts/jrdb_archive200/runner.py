"""Continuously archive member originals without writing to the racing database."""

from __future__ import annotations

import argparse
from contextlib import closing
import datetime as dt
import fcntl
import io
import json
import os
from pathlib import Path
import re
import zipfile

import httpx
from horseracing_scrape.fetch import FetchError, FetchRefused
from horseracing_scrape.jrdb.errors import JrdbNotFound, JrdbStartupRefused
from horseracing_scrape.jrdb.fetch import (
    JrdbFetcher,
    TIMEOUT_S,
    USER_AGENT,
    url_tyokuzen,
)
from horseracing_scrape.jrdb.policy import read_policy, validate_startup
from horseracing_scrape.jrdb.request_gate import RequestGate
from scripts.jrdb179_forward.capture import _credentials, _quiet_http_logs
from scripts.jrdb_morning184 import common, scheduler

from . import catalog, queue
from .store import ArchiveStore

ROOT = common.ROOT
BASE = ROOT / "artifacts/jrdb-archive200"
# Use the same active configuration as the daily morning scheduler and the
# 10:00 prediction job. The original configuration predates their code pins.
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"
JST = dt.timezone(dt.timedelta(hours=9))
RECENT_INDEX = "https://jrdb.com/member/data/index.html"
MAX_REQUESTS_PER_DAY = 72
MIN_INTERVAL = dt.timedelta(seconds=60)
MIN_FREE_BYTES = 5 * 1024**3
MORNING_REQUIRED = frozenset({"BAC", "KYI", "UKC", "CYB", "CHA"})
MORNING_SLOT_OFFSETS = (90, 60, 30, 15, 5)


def clock():
    return dt.datetime.now(dt.UTC)


def local_time(value):
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("ARCHIVE_AWARE_CLOCK_REQUIRED")
    return value.astimezone(JST)


def historical_window(now, calendar):
    day = now.date().isoformat()
    return (
        now.weekday() < 5
        and calendar["coverage_from"] <= day <= calendar["coverage_through"]
        and day not in calendar["venues_by_day"]
        and 10 <= now.hour < 23
    )


def general_window(now, calendar):
    return historical_window(now, calendar) or 19 <= now.hour < 23


def latest_posts(config, now):
    return scheduler.registered_races(config, now.date())


def minutes_to(post, now):
    return (post - now).total_seconds() / 60


def morning_required_complete(now):
    """Let the five mandatory morning originals finish before optional requests."""
    root = ROOT / "artifacts/jrdb-morning184/runs" / now.date().isoformat() / "morning"
    try:
        state = common.sealed(common.read(root / "pipeline-state.json"), "state_sha")
        path = Path(state["collection_path"])
        if not (state.get("day") == now.date().isoformat() and path.is_absolute()
                and path.parent.parent == root and path.name == "capture-result.json"
                and (path.parent.name == "collector" or re.fullmatch(r"collector-resume-[0-9]{4}", path.parent.name))
                and not any(part.is_symlink() for part in (path, *path.parents))
                and common.file_sha(path) == state["collection_file_sha"]):
            return False
        result = common.sealed(common.read(path), "result_sha")
        completed = dt.datetime.fromisoformat(result["completed_at"])
        return (completed.tzinfo is not None and completed <= now
                and result.get("day") == now.date().isoformat() and result.get("status") == "COMPLETE"
                and result.get("missing_kinds") == [] and not result.get("terminal_blocked")
                and set(result.get("request_order", [])) == MORNING_REQUIRED)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def morning_window(now, config):
    """Optional daily files only after required capture and outside every race slot."""
    if not (dt.time(7, 40) <= now.timetz().replace(tzinfo=None) < dt.time(8)
            and now.date().isoformat() in config["official_calendar"]["venues_by_day"]
            and morning_required_complete(now)):
        return False
    posts = latest_posts(config, now)
    if not posts:
        return False
    return not any(abs(minutes_to(post, now) - offset) <= 3
                   for post in posts.values() for offset in MORNING_SLOT_OFFSETS)


def morning_job(connection, config, now):
    """Refresh only discovered current-day types once; raw archive, not model input."""
    if not morning_window(now, config):
        return None
    day = now.date().isoformat()
    rows = connection.execute(
        "SELECT * FROM targets WHERE day=? AND variant='daily' ORDER BY kind, "
        "CASE WHEN lower(url) LIKE '%.zip' THEN 0 ELSE 1 END, url", (day,),
    )
    for row in rows:
        kind = row["kind"]
        if kind in MORNING_REQUIRED:
            continue
        slot = f"morning8/{day}/{kind}"
        if not queue.slot_attempted(connection, slot):
            return (catalog.classify(row["url"], now.date()), slot,
                    {"purpose": "morning_original_refresh", "content_status": "UNCLASSIFIED_RAW",
                     "prediction_input": False, "day": day, "kind": kind})
    return None


def morning_coverage(connection, day):
    """Describe catalogued extra types without exposing URLs or asserting content completeness."""
    grouped = {}
    for row in connection.execute(
        "SELECT kind,last_success FROM targets WHERE day=? AND variant='daily' ORDER BY kind", (day,),
    ):
        kind = row["kind"]
        if kind in MORNING_REQUIRED:
            continue
        previous = grouped.setdefault(kind, {"prior_or_latest_capture_at": None, "morning_outcome": None,
                                              "content_status": "UNVERIFIED_RAW"})
        if row["last_success"] and (previous["prior_or_latest_capture_at"] is None
                                     or row["last_success"] > previous["prior_or_latest_capture_at"]):
            previous["prior_or_latest_capture_at"] = row["last_success"]
    for row in connection.execute("SELECT slot,outcome FROM attempts WHERE slot LIKE ?", (f"morning8/{day}/%",)):
        kind = row["slot"].rsplit("/", 1)[-1]
        if kind in grouped:
            grouped[kind]["morning_outcome"] = row["outcome"]
    for entry in grouped.values():
        outcome = entry["morning_outcome"]
        if outcome == "CAPTURED":
            entry["state"] = "RECEIVED_UNVERIFIED"
        elif outcome == "NOT_LISTED_AT_SOURCE":
            entry["state"] = "NOT_LISTED_AT_FETCH"
        elif outcome == "STARTED":
            entry["state"] = "STARTED_UNCONFIRMED"
        elif outcome:
            entry["state"] = "ATTEMPT_FAILED"
        elif entry["prior_or_latest_capture_at"]:
            entry["state"] = "PRIOR_CAPTURE_NOT_REFRESHED"
        else:
            entry["state"] = "NOT_ATTEMPTED"
    return {"day": day, "catalogued_types": len(grouped), "types": grouped,
            "catalog_completeness_proven": False, "prediction_input": False}


def intraday_job(connection, config, now):
    if now.date().isoformat() not in config["official_calendar"]["venues_by_day"]:
        return None
    posts = latest_posts(config, now)
    due = [
        (post, rid) for rid, post in posts.items() if 8 <= minutes_to(post, now) <= 12
    ]
    if not due:
        return None
    # Leave the production quote slots free, including other venues' races.
    if any(
        4 <= minutes_to(post, now) <= 6 or 14 <= minutes_to(post, now) <= 16
        for post in posts.values()
    ):
        return None
    variants = [catalog.classify(url_tyokuzen(now.date()), now.date())]
    for row in connection.execute(
        "SELECT url FROM targets WHERE day=? AND variant LIKE 'venue_%' ORDER BY url",
        (now.date().isoformat(),),
    ):
        variants.append(catalog.classify(row["url"], now.date()))
    for post, rid in sorted(due):
        for target in variants:
            slot = f"{now.date()}/{post.isoformat()}/{target.variant}"
            if not queue.slot_attempted(connection, slot):
                return (
                    target,
                    slot,
                    {"registered_race_id": rid, "planned_post_time": post.isoformat()},
                )
    return None


def _priority(row, now, history_open, *, archive_turn=False, index_turn=False):
    variant = row["variant"]
    target_day = dt.date.fromisoformat(row["day"]) if row["day"] else None
    waited = queue.age(row, now)
    if variant == "index":
        if row["url"] == RECENT_INDEX:
            return (0,) if waited >= dt.timedelta(hours=6) else None
        if history_open and waited >= dt.timedelta(days=14):
            return (
                1 if row["url"] in catalog.SEED_INDEXES else 2 if index_turn else 6,
                row["last_attempt"] or "",
            )
        return None
    if variant == "archive":
        if history_open and waited >= dt.timedelta(days=21) and not row["last_success"]:
            return (
                2 if archive_turn else 5,
                row["kind"] not in {"SKB", "TYB"},
                -(row["year"] or 0),
                row["last_attempt"] or "",
            )
        return None
    if variant != "daily" or target_day is None:
        return None
    age_days = (now.date() - target_day).days
    if -10 <= age_days <= 10:
        if waited < dt.timedelta(hours=10):
            return None
        if row["last_success"]:
            # SED/SEC and their companion data can change when the formal edition arrives.
            thursday = target_day + dt.timedelta(
                days=(3 - target_day.weekday()) % 7 or 7
            )
            review_at = dt.datetime.combine(thursday, dt.time(17), JST)
            prior = dt.datetime.fromisoformat(row["last_success"])
            if row["kind"] not in {"SED", "SEC", "SKB"} or not prior < review_at <= now:
                return None
        return (4, abs(age_days), row["last_attempt"] or "")
    if (
        history_open
        and age_days > 10
        and not row["last_success"]
        and waited >= dt.timedelta(days=30)
    ):
        return (
            3 if row["known_pack_gap"] else 7,
            row["last_attempt"] or "",
            -target_day.toordinal(),
        )
    return None


def file_job(connection, calendar, now):
    if not general_window(now, calendar):
        return None
    history_open = historical_window(now, calendar)
    # Reserve weekday slots so continuous new releases cannot starve the backfill.
    next_attempt = queue.attempted_today(connection, now) + 1 if history_open else 1
    archive_turn = next_attempt % 3 == 0
    index_turn = not archive_turn and next_attempt % 7 == 0
    best = None
    for row in connection.execute(
        "SELECT targets.*, year_pack_gaps.url IS NOT NULL AS known_pack_gap "
        "FROM targets LEFT JOIN year_pack_gaps USING(url)"
    ):
        priority = _priority(
            row, now, history_open, archive_turn=archive_turn, index_turn=index_turn
        )
        if priority is None:
            continue
        key = (*priority, row["url"])
        if best is None or key < best[0]:
            best = (key, row["url"])
    if best is None:
        return None
    return catalog.classify(best[1], now.date()), None, {}


def allow_policy(path):
    policy = read_policy(path)
    if (
        policy.get("collection_paused") is not False
        or policy.get("jrdb_enabled") is not True
        or "jrdb" not in policy.get("allowed_sources", ())
        or policy.get("shared_limiter_enabled") is not True
    ):
        raise RuntimeError("ARCHIVE_POLICY_PAUSED")


class ArchiveGate(RequestGate):
    """The same owner lock and request ledger, with catalog-aware URL validation."""

    def __init__(self, *, policy_path, target, calendar, config, env, now_clock):
        meeting_days = {dt.date.fromisoformat(day) for day in calendar["venues_by_day"]}
        super().__init__(
            ROOT / "artifacts/jrdb/control",
            policy_path,
            owner_root=ROOT,
            clock=now_clock,
            env=env,
            race_days=meeting_days,
        )
        self.target = target
        self.calendar = calendar
        self.config = config

    def _policy(self, method, url, requested_interval):
        now = local_time(self.clock())
        if (
            method != "GET"
            or url != self.target.url
            or catalog.classify(url, now.date()) != self.target
        ):
            raise RuntimeError("ARCHIVE_UNREGISTERED_TARGET")
        if self.target.variant == "intraday" or self.target.variant.startswith(
            "venue_"
        ):
            posts = [
                minutes_to(post, now)
                for post in latest_posts(self.config, now).values()
            ]
            if self.target.day != now.date() or not any(
                7 <= value <= 12 for value in posts
            ):
                raise RuntimeError("ARCHIVE_INTRADAY_WINDOW_CLOSED")
            if any(4 <= value <= 6 or 14 <= value <= 16 for value in posts):
                raise RuntimeError("ARCHIVE_PRODUCTION_SLOT_RESERVED")
        elif self.target.variant == "daily" and self.target.day == now.date() and self.target.kind not in MORNING_REQUIRED and morning_window(now, self.config):
            pass
        elif not general_window(now, self.calendar):
            raise RuntimeError("ARCHIVE_WINDOW_CLOSED")
        elif self.target.variant in {"archive", "index"} and url != RECENT_INDEX:
            if not historical_window(now, self.calendar):
                raise RuntimeError("ARCHIVE_HISTORY_WINDOW_CLOSED")
        allow_policy(self.policy_path)
        result = validate_startup(
            policy_path=self.policy_path,
            env=self.env,
            needs_credentials=False,
            is_archive=self.target.variant == "archive"
            or bool(self.target.year and self.target.year < now.year),
            now_jst=now,
            db_race_days=self.race_days,
        )
        return max(5.0, result.interval_s, requested_interval)


def _valid_format(target, raw):
    if target.variant == "index":
        return bool(raw) and raw.lstrip().startswith(b"<")
    suffix = Path(target.url).suffix.lower()
    if suffix == ".zip":
        return zipfile.is_zipfile(io.BytesIO(raw))
    if suffix == ".lzh":
        return len(raw) > 7 and raw[2:5] == b"-lh"
    if suffix == ".txt":
        return bool(raw) and not raw.lstrip().startswith(b"<")
    return False


def _collect(connection, archive, selected, *, policy_path, config, now_clock):
    target, slot, context = selected
    now = local_time(now_clock())
    startup, env = _credentials(policy_path, now_clock)
    gate = ArchiveGate(
        policy_path=policy_path,
        target=target,
        calendar=config["official_calendar"],
        config=config,
        env=env,
        now_clock=now_clock,
    )
    request_id = queue.begin(connection, target, now, slot=slot, context=context)
    try:
        timeout = 15.0 if slot else TIMEOUT_S
        with (
            _quiet_http_logs(),
            httpx.Client(
                timeout=timeout,
                follow_redirects=False,
                headers={"User-Agent": USER_AGENT},
            ) as client,
        ):
            fetcher = JrdbFetcher(
                credentials=startup.credentials,
                min_interval_s=startup.interval_s,
                client=client,
                clock=now_clock,
                request_gate=gate,
            )
            response = fetcher.get(target.url)
    except JrdbNotFound:
        queue.finish(connection, request_id, target, "NOT_LISTED_AT_SOURCE")
        return "NOT_LISTED_AT_SOURCE"
    except FetchRefused as error:
        code = f"SUPPLIER_REFUSED_{error.status_code}"
        queue.finish(connection, request_id, target, code)
        queue.set_stop(connection, code)
        return code
    except JrdbStartupRefused:
        queue.finish(connection, request_id, target, "SHARED_GATE_REFUSED")
        raise
    except FetchError:
        queue.finish(connection, request_id, target, "SOURCE_FETCH_ERROR")
        return "SOURCE_FETCH_ERROR"
    receipt = archive.put_response(
        {
            "kind": target.kind,
            "variant": target.variant,
            "day": target.day.isoformat() if target.day else None,
            "year": target.year,
        },
        response,
        now_clock,
    )
    if not _valid_format(target, response.raw):
        queue.finish(connection, request_id, target, "BODY_FORMAT_UNCONFIRMED")
        return "BODY_FORMAT_UNCONFIRMED"
    if target.variant == "index":
        found = catalog.discover(response.raw, target.url, now.date())
        with connection:
            queue.add(connection, found)
    queue.finish(
        connection, request_id, target, "CAPTURED", receipt_sha=receipt["receipt_sha"]
    )
    return "CAPTURED"


def tick(*, send=False, now_clock=clock):
    os.umask(0o077)
    if any(path.is_symlink() for path in (BASE, *BASE.parents)):
        raise RuntimeError("ARCHIVE_OUTPUT_MUST_BE_PRIVATE")
    BASE.mkdir(mode=0o700, exist_ok=True)
    if BASE.stat().st_mode & 0o077 or BASE.stat().st_uid != os.getuid():
        raise RuntimeError("ARCHIVE_OUTPUT_MUST_BE_PRIVATE")
    index = BASE / "catalog.sqlite3"
    lock = BASE / "runner.lock"
    if index.is_symlink() or lock.is_symlink():
        raise RuntimeError("ARCHIVE_OUTPUT_MUST_BE_PRIVATE")
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "ARCHIVE_ALREADY_RUNNING"}
        with closing(queue.connect(index)) as connection:
            result = _tick(connection, send=send, now_clock=now_clock)
            if send:
                common.write(BASE / "latest.json", common.seal(result, "status_sha"))
            return result


def _tick(connection, *, send, now_clock):
    now = local_time(now_clock())
    settings, config, _ = common.load_settings(SETTINGS)
    calendar = config["official_calendar"]
    policy_path = Path(settings["policy_path"])
    allow_policy(policy_path)
    with connection:
        queue.add(
            connection,
            (catalog.classify(url, now.date()) for url in catalog.SEED_INDEXES),
        )
    attempted = queue.attempted_today(connection, now)
    previous = connection.execute("SELECT max(started) FROM attempts").fetchone()[0]
    state = queue.stopped(connection)
    if state is None and attempted < MAX_REQUESTS_PER_DAY:
        if not previous or now - dt.datetime.fromisoformat(previous) >= MIN_INTERVAL:
            selected = intraday_job(connection, config, now) or morning_job(connection, config, now) or file_job(
                connection, calendar, now
            )
            if selected and send:
                free = os.statvfs(BASE)
                if free.f_bavail * free.f_frsize < MIN_FREE_BYTES:
                    raise RuntimeError("ARCHIVE_DISK_SPACE_TOO_LOW")
                state = _collect(
                    connection,
                    ArchiveStore(BASE / "raw"),
                    selected,
                    policy_path=policy_path,
                    config=config,
                    now_clock=now_clock,
                )
            elif selected:
                state = "PLAN_READY"
    return {
        "status": state or "WAITING_FOR_NEXT_SLOT",
        "observed_at": now.isoformat(),
        "attempts_today": queue.attempted_today(connection, now),
        "catalog": queue.summary(connection),
        "morning_extra": morning_coverage(connection, now.date().isoformat()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    try:
        result = tick(send=args.send)
    except (OSError, ValueError, RuntimeError, JrdbStartupRefused):
        # Paths and HTTP details can identify private member data.
        print(json.dumps({"status": "ARCHIVE_CHECK_FAILED"}))
        raise SystemExit(2) from None
    if not args.send or result["status"] not in {
        "ARCHIVE_ALREADY_RUNNING",
        "WAITING_FOR_NEXT_SLOT",
    }:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
