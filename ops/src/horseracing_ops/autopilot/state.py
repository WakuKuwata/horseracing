"""The autopilot's local state (contracts/state-files.md): what the DB cannot say.

* ``state.json`` — notifications sent, the last tick, the calendar cache, per-stage attempts,
  the race refreshes queued, outages. Atomic replace (temp file → rename). A missing or broken
  file reads as empty (at worst one notification is repeated; the DB evidence is untouched).
* ``ticks-YYYYMM.jsonl`` — one judgement record per tick (append).
* ``tick.lock`` — ``fcntl.flock`` non-blocking: a second tick while one runs does nothing.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

SCHEMA = "180-v1"
KEEP_DAYS = 30


def empty_state() -> dict:
    return {
        "schema": SCHEMA,
        "last_tick_at": None,
        "calendar": {},
        "attempts": {},
        "enqueued": {},
        "notified": {},
        "outages": [],
        "db_failures": 0,
    }


class StateFile:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return empty_state()
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            return empty_state()
        base = empty_state()
        base.update({k: v for k, v in doc.items() if k in base})
        return base

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".state.", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=1, sort_keys=True, default=str)
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise


def _day_of_key(key: str) -> datetime.date | None:
    head = key.split("/", 1)[0]
    try:
        return datetime.date.fromisoformat(head)
    except ValueError:
        return None


def prune(state: dict, today: datetime.date) -> dict:
    """Drop entries of days older than ``KEEP_DAYS`` (cleared notifications only)."""

    cutoff = today - datetime.timedelta(days=KEEP_DAYS)
    for section in ("calendar", "attempts", "enqueued"):  # keys start with the day
        state[section] = {
            k: v
            for k, v in state.get(section, {}).items()
            if (d := _day_of_key(k)) is None or d >= cutoff
        }
    state["notified"] = {
        k: v
        for k, v in state.get("notified", {}).items()
        if not v.get("cleared_at") or ((d := _day_of_key(k)) is not None and d >= cutoff)
    }
    state["outages"] = [
        o
        for o in state.get("outages", [])
        if (d := _day_of_key(str(o.get("race_day", "")))) is None or d >= cutoff
    ]
    return state


class TickLog:
    def __init__(self, directory: Path) -> None:
        self.dir = directory

    def path_for(self, now: datetime.datetime) -> Path:
        return self.dir / f"ticks-{now:%Y%m}.jsonl"

    def append(self, record: dict, now: datetime.datetime) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(now)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        return path


@contextlib.contextmanager
def tick_lock(path: Path) -> Iterator[bool]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


__all__ = ["KEEP_DAYS", "SCHEMA", "StateFile", "TickLog", "empty_state", "prune", "tick_lock"]
