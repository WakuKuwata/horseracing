"""One advisory lock per JRDB data date over the file-version lifecycle (Feature 180, research D9).

``jrdb-fetch`` (fetched / held / superseded), the four writers (applied / partially_applied) and
``jrdb-apply-held`` (held → fetched, current → superseded) move the same ``jrdb_files`` rows; an
approval of BAC/UKC re-opens KYI, one of SRB re-opens SED — so the key is the date, not the kind.
Two of them on the same date at once (the autopilot and an operator, two operators) would read and
move the same version rows; the second one ends with exit code 3 (busy) before sending or writing.

Data writes need no new lock: every writer serialises on ``lock_race`` (the race row FOR UPDATE).

* key: the two-int form ``pg_try_advisory_lock(0x180A, yyyymmdd)`` — a key space apart from the
  existing single-bigint locks (ops enqueue / worker); a back-number pack is ``yyyy0000``;
* a dedicated connection from the SAME engine the writer's session uses (a test's
  ``session_factory`` included), never returned to the pool holding the lock: explicit unlock,
  then ``invalidate``;
* dates are taken in ascending order; one refused → the ones taken are released → not ok;
* re-entrant inside one process: ``jrdb-apply-held`` holds the date and then runs the writer,
  which asks for the same date again and passes through (codex tasks #1).
"""

from __future__ import annotations

import contextlib
import datetime
import threading
from collections.abc import Iterable, Iterator

from sqlalchemy import text
from sqlalchemy.engine import Engine

NAMESPACE = 0x180A
EXIT_BUSY = 3

_local = threading.local()


def _held() -> dict[tuple[str, int], int]:
    held = getattr(_local, "held", None)
    if held is None:
        held = _local.held = {}
    return held


def date_key(day: datetime.date) -> int:
    return day.year * 10000 + day.month * 100 + day.day


def year_key(year: int) -> int:
    return year * 10000


def engine_of(session_factory) -> Engine:
    """The engine a ``sessionmaker`` (or any factory of sessions) is bound to."""

    bind = getattr(session_factory, "kw", {}).get("bind")
    if bind is not None:
        return bind
    with session_factory() as s:
        return s.get_bind()


@contextlib.contextmanager
def jrdb_version_lock(engine: Engine, keys: Iterable[int]) -> Iterator[bool]:
    """``with jrdb_version_lock(engine, [date_key(d)]) as ok:`` — ok False means busy."""

    url = engine.url.render_as_string(hide_password=True)
    wanted = sorted(set(keys))
    held = _held()
    mine = [k for k in wanted if (url, k) not in held]
    if not mine:  # every key already held by this thread: pass through (re-entry)
        for k in wanted:
            held[(url, k)] += 1
        try:
            yield True
        finally:
            for k in wanted:
                held[(url, k)] -= 1
        return
    conn = engine.connect()
    taken: list[int] = []
    ok = True
    try:
        for k in mine:
            got = conn.execute(
                text("SELECT pg_try_advisory_lock(:ns, :k)"), {"ns": NAMESPACE, "k": k}
            ).scalar_one()
            if not got:
                ok = False
                break
            taken.append(k)
        if not ok:
            yield False
            return
        for k in wanted:
            held[(url, k)] = held.get((url, k), 0) + 1
        try:
            yield True
        finally:
            for k in wanted:
                held[(url, k)] -= 1
                if held[(url, k)] <= 0:
                    del held[(url, k)]
    finally:
        try:
            for k in reversed(taken):
                conn.execute(
                    text("SELECT pg_advisory_unlock(:ns, :k)"), {"ns": NAMESPACE, "k": k}
                )
            conn.commit()
        finally:
            conn.invalidate()  # the session-level lock must never ride back into the pool
            conn.close()


def busy_message(keys: Iterable[int]) -> str:
    return "busy: jrdb " + ",".join(str(k) for k in sorted(set(keys)))


__all__ = [
    "EXIT_BUSY",
    "NAMESPACE",
    "busy_message",
    "date_key",
    "engine_of",
    "jrdb_version_lock",
    "year_key",
]
