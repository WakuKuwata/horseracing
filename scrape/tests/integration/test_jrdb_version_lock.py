"""180 T004 (research D9): one advisory lock per JRDB data date over the version lifecycle.

Two-int key ``(0x180A, yyyymmdd)``, a dedicated connection from the writer's own engine (never
returned to the pool holding the lock), released in ``finally``, re-entrant in one thread."""

from __future__ import annotations

import datetime
import threading

import pytest
from sqlalchemy import text

from horseracing_scrape.jrdb.version_lock import (
    NAMESPACE,
    date_key,
    engine_of,
    jrdb_version_lock,
    year_key,
)

pytestmark = pytest.mark.integration
D = datetime.date(2026, 11, 21)


def _held_keys(engine) -> set[int]:
    with engine.connect() as c:
        rows = c.execute(
            text("SELECT objid FROM pg_locks WHERE locktype = 'advisory' AND classid = :ns"),
            {"ns": NAMESPACE},
        ).scalars()
        return {int(r) for r in rows}


def _try_in_other_thread(engine, keys) -> bool:
    out: dict = {}

    def run():
        with jrdb_version_lock(engine, keys) as ok:
            out["ok"] = ok

    t = threading.Thread(target=run)
    t.start()
    t.join()
    return out["ok"]


def test_keys():
    assert date_key(D) == 20261121 and year_key(2008) == 20080000


def test_second_holder_of_the_same_date_is_refused_and_other_dates_pass(engine):
    with jrdb_version_lock(engine, [date_key(D)]) as ok:
        assert ok
        assert _held_keys(engine) == {20261121}
        assert _try_in_other_thread(engine, [date_key(D)]) is False
        assert _try_in_other_thread(engine, [date_key(D + datetime.timedelta(days=1))]) is True
    assert _held_keys(engine) == set()  # released, and nothing left in the pool holding it
    assert _try_in_other_thread(engine, [date_key(D)]) is True


def test_reentry_in_one_thread_passes_through(engine):
    with jrdb_version_lock(engine, [date_key(D)]) as outer:
        assert outer
        with jrdb_version_lock(engine, [date_key(D)]) as inner:
            assert inner
        assert _held_keys(engine) == {20261121}  # the inner exit does not release the outer
        assert _try_in_other_thread(engine, [date_key(D)]) is False
    assert _held_keys(engine) == set()


def test_partial_refusal_releases_what_was_taken(engine):
    a, b = date_key(D), date_key(D + datetime.timedelta(days=1))
    with jrdb_version_lock(engine, [b]) as ok:
        assert ok
        assert _try_in_other_thread(engine, [a, b]) is False
        assert _held_keys(engine) == {b}  # a was taken, then released when b was refused
    assert _held_keys(engine) == set()


def test_release_on_exception(engine):
    with pytest.raises(RuntimeError), jrdb_version_lock(engine, [date_key(D)]):
        raise RuntimeError("boom")
    assert _held_keys(engine) == set()


def test_single_bigint_locks_are_another_key_space(engine):
    with engine.connect() as c:
        assert c.execute(text("SELECT pg_try_advisory_lock(20261121)")).scalar_one()
        with jrdb_version_lock(engine, [date_key(D)]) as ok:
            assert ok
        c.execute(text("SELECT pg_advisory_unlock(20261121)"))


def test_engine_of_a_sessionmaker(engine, session_factory):
    assert engine_of(session_factory) is engine
