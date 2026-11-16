"""180 T006 (codex tasks #1): ``jrdb-apply-held`` holds the row's date under the version lock and
runs the writer inside it — the inner writer passes through (re-entry) instead of ending busy —
while another holder of that date makes the approval end with exit 3 and change nothing."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import threading
from pathlib import Path

import pytest
from horseracing_db.models.jrdb import JrdbFile
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from horseracing_scrape.jrdb.cli import ingest_archive_bytes, run_apply_held
from horseracing_scrape.jrdb.cli_write import run_write
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_scrape.jrdb.version_lock import date_key, jrdb_version_lock
from horseracing_scrape.upsert import Counts
from tests._jrdb_synth import (
    DAY,
    JST,
    YEAR,
    public_sample,
    shift_raw,
    shifted_results,
    synth_kyi_raw,
    synth_ukc_raw,
)

pytestmark = pytest.mark.integration
T0 = datetime.datetime(2026, 9, 12, 20, 0, tzinfo=JST)
DAY6 = DAY.strftime("%y%m%d")


def _ingest(session, artifacts: Path, name: str, raw: bytes, *, fetched_at) -> None:
    ingest_archive_bytes(
        session, raw=raw, name=name, variant="daily", url="u", fetched_at=fetched_at,
        published_at=None, artifacts_dir=artifacts, counts=Counts(), files_summary=[],
    )
    session.commit()


@pytest.fixture
def held_kyi(engine, session, tmp_path):
    artifacts = tmp_path / "artifacts"
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"jrdb_enabled": True}), encoding="utf-8")
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    results = shifted_results(races=2)
    bac = shift_raw("BAC", public_sample("BAC").read_bytes(), year_from=2008, year_to=YEAR)
    _ingest(session, artifacts, f"BAC{DAY6}.txt", bac, fetched_at=T0)
    _ingest(session, artifacts, f"KYI{DAY6}.txt", synth_kyi_raw(results), fetched_at=T0)
    _ingest(session, artifacts, f"UKC{DAY6}.txt", synth_ukc_raw(results, race_year=YEAR),
            fetched_at=T0)
    wargs = argparse.Namespace(command="jrdb-entries", date=DAY.isoformat(), profile="current",
                               venue=None, database_url=None, policy=str(policy),
                               artifacts_dir=str(artifacts), json=True)
    assert run_write(wargs, session_factory=sf, artifacts=artifacts,
                     production_url=None).exit_code == 0
    rid0 = sorted({race_id_from_key(r.key, file_year=YEAR) for r in results})[0]
    victim = next(r for r in results if race_id_from_key(r.key, file_year=YEAR) == rid0)
    results_b = [dataclasses.replace(r, abnormal_code=1) if r is victim else r for r in results]
    _ingest(session, artifacts, f"KYI{DAY6}.txt", synth_kyi_raw(results_b),
            fetched_at=T0 + datetime.timedelta(hours=2))
    session.expire_all()
    held = session.scalar(select(JrdbFile).where(JrdbFile.status == "held"))
    current = session.scalar(select(JrdbFile).where(JrdbFile.kind == "KYI",
                                                    JrdbFile.status == "applied"))
    args = argparse.Namespace(command="jrdb-apply-held", file_id=str(held.jrdb_file_id),
                              profile="current", yes=True, replaces=str(current.jrdb_file_id),
                              database_url=None, policy=str(policy),
                              artifacts_dir=str(artifacts), json=True)
    return sf, artifacts, args, held


def test_approval_runs_its_writer_inside_the_same_lock(session, held_kyi):
    sf, artifacts, args, held = held_kyi
    r = run_apply_held(args, session_factory=sf, artifacts_dir=artifacts, production_url=None)
    assert r.exit_code == 0, r
    assert not any("busy" in str(n) for n in r.notes) and r.error is None
    session.expire_all()
    assert session.get(JrdbFile, held.jrdb_file_id).status in ("applied", "partially_applied")


def test_approval_is_busy_while_another_holder_has_the_date(engine, session, held_kyi):
    sf, artifacts, args, held = held_kyi
    started, release = threading.Event(), threading.Event()

    def holder():
        with jrdb_version_lock(engine, [date_key(DAY)]):
            started.set()
            release.wait(10)

    t = threading.Thread(target=holder)
    t.start()
    started.wait(10)
    try:
        r = run_apply_held(args, session_factory=sf, artifacts_dir=artifacts, production_url=None)
    finally:
        release.set()
        t.join()
    assert r.exit_code == 3 and r.error.startswith("busy: jrdb")
    session.expire_all()
    assert session.get(JrdbFile, held.jrdb_file_id).status == "held"  # nothing changed
