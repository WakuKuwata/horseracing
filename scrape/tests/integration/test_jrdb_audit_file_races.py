"""180 T012 (research D7): ``jrdb-audit --file-races KIND`` lists the race ids each version of the
day's KIND carries (fetched / held / current), from the saved text only — no request, and no
member URL in the output."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import pytest
from sqlalchemy.orm import sessionmaker

from horseracing_scrape.jrdb.cli import ingest_archive_bytes
from horseracing_scrape.jrdb.cli_write import run_audit
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_scrape.upsert import Counts
from tests._jrdb_synth import DAY, JST, YEAR, shifted_results, synth_hjc_raw

pytestmark = pytest.mark.integration
DAY6 = DAY.strftime("%y%m%d")
T0 = datetime.datetime.combine(DAY, datetime.time(10, 23), tzinfo=JST)


def _ingest(session, artifacts: Path, raw: bytes, at) -> None:
    ingest_archive_bytes(
        session, raw=raw, name=f"HJC{DAY6}.txt", variant="daily", url="u", fetched_at=at,
        published_at=None, artifacts_dir=artifacts, counts=Counts(), files_summary=[],
    )
    session.commit()


def test_partial_and_full_versions_are_listed_by_race(engine, session, tmp_path):
    artifacts = tmp_path / "artifacts"
    sf = sessionmaker(bind=engine, expire_on_commit=False)
    results = shifted_results(races=3)
    rids = sorted({race_id_from_key(r.key, file_year=YEAR) for r in results})
    partial = [r for r in results if race_id_from_key(r.key, file_year=YEAR) == rids[0]]
    _ingest(session, artifacts, synth_hjc_raw(partial), T0)  # the morning's partial version
    _ingest(session, artifacts, synth_hjc_raw(results), T0 + datetime.timedelta(hours=7))
    args = argparse.Namespace(date=DAY.isoformat(), file_races="hjc", policy=None)
    out = run_audit(args, session_factory=sf, artifacts=artifacts).audit["file_races"]
    by_status = {v["status"]: v["races"] for v in out}
    assert by_status["fetched"] == rids[:1] and by_status["held"] == rids
    assert "jrdb.com" not in json.dumps(out) and "http" not in json.dumps(out)
