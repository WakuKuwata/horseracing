from datetime import date, datetime, timedelta
from zipfile import ZipFile

from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single

from scripts.jrdb_archive200 import stable_forecast, stable_history_sources as history
from scripts.jrdb_morning184 import common


def test_formal_receipt_respects_the_actual_ready_time(tmp_path, monkeypatch):
    day = date(2026, 11, 14)
    folder = tmp_path / "artifacts/source-adoption187/formal-sources" / day.isoformat()
    folder.mkdir(parents=True)
    member_path = folder / "SED261114.txt"
    member_path.write_bytes(b"captured data")
    archive_path = folder / "SED261114.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(member_path, member_path.name)
    ready = datetime.fromisoformat("2026-11-21T07:32:00+09:00")
    evidence = common.seal(
        {
            "data_date": day.isoformat(),
            "status": "CAPTURED_FORMAL_NATIVE_SED",
            "source": "jrdb",
            "kind": "SED",
            "schema_sha": history.past.SCHEMA_SHA,
            "requested_at": (ready - timedelta(seconds=2)).isoformat(),
            "fetched_at": (ready - timedelta(seconds=1)).isoformat(),
            "processed_at": ready.isoformat(),
            "source_url_sha256": source_url_sha256(url_single("SED", day)),
            "archive_path": str(archive_path),
            "archive_name": archive_path.name,
            "archive_sha": common.file_sha(archive_path),
            "member_path": str(member_path),
            "member_sha": common.file_sha(member_path),
        },
        "receipt_sha",
    )
    common.write(folder / "source.json", evidence)
    monkeypatch.setattr(
        history.morning_dataset, "has_formal_details", lambda member: True
    )
    start = day - timedelta(days=1)
    assert (
        list(
            history.formal_source_receipts(
                tmp_path, ready - timedelta(seconds=1), start, day
            )
        )
        == []
    )
    (member,) = history.formal_source_receipts(tmp_path, ready, start, day)
    assert member.raw == member_path.read_bytes()
    assert member.source_id == evidence["receipt_sha"]


def test_verified_rank_only_proof_is_separate_from_formal_history():
    formal = {"data_date": "2026-11-14"}
    recovered = {
        "data_date": "2026-11-07",
        "history_role": "verified_archive_rank_only",
    }
    when = datetime.fromisoformat("2026-11-21T09:00:00+09:00")
    metadata = stable_forecast._input_metadata(
        "a" * 64, when, {}, [formal, recovered], "b" * 64, None
    )
    assert metadata["recent_formal_sed"] == [formal]
    assert metadata["recovered_prior_results"] == [recovered]
    assert metadata["previous_runs_sha"] == "b" * 64
    assert metadata["target_market_prices_used"] is False
