import datetime as dt

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from horseracing_scrape.jrdb.research179.catalog import summarize_inventory
from horseracing_scrape.jrdb.research179.collector import build_capture_plan, collect
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.receipts import make_binding
from tests._jrdb_research179_synth import archive, row
from tests.unit.test_jrdb_research179_collector import Fetcher


def test_offline_archive_to_cas_receipts_decode_and_inventory(tmp_path):
    raw = archive(
        {
            "CYB261107.txt": row("CYB", {"quantity_grade": "A", "workout_index": "60"}),
            "CYB261108.txt": row("CYB", {"quantity_grade": "B", "workout_index": "55"}),
        }
    )
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    plan = build_capture_plan(["CYB"], "2026-01-01", "2026-11-08", confirmed_years={"CYB": [2026]})
    captured = collect(
        plan,
        fetcher=Fetcher(raw),
        store=store,
        clock=lambda: dt.datetime(2026, 11, 12, tzinfo=dt.UTC),
    )
    rows = []
    identities = []
    for receipt in captured["member_receipts"]:
        data = store.read_bytes(f"blobs/sha256/{receipt['member_sha256']}")
        decoded = decode_research_bytes(data, receipt["kind"], data_date=receipt["filename_date"])
        for item in decoded.rows:
            bound = make_binding(receipt, item, selected_kyi_member_sha="a" * 64)
            rows.append(bound)
            identities.append(bound["observation_id"])
    assert len(set(identities)) == 2
    assert summarize_inventory(rows)["CYB"]["records"] == 2
    assert all(item["evidence_class"] == "HISTORICAL_REVISED" for item in rows)
    assert captured["requests_sent"] == 1


def test_capture_keeps_malformed_raw_and_does_not_pretend_it_decoded(tmp_path):
    store = ArtifactStore(tmp_path / "research", owner_root=tmp_path)
    plan = build_capture_plan(
        ["CYB"], "2026-11-07", "2026-11-07", confirmed_daily_dates={"CYB": ["2026-11-07"]}
    )
    out = collect(plan, fetcher=Fetcher(archive({"CYB261107.txt": b"bad\n"})), store=store)
    assert out["members"] == 1
    receipt = out["member_receipts"][0]
    assert store.read_bytes(f"blobs/sha256/{receipt['member_sha256']}") == b"bad\n"
    import pytest

    with pytest.raises(ValueError, match="no valid"):
        decode_research_bytes(b"bad\n", "CYB")
