import datetime as dt
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.jrdb_archive200.store import ArchiveStore, ArchiveStoreError, digest

NOW = dt.datetime(2026, 11, 19, 12, tzinfo=dt.UTC)
TARGET = {"kind": "CYB", "variant": "daily", "day": "2026-11-21", "year": 2026}


def response(raw=b"synthetic fixed-length bytes\r\n", **kwargs):
    return SimpleNamespace(
        **(
            {
                "raw": raw,
                "name": "CYB261121.zip",
                "url_sha256": "a" * 64,
                "fetched_at": NOW,
                "last_modified": NOW - dt.timedelta(hours=1),
                "content_length": len(raw),
            }
            | kwargs
        )
    )


def store(tmp_path):
    return ArchiveStore((tmp_path / "private").resolve())


def test_immutable_bytes_and_event_idempotence(tmp_path):
    archive = store(tmp_path)
    receipt = archive.put_response(TARGET, response(), lambda: NOW)
    files = {
        p: (p.stat().st_mtime_ns, p.read_bytes())
        for p in archive.root.rglob("*")
        if p.is_file()
    }
    repeated = archive.put_response(TARGET, response(), NOW)
    assert receipt == repeated
    assert all(
        (p.stat().st_mtime_ns, p.read_bytes()) == value for p, value in files.items()
    )
    assert Path(receipt["raw_path"]).read_bytes() == response().raw
    assert receipt["raw_sha256"] == hashlib.sha256(response().raw).hexdigest()
    assert (
        receipt["edition"] == "UNCLASSIFIED_RAW"
        and receipt["publication_time_proven"] is False
    )
    assert Path(receipt["receipt_path"]).stat().st_mode & 0o777 == 0o600
    assert archive.root.stat().st_mode & 0o777 == 0o700
    assert archive.receipts() == [receipt]


def test_same_bytes_new_observation_and_changed_bytes_are_preserved(tmp_path):
    archive = store(tmp_path)
    first = archive.put_response(TARGET, response(), NOW)
    second = archive.put_response(TARGET, response(), NOW + dt.timedelta(seconds=1))
    third = archive.put_response(
        TARGET, response(b"changed"), NOW + dt.timedelta(seconds=2)
    )
    assert first["receipt_sha"] != second["receipt_sha"] != third["receipt_sha"]
    assert first["raw_path"] == second["raw_path"] != third["raw_path"]
    assert first["version_sha"] == second["version_sha"] != third["version_sha"]
    coverage = archive.coverage()
    assert (
        coverage["receipts"],
        coverage["unique_blobs"],
        coverage["unique_targets"],
    ) == (3, 2, 1)
    assert coverage["by_kind"]["CYB"]["versions"] == 2
    assert coverage["catalog_completeness_proven"] is False


def test_private_metadata_html_saved_without_decoder_or_raw_in_receipt(tmp_path):
    archive = store(tmp_path)
    raw = b"<html><a href='private-member-link'>synthetic private listing</a></html>"
    receipt = archive.put_response(
        {"kind": "CATALOG", "variant": "index", "day": None, "year": None},
        response(raw, name="index.html"),
        NOW,
    )
    assert Path(receipt["raw_path"]).read_bytes() == raw
    assert b"private-member-link" not in Path(receipt["receipt_path"]).read_bytes()
    assert receipt["target"]["day"] is None and receipt["decoded"] is False


def test_directory_index_empty_basename_is_explicitly_derived(tmp_path):
    archive = store(tmp_path)
    receipt = archive.put_response(
        {"kind": "CATALOG", "variant": "index"},
        response(b"<html>synthetic</html>", name=""),
        NOW,
    )
    assert receipt["name"] == "index.html" and receipt["response_name"] == ""
    assert receipt["name_basis"] == "DERIVED_DIRECTORY_INDEX"
    assert Path(receipt["raw_path"]).read_bytes() == b"<html>synthetic</html>"
    with pytest.raises(ArchiveStoreError, match="FILENAME_INVALID"):
        archive.put_response(TARGET, response(name=""), NOW)
    assert len(archive.receipts()) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"url": "https://private.invalid"},
        {"variant": "guess"},
        {"year": 2025},
        {"source_url_sha": "b" * 64},
        {"day": "bad"},
    ],
)
def test_target_refusals_before_any_payload_write(tmp_path, change):
    archive = store(tmp_path)
    with pytest.raises(ArchiveStoreError):
        archive.put_response(TARGET | change, response(), NOW)
    assert not (archive.root / "blobs").exists()


@pytest.mark.parametrize(
    "bad", [NOW.replace(tzinfo=None), NOW - dt.timedelta(seconds=1)]
)
def test_bad_observed_time_refused(tmp_path, bad):
    with pytest.raises(ArchiveStoreError):
        store(tmp_path).put_response(TARGET, response(), bad)


def test_symlink_ancestor_refused(tmp_path):
    real = (tmp_path / "real").resolve()
    real.mkdir()
    link = tmp_path / "linked"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ArchiveStoreError, match="SYMLINK"):
        ArchiveStore(link / "nested")


def test_blob_tampering_refused_by_readonly_inventory(tmp_path):
    archive = store(tmp_path)
    receipt = archive.put_response(TARGET, response(), NOW)
    Path(receipt["raw_path"]).write_bytes(b"tampered")
    with pytest.raises(ArchiveStoreError, match="BLOB_CHANGED"):
        archive.coverage()


def test_receipt_tampering_refused(tmp_path):
    archive = store(tmp_path)
    receipt = archive.put_response(TARGET, response(), NOW)
    path = Path(receipt["receipt_path"])
    body = json.loads(path.read_bytes())
    body["day"] = "2026-11-22"
    path.write_text(json.dumps(body))
    with pytest.raises(ArchiveStoreError, match="RECEIPT_INVALID"):
        archive.receipts()


def test_yearly_and_intraday_deliveries(tmp_path):
    archive = store(tmp_path)
    yearly = archive.put_response(
        {"kind": "KYI", "variant": "archive", "year": 2025},
        response(name="KYI_2025.zip"),
        NOW,
    )
    intraday = archive.put_response(
        {"kind": "TYB", "variant": "intraday", "day": "2026-11-21"},
        response(name="TYB261121.zip"),
        NOW,
    )
    assert yearly["year"] == 2025 and yearly["day"] is None
    assert intraday["year"] == 2026 and intraday["day"] == "2026-11-21"
    assert all(r["edition"] == "UNCLASSIFIED_RAW" for r in archive.receipts())
    assert digest(yearly["target"]) == yearly["target_sha"]
