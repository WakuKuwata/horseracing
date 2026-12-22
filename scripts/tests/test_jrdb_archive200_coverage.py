import datetime as dt
import hashlib
import io
import json
import sqlite3
import struct
from types import SimpleNamespace
import zipfile

from scripts.jrdb_archive200 import coverage as C
from scripts.jrdb_archive200.store import ArchiveStore


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def sqlite(path, statements):
    connection = sqlite3.connect(path)
    connection.executescript(statements)
    connection.close()


def setup(tmp_path):
    root = tmp_path.resolve()
    legacy = root / "legacy"
    p = legacy / "BAC/20070106/BAC070106.txt"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"synthetic public race program")
    research = root / "research"
    raw = b"synthetic research original"
    raw_sha = hashlib.sha256(raw).hexdigest()
    blob = research / "blobs/sha256" / raw_sha
    blob.parent.mkdir(parents=True)
    blob.write_bytes(raw)
    for n in range(2):
        member = {
            "kind": "CYB",
            "filename_date": "2007-01-06",
            "member_sha256": raw_sha,
            "source_stage": "YEARLY_ARCHIVE",
            "imported_at": str(n),
            "fetched_at": "2026-11-19T00:00:00+00:00",
        }
        member["member_receipt_id"] = C.digest(member)
        write_json(research / "receipts" / f"member-{n}.json", member)
    archive = root / "archive"
    now = dt.datetime(2026, 11, 19, tzinfo=dt.UTC)
    response = SimpleNamespace(
        raw=b"opaque synthetic archive",
        name="BAC_2007.zip",
        url_sha256="a" * 64,
        fetched_at=now,
        last_modified=None,
        content_length=None,
    )
    receipt = ArchiveStore(archive).put_response(
        {"kind": "BAC", "variant": "archive", "year": 2007}, response, now
    )
    catalog = root / "catalog.sqlite3"
    sqlite(
        catalog,
        """CREATE TABLE targets(url TEXT,kind TEXT,variant TEXT,day TEXT,year INTEGER,last_attempt TEXT,last_success TEXT,outcome TEXT,receipt_sha TEXT);
INSERT INTO targets VALUES('https://private.invalid/BAC070106.zip','BAC','daily','2007-01-06',2007,NULL,NULL,NULL,NULL);
INSERT INTO targets VALUES('https://private.invalid/BAC070107.zip','BAC','daily','2007-01-07',2007,'2026-11-19',NULL,'NOT_LISTED_AT_SOURCE',NULL);
INSERT INTO targets VALUES('https://private.invalid/BAC_2007.zip','BAC','archive',NULL,2007,'2026-11-19','2026-11-19','CAPTURED','%s');
INSERT INTO targets VALUES('https://private.invalid/index.html','BAC','index',NULL,2007,NULL,NULL,NULL,NULL);"""
        % receipt["receipt_sha"],
    )
    api = root / "api.sqlite3"
    sqlite(
        api,
        """CREATE TABLE jobs(job_id TEXT,endpoint TEXT,scope TEXT,start_day TEXT,end_day TEXT,status TEXT,row_count INTEGER,last_attempt TEXT,receipt_sha TEXT);
INSERT INTO jobs VALUES('1','sed','history','2007-01-01','2007-01-31','COMPLETE',10,NULL,'x');
INSERT INTO jobs VALUES('2','sed','history','2007-02-01','2007-02-28','EMPTY_RESPONSE',0,NULL,NULL);
INSERT INTO jobs VALUES('3','sed','current','2026-11-19','2026-11-19','COMPLETE',5,NULL,'y');
INSERT INTO jobs VALUES('4','muk','master',NULL,NULL,'COMPLETE',2,NULL,'z');
INSERT INTO jobs VALUES('5','sed','history','2007-01-01','2008-12-31','COMPLETE',100,NULL,'a');""",
    )
    kwargs = {
        "legacy_root": legacy,
        "archive_root": archive,
        "catalog_db": catalog,
        "api_db": api,
        "member_roots": [research],
        "jrdb_rows": [
            {
                "kind": "KYI",
                "data_date": "2007-01-06",
                "variant": "archive",
                "status": "fetched",
                "sha256": "b" * 64,
            }
        ],
        "as_of": now,
    }
    return root, kwargs, blob


def row(report, kind, year):
    return next(r for r in report["annual"] if r["kind"] == kind and r["year"] == year)


def test_annual_units_and_precise_missing_scope(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    report = C.build_report(**kwargs, verify_bytes=True)
    bac, cyb, kyi = (row(report, k, 2007) for k in ("BAC", "CYB", "KYI"))
    assert bac["legacy_physical_members"]["paths"] == 1
    assert bac["advertised_targets"]["daily"]["advertised_not_yet_captured"] == 2
    assert bac["advertised_daily_dates_without_local_extracted_member"] == [
        "2007-01-07"
    ]
    assert bac["archive200_raw_payloads"]["response_receipts"] == 1
    assert (
        bac["archive200_raw_payloads"]["contains_verified_per_family_day_members"]
        is False
    )
    assert (
        bac["complete_year_proven"] is False
        and bac["unsupported_or_never_published"] == "UNKNOWN"
    )
    assert cyb["research_member_originals"]["distinct_kind_day_sha_versions"] == 1
    assert cyb["local_member_delivery_days"]["distinct_days"] == 1
    assert (
        kyi["jrdb_files"]["registered_versions"] == 1
        and kyi["legacy_physical_members"]["paths"] == 0
    )


def test_api_history_current_master_and_multi_year_are_separate(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    api = C.build_report(**kwargs)["api"]
    assert api["jobs"] == 5 and api["statuses"]["COMPLETE"] == 4
    annual = next(
        r
        for r in api["endpoint_scope_year"]
        if r["scope"] == "history" and r["year"] == 2007
    )
    assert annual["reported_rows_complete_jobs"] == 10 and annual["complete_jobs"] == 1
    assert (
        annual["statuses"]["EMPTY_RESPONSE"] == 1
        and annual["missing_or_unsupported"] == "UNKNOWN"
    )
    assert all(
        r["year"] is None for r in api["endpoint_scope_year"] if r["scope"] != "history"
    )
    multi_year = next(
        r
        for r in api["endpoint_scope_year"]
        if r["scope"] == "history" and r["year"] is None
    )
    assert multi_year["year_rows_allocation_proven"] is False


def test_report_source_io_is_read_only_and_no_private_payload_or_url(tmp_path):
    root, kwargs, _ = setup(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = C.build_report(**kwargs)
    assert all(p.read_bytes() == raw for p, raw in before.items())
    text = json.dumps(report)
    assert "private.invalid" not in text and "synthetic" not in text
    assert (
        report["HTTP_requests"] == report["business_writes"] == report["new_fits"] == 0
    )
    assert report["report_sha"] == C.digest(
        {k: v for k, v in report.items() if k != "report_sha"}
    )


def test_missing_sources_are_unknown_and_markdown_renderable(tmp_path):
    root = tmp_path.resolve()
    report = C.build_report(
        legacy_root=root / "absent",
        archive_root=root / "absent",
        catalog_db=None,
        api_db=None,
        member_roots=[],
        jrdb_rows=[],
    )
    assert report["annual"] == [] and report["api"]["source"]["status"] == "NOT_PRESENT"
    assert (
        next(r for r in report["kind_summary"] if r["kind"] == "SKB")["status"]
        == "NO_EVIDENCE_IN_AUDITED_SOURCES"
    )
    assert "未証明" in C.markdown(report)
    dpd = next(
        r
        for r in report["api"]["documented_history_baseline"]
        if r["endpoint"] == "dpd"
    )
    assert dpd["documented_first_date"] == "2007-10-01"
    assert all(
        r["status"] == "NO_API_CAPTURE" and r["availability_unverified"]
        for r in dpd["expected_baseline_by_year"]
    )


def test_invalid_originals_are_not_credited(tmp_path):
    _, kwargs, blob = setup(tmp_path)
    blob.write_bytes(b"tampered")
    report = C.build_report(**kwargs, verify_bytes=True)
    assert not any(r["kind"] == "CYB" for r in report["annual"])
    assert report["sources"]["issues"]["research"]["invalid_member_receipt"] == 2


def test_json_output_is_private_atomic_and_only_report_mutates(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    report = C.build_report(**kwargs)
    output = tmp_path / "coverage.json"
    C.write_report(report, output)
    assert json.loads(output.read_bytes()) == report
    assert output.stat().st_mode & 0o777 == 0o600


def zip_bytes(members):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in members:
            archive.writestr(name, raw)
    return output.getvalue()


def add_container(kwargs, kind, year, raw, *, day=None, name=None):
    now = dt.datetime(2026, 11, 19, tzinfo=dt.UTC)
    response = SimpleNamespace(
        raw=raw,
        name=name or f"{kind}_{year}.zip",
        url_sha256="c" * 64,
        fetched_at=now,
        last_modified=None,
        content_length=len(raw),
    )
    return ArchiveStore(kwargs["archive_root"]).put_response(
        {
            "kind": kind,
            "variant": "daily" if day else "archive",
            "day": day,
            "year": year,
        },
        response,
        now,
    )


def test_actual_zip_members_preserve_companion_kind_dates_and_versions(tmp_path):
    root, kwargs, _ = setup(tmp_path)
    raw = zip_bytes(
        [
            ("SED250105.txt", b"synthetic-result\r\n"),
            ("SRB250105.txt", b"synthetic-race\r\n"),
            ("nested/SED250106.txt", b"another\r\n"),
        ]
    )
    add_container(kwargs, "SED", 2025, raw)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = C.build_report(**kwargs)
    sed, srb = row(report, "SED", 2025), row(report, "SRB", 2025)
    assert sed["year_pack_contained_members"]["days"] == ["2025-01-05", "2025-01-06"]
    assert sed["year_pack_contained_members"]["distinct_kind_day_sha_versions"] == 2
    assert srb["year_pack_contained_members"]["source_pack_kinds"] == ["SED"]
    assert srb["annual_pack_payloads_saved"] == 0  # saved SED pack, contained SRB
    assert srb["year_pack_contained_members"]["distinct_kind_day_sha_versions"] == 1
    assert all(not r["complete_year_proven"] for r in report["annual"])
    assert all(p.read_bytes() == value for p, value in before.items())


def test_year_pack_and_direct_daily_gap_union_remain_separate(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    add_container(kwargs, "SKB", 2025, zip_bytes([("SKB251205.txt", b"A")]))
    add_container(
        kwargs,
        "SKB",
        2025,
        zip_bytes([("SKB251206.txt", b"B")]),
        day="2025-12-06",
        name="SKB251206.zip",
    )
    connection = sqlite3.connect(kwargs["catalog_db"])
    connection.executemany(
        "INSERT INTO targets(url,kind,variant,day,year) VALUES(?,'SKB','daily',?,2025)",
        [
            (f"https://private.invalid/{day}.zip", f"2025-12-{day}")
            for day in ("05", "06", "07")
        ],
    )
    connection.commit()
    connection.close()
    annual = row(C.build_report(**kwargs), "SKB", 2025)
    assert annual["year_pack_contained_members"]["days"] == ["2025-12-05"]
    assert annual["direct_daily_contained_members"]["days"] == ["2025-12-06"]
    assert annual["year_pack_missing_advertised_daily_dates"] == [
        "2025-12-06",
        "2025-12-07",
    ]
    assert annual["advertised_daily_dates_without_local_member_bytes"] == ["2025-12-07"]
    assert annual["local_member_delivery_days"]["distinct_days"] == 2


def test_pack_rejects_unsafe_misdated_and_unknown_members_without_writes(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    add_container(
        kwargs,
        "SKB",
        2025,
        zip_bytes(
            [
                ("../SKB250101.txt", b"bad"),
                ("SKB240101.txt", b"bad"),
                ("SKB251301.txt", b"bad"),
                ("notes.md", b"private notes"),
                ("SKB250102.txt", b"valid"),
            ]
        ),
    )
    report = C.build_report(**kwargs)
    package = next(
        p for p in report["annual_pack_inventory"] if p["requested_year"] == 2025
    )
    assert package["status"] == "MEMBERS_INVENTORIED_WITH_REJECTIONS"
    assert package["rejected_members"] == {
        "UNSAFE_MEMBER_PATH": 1,
        "MEMBER_OUTSIDE_REQUESTED_YEAR": 1,
        "INVALID_MEMBER_DATE": 1,
        "UNCLASSIFIED_MEMBER_NAME": 1,
    }
    assert row(report, "SKB", 2025)["year_pack_contained_members"]["days"] == [
        "2025-01-02"
    ]
    assert "private notes" not in json.dumps(report)


def test_daily_container_does_not_accept_a_different_member_day(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    add_container(
        kwargs,
        "SKB",
        2025,
        zip_bytes([("SKB251207.txt", b"wrong-day")]),
        day="2025-12-06",
    )
    report = C.build_report(**kwargs)
    assert report["daily_delivery_inventory"][0]["rejected_members"] == {
        "MEMBER_OUTSIDE_REQUESTED_DAY": 1
    }
    assert (
        row(report, "SKB", 2025)["direct_daily_contained_members"]["distinct_days"] == 0
    )


def test_pack_bytes_always_rehashed_and_size_limits_fail_closed(tmp_path, monkeypatch):
    _, kwargs, _ = setup(tmp_path)
    receipt = add_container(
        kwargs, "SKB", 2025, zip_bytes([("SKB250101.txt", b"larger-than-limit")])
    )
    monkeypatch.setattr(C, "PACK_MAX_MEMBER_BYTES", 2)
    report = C.build_report(**kwargs)
    assert (
        next(p for p in report["annual_pack_inventory"] if p["requested_year"] == 2025)[
            "status"
        ]
        == "ARCHIVE_INVENTORY_FAILED"
    )
    assert row(report, "SKB", 2025)["year_pack_contained_members"]["distinct_days"] == 0
    with open(receipt["raw_path"], "wb") as stream:
        stream.write(b"tampered")
    report = C.build_report(**kwargs, verify_bytes=False)
    assert (
        next(p for p in report["annual_pack_inventory"] if p["requested_year"] == 2025)[
            "status"
        ]
        == "ARCHIVE_CAS_SHA_MISMATCH"
    )


def lh0(name, raw):
    # Synthetic level0 uncompressed LHA, CRC16/IBM and header checksum.
    crc = 0
    for byte in raw:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    name = name.encode("ascii")
    timestamp = (45 << 25) | (1 << 21) | (1 << 16)  # 2025-01-01 DOS time
    header = (
        b"-lh0-"
        + struct.pack("<III", len(raw), len(raw), timestamp)
        + bytes([0x20, 0, len(name)])
        + name
        + struct.pack("<H", crc)
    )
    return bytes([len(header), sum(header) % 256]) + header + raw + b"\x00"


def test_real_lhafile_decoder_on_synthetic_lh0(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    add_container(
        kwargs,
        "SKB",
        2025,
        lh0("SKB250101.txt", b"synthetic-lzh-row\r\n"),
        name="SKB_2025.lzh",
    )
    report = C.build_report(**kwargs)
    pack = next(
        p for p in report["annual_pack_inventory"] if p["requested_year"] == 2025
    )
    assert pack["format"] == "LZH" and pack["status"] == "MEMBERS_INVENTORIED"
    assert (
        pack["members"][0]["member_sha256"]
        == hashlib.sha256(b"synthetic-lzh-row\r\n").hexdigest()
    )
    assert row(report, "SKB", 2025)["year_pack_contained_members"]["days"] == [
        "2025-01-01"
    ]


def test_api_disabled_scope_preserves_past_jobs_without_year_gap_claim(tmp_path):
    _, kwargs, _ = setup(tmp_path)
    report = C.build_report(**kwargs)
    assert report["current_collection_scope"] == "MEMBER_SITE_ONLY"
    assert (
        report["api"]["current_scope_status"]
        == "DISABLED_NOT_APPLICABLE_MEMBER_SITE_ONLY"
    )
    assert report["api"]["jobs"] == 5
    assert "APIは利用者指定により停止" in C.markdown(report)
    assert "未保存年度" not in C.markdown(report)
