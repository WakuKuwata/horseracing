import datetime as dt
import json

import pandas as pd
import pytest
from horseracing_scrape.jrdb.layout import layout_for

from scripts.source_exclusive180 import history, rolling_history as R
from scripts.source_exclusive180.entries import decode_native_entries
from scripts.source_exclusive180.export import file_sha
from scripts.tests.test_source_exclusive180_history import base_raw


def bundle(tmp_path, day, races=12):
    records = {kind: bytearray() for kind in ("BAC", "KYI", "UKC")}
    for number in range(1, races + 1):
        blood = f"230000{number:02d}"
        key = dict(
            venue="05",
            yy="26",
            kai="5",
            day_hex="4" if day.day == 14 else "5",
            r=f"{number:02d}",
        )
        data = {
            "BAC": {
                **key,
                "race_date": day.strftime("%Y%m%d"),
                "post_time": "1000",
                "distance": "1600",
                "track_code": "1",
                "head_count": "01",
                "joken_code": "04",
                "prize_1_man": "500",
            },
            "KYI": {
                **key,
                "horse_number": "01",
                "blood_reg_no": blood,
                "jockey_code": "30001",
                "trainer_code": "60001",
                "frame": "1",
                "sex_code": "1",
                "carried_weight": "550",
            },
            "UKC": {
                "blood_reg_no": blood,
                "birth_date": "20230301",
                "sire_line_code": "1001",
                "damsire_line_code": "2001",
            },
        }
        for kind, values in data.items():
            layout = layout_for(kind)
            raw = bytearray(b" " * layout.data_length)
            for field in layout.fields:
                if field.name in values:
                    raw[field.slice] = values[field.name].encode().ljust(field.length)
            records[kind].extend(raw + b"\r\n")
    files = {}
    for kind, raw in records.items():
        path = tmp_path / f"{kind}{day.strftime('%y%m%d')}.txt"
        path.write_bytes(raw)
        files[kind] = path
    return decode_native_entries(
        files=files, approved_shas={k: file_sha(p) for k, p in files.items()}, day=day
    )


def page(tmp_path, day, races=12):
    columns = (
        "place",
        "num",
        "horse",
        "age",
        "weight",
        "jockey",
        "time",
        "margin",
        "corner",
        "f_time",
        "h_weight",
        "trainer",
        "pop",
    )
    units = []
    for number in range(1, races + 1):
        hid = f"20230000{number:02d}"
        values = {
            "place": "1",
            "num": "1",
            "horse": f'<a href="pw01dud00{hid}/AA">invented</a>',
            "age": "牡3",
            "weight": "55.0",
            "jockey": '<a href="pw04kmk001234/AA">invented</a>',
            "time": "1:35.0",
            "margin": "",
            "corner": "",
            "f_time": "35.0",
            "h_weight": "450(0)",
            "trainer": '<a href="pw05cmk005678/AA">invented</a>',
            "pop": "1",
        }
        meeting_day = 4 if day.day == 14 else 5
        header = f'<div class="race_header"><div class="cell date">2026年11月{day.day}日(土曜) 5回東京{meeting_day}日</div><div class="race_number"><img alt="{number}レース"></div><div class="cell course">1,600メートル(芝・左)</div></div>'
        table = (
            "<table><thead><tr>"
            + "".join(f'<th class="{c}"></th>' for c in columns)
            + "</tr></thead><tbody><tr>"
            + "".join(f'<td class="{c}">{values[c]}</td>' for c in columns)
            + "</tr></tbody></table>"
        )
        units.append('<div class="race_result_unit">' + header + table + "</div>")
    folder = tmp_path / str(day)
    folder.mkdir()
    (folder / "url.txt").write_text("https://www.jra.go.jp/JRADB/accessS.html\n")
    path = folder / "20261116T010000000000Z.html"
    path.write_text('<meta charset="utf-8">' + "".join(units))
    return history.verify_official_file(path, day)


def calendar(days):
    from scripts.source_exclusive180.calendar import CONTRACT_SHA, VERSION, digest

    first, last = dt.date(2026, 11, 9), dt.date(2026, 11, 30)
    value = {
        "status": "OFFICIAL_CALENDAR_VERIFIED",
        "source": "jra_official",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "coverage_from": "2026-11-09",
        "coverage_through": "2026-11-30",
        "venues_by_day": {str(day): ["05"] for day in days},
        "raw_files": [
            {
                "source": "jra_official",
                "path": "/invented/unit-test/calendar.pdf",
                "sha256": "a" * 64,
            }
        ],
        "calendar_day_proof": {
            "status": "COMPLETE",
            "basis": "OFFICIAL_SOURCE_CELLS",
            "unknown_days": [],
            "days": [
                {
                    "day": str(first + dt.timedelta(days=offset)),
                    "venues": ["05"]
                    if first + dt.timedelta(days=offset) in days
                    else [],
                    "state": "scheduled"
                    if first + dt.timedelta(days=offset) in days
                    else "closed",
                    "raw_sha256": "a" * 64,
                    "evidence_ref": f"invented-test-cell-{offset}",
                }
                for offset in range((last - first).days + 1)
            ],
        },
    }
    value["receipt_sha"] = digest(value)
    return value


def test_explicit_day_recipe_matches_the_original_raw_values(tmp_path):
    days = [dt.date(2026, 11, 14), dt.date(2026, 11, 15)]
    bundles, pages = (
        [bundle(tmp_path, day) for day in days],
        [page(tmp_path, day) for day in days],
    )
    original = history.extend_history(
        base_raw(), bundles, pages, through=days[-1], build_features=False
    )
    rolling = R.extend_rolling_history(
        base_raw(),
        bundles,
        pages,
        required_days=days,
        through=days[-1],
        calendar=calendar(days),
    )
    pd.testing.assert_frame_equal(original.raw_rows, rolling.raw_rows)
    assert original.audit["raw_rows_sha"] == rolling.audit["raw_rows_sha"]
    assert (
        rolling.audit["explained_races"] == 24
        and rolling.audit["unexplained_races"] == 0
    )


def test_new_scheduled_day_cannot_be_omitted_or_substituted_with_old_data(tmp_path):
    day = dt.date(2026, 11, 14)
    later = dt.date(2026, 11, 21)
    raw_bundles = [bundle(tmp_path, day)]
    with pytest.raises(ValueError, match="ROLLING_CALENDAR_REQUIRED_DAYS_DIFFER"):
        R.extend_rolling_history(
            base_raw(),
            raw_bundles,
            [],
            required_days=[day],
            through=later,
            calendar=calendar([day, later]),
        )
    with pytest.raises(ValueError, match="ROLLING_REQUIRED_DAY_RAW_MISSING"):
        R.extend_rolling_history(
            base_raw(),
            raw_bundles,
            [],
            required_days=[day, later],
            through=later,
            calendar=calendar([day, later]),
        )


def test_calendar_missing_venue_or_one_of_twelve_races_is_not_complete(tmp_path):
    day = dt.date(2026, 11, 14)
    raw_bundle = bundle(tmp_path, day, races=11)
    with pytest.raises(ValueError, match="ROLLING_CALENDAR_WHOLE_VENUE_SCOPE_MISSING"):
        R.extend_rolling_history(
            base_raw(),
            [raw_bundle],
            [],
            required_days=[day],
            through=day,
            calendar=calendar([day]),
        )


def test_missing_official_race_remains_not_ready(tmp_path):
    day = dt.date(2026, 11, 14)
    with pytest.raises(ValueError, match="ROLLING_OFFICIAL_RESULTS_NOT_READY"):
        R.extend_rolling_history(
            base_raw(),
            [bundle(tmp_path, day)],
            [page(tmp_path, day, races=11)],
            required_days=[day],
            through=day,
            calendar=calendar([day]),
        )


def test_a_non_race_day_is_not_added_to_the_result_watermark(tmp_path):
    day = dt.date(2026, 11, 14)
    with pytest.raises(ValueError, match="ROLLING_THROUGH_NOT_RESULT_WATERMARK"):
        R.extend_rolling_history(
            base_raw(),
            [bundle(tmp_path, day)],
            [],
            required_days=[day],
            through=dt.date(2026, 11, 16),
            calendar=calendar([day]),
        )


def test_calendar_requires_verified_status_and_original_bytes(tmp_path):
    from scripts.source_exclusive180.calendar import digest

    raw = tmp_path / "invented-calendar.html"
    raw.write_text("Invented unit-test calendar, never operational evidence")
    receipt = tmp_path / "calendar.json"
    value = {
        **calendar([dt.date(2026, 11, 14)]),
        "raw_files": [
            {"path": str(raw), "sha256": file_sha(raw), "source": "jra_official"}
        ],
    }
    for cell in value["calendar_day_proof"]["days"]:
        cell["raw_sha256"] = file_sha(raw)
    del value["receipt_sha"]
    value["receipt_sha"] = digest(value)
    receipt.write_text(json.dumps(value))
    assert (
        R.load_calendar(receipt, expected_sha=file_sha(receipt))["source"]
        == "jra_official"
    )
    raw.write_text("changed")
    with pytest.raises(ValueError, match="OFFICIAL_CALENDAR_RAW_SHA_DIFFERS"):
        R.load_calendar(receipt, expected_sha=file_sha(receipt))
    value["status"] = "NOT_READY"
    receipt.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="OFFICIAL_CALENDAR_NOT_VERIFIED"):
        R.load_calendar(receipt, expected_sha=file_sha(receipt))


def test_future_missing_raw_produces_not_ready_manifest_without_database_or_fallback(
    tmp_path, monkeypatch
):
    import horseracing_db.session as database
    from horseracing_training.jrdb_feature_cycle179 import store as stores
    from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
    from horseracing_training.source_exclusive180.dataset import native_frame_sha
    from scripts.source_exclusive180.calendar import digest

    # Test-only temporary storage. Production still enforces the owner checkout.
    real_store = stores.ArtifactStore
    monkeypatch.setattr(
        stores, "ArtifactStore", lambda root, owner_root=None: real_store(root)
    )
    monkeypatch.setattr(
        database, "create_db_engine", lambda *a, **k: pytest.fail("DB attempted")
    )
    base = real_store(tmp_path / "base")
    base.write_parquet("raw.parquet", base_raw())
    base.write_json(
        "manifest.json",
        {
            "status": "DATA_READY",
            "source_contract_version": VERSION,
            "source_contract_sha": CONTRACT_SHA,
            "identity_bytes_verified": True,
            "legacy_id_fallback": False,
            "raw_rows_sha": native_frame_sha(base_raw()),
            "raw_file_sha": file_sha(base.path("raw.parquet")),
            "history_watermark": {
                "status": "NATIVE_HISTORY_COMPLETE",
                "through": "2026-11-08",
                "unexplained_races": 0,
            },
        },
    )
    day = dt.date(2026, 11, 21)
    raw = tmp_path / "invented-calendar-original.html"
    raw.write_text("Invented unit-test source, not operational calendar evidence")
    value = calendar([day])
    value["raw_files"] = [
        {"source": "jra_official", "path": str(raw), "sha256": file_sha(raw)}
    ]
    for cell in value["calendar_day_proof"]["days"]:
        cell["raw_sha256"] = file_sha(raw)
    del value["receipt_sha"]
    value["receipt_sha"] = digest(value)
    calendar_path = tmp_path / "calendar.json"
    calendar_path.write_text(json.dumps(value))
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "source_contract_version": VERSION,
                "allowed_sources": ["jrdb", "jra_official"],
                "netkeiba_enabled": False,
                "jrdb_enabled": True,
                "near_post_source": "jra_official",
                "shared_limiter_enabled": True,
                "jrdb_interval_seconds": 5,
                "jra_official_interval_seconds": 10,
            }
        )
    )
    out = tmp_path / "output"
    result = R.export_rolling_history(
        out=out,
        base_root=base.root,
        base_receipt=base.path("manifest.json"),
        expected_base_receipt_sha=file_sha(base.path("manifest.json")),
        calendar_receipt=calendar_path,
        expected_calendar_receipt_sha=file_sha(calendar_path),
        required_days=[day],
        through=day,
        entry_raw_root=tmp_path / "missing-native-raw",
        official_roots=[tmp_path / "official"],
        policy_path=policy,
    )
    assert result["status"] == "NOT_READY"
    assert result["reasons"] == ["HISTORY_ENTRY_RAW_MISSING_OR_AMBIGUOUS"]
    assert (
        result["old_database_reads"]
        == result["legacy_mapping_reads"]
        == result["new_fits"]
        == 0
    )
    assert not (out / "raw.parquet").exists()
