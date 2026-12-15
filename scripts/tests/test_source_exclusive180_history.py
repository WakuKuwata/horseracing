import datetime as dt

import pandas as pd
import pytest
from horseracing_scrape.jrdb.layout import layout_for

from scripts.source_exclusive180 import history as subject
from scripts.source_exclusive180.entries import decode_native_entries
from scripts.source_exclusive180.export import file_sha


def entry_bundle(tmp_path, day):
    common = {"venue": "05", "yy": "26", "kai": "5", "day_hex": "4", "r": "01"}
    definitions = {
        "BAC": {
            **common,
            "race_date": day.strftime("%Y%m%d"),
            "post_time": "1000",
            "distance": "1600",
            "track_code": "1",
            "head_count": "01",
            "joken_code": "04",
            "prize_1_man": "500",
        },
        "KYI": {
            **common,
            "horse_number": "01",
            "blood_reg_no": "23000001",
            "jockey_code": "30001",
            "trainer_code": "60001",
            "frame": "1",
            "sex_code": "1",
            "carried_weight": "550",
        },
        "UKC": {
            "blood_reg_no": "23000001",
            "birth_date": "20230301",
            "sire_line_code": "1001",
            "damsire_line_code": "2001",
        },
    }
    files = {}
    for kind, values in definitions.items():
        layout = layout_for(kind)
        raw = bytearray(b" " * layout.data_length)
        for field in layout.fields:
            if field.name in values:
                raw[field.slice] = values[field.name].encode().ljust(field.length)
        path = tmp_path / f"{kind}{day.strftime('%y%m%d')}.txt"
        path.write_bytes(bytes(raw) + b"\r\n")
        files[kind] = path
    return decode_native_entries(
        files=files,
        approved_shas={kind: file_sha(path) for kind, path in files.items()},
        day=day,
    )


def official_page(tmp_path, day, *, horse_id="2023000001"):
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
    values = {
        "place": "1",
        "num": "1",
        "horse": f'<a href="pw01dud00{horse_id}/AA">invented</a>',
        "age": "牡3",
        "weight": "55.0",
        "jockey": '<a href="pw04kmk001234/AA">invented rider</a>',
        "time": "1:35.0",
        "margin": "",
        "corner": "",
        "f_time": "35.0",
        "h_weight": "450(0)",
        "trainer": '<a href="pw05cmk005678/AA">invented trainer</a>',
        "pop": "1",
    }
    header = f'<div class="race_header"><div class="cell date">{day.year}年{day.month}月{day.day}日(土曜) 5回東京4日</div><div class="race_number"><img alt="1レース"></div><div class="cell course">1,600メートル(芝・左)</div></div>'
    table = (
        "<table><thead><tr>"
        + "".join(f'<th class="{column}"></th>' for column in columns)
        + "</tr></thead><tbody><tr>"
        + "".join(f'<td class="{column}">{values[column]}</td>' for column in columns)
        + "</tr></tbody></table>"
    )
    folder = tmp_path / (day.strftime("%Y%m%d") + horse_id)
    folder.mkdir()
    (folder / "url.txt").write_text("https://www.jra.go.jp/JRADB/accessS.html\n")
    path = folder / "20261116T010000000000Z.html"
    path.write_text(
        '<meta charset="utf-8"><div class="race_result_unit">'
        + header
        + table
        + "</div>"
    )
    return subject.verify_official_file(path, day)


def base_raw():
    return pd.DataFrame(
        [
            dict(
                race_id="202605050301",
                horse_id="2023000001",
                horse_number=1,
                race_date=dt.date(2026, 11, 8),
                frame=1,
                sex="牡",
                age=3,
                weight=450,
                weight_diff=0,
                jockey_weight=55.0,
                odds=2.0,
                popularity=1,
                running_style="1",
                jockey_id="jrdb:jockey:30001",
                trainer_id="jrdb:trainer:60001",
                going="良",
                weather="晴",
                distance=1600,
                venue_code="05",
                race_number=1,
                track_type="芝",
                race_class="1勝",
                grade=None,
                prize_money=500,
                finish_order=1,
                result_status="finished",
                margin_sec=0.0,
                last_3f=35.0,
                sire_line="1001",
                damsire_line="2001",
                horse_row_updated_at=pd.Timestamp("2026-11-08", tz="UTC"),
                odds_observed_fallback=False,
            )
        ]
    )


def test_raw_result_keys_extend_history_without_planned_person_or_fake_odds(tmp_path):
    day = dt.date(2026, 11, 14)
    result = subject.extend_history(
        base_raw(),
        [entry_bundle(tmp_path, day)],
        [official_page(tmp_path, day)],
        through=day,
    )
    assert result.audit["status"] == "NATIVE_HISTORY_COMPLETE"
    row = result.raw_rows.iloc[-1]
    assert row.horse_id == "2023000001" and row.finish_order == 1
    assert pd.isna(row.jockey_id) and pd.isna(row.trainer_id)
    assert pd.isna(row.odds) and pd.isna(row.running_style)
    feature = result.features.loc[result.features.race_date.dt.date.eq(day)].iloc[0]
    assert pd.isna(feature.jockey_starts_365) and pd.isna(feature.combo_starts_365)
    assert pd.isna(feature.is_fav) and pd.isna(feature.q_entropy_norm)
    assert result.audit["explicitly_unavailable"]["native_actual_jockey_ids"] == 1


def test_missing_requested_day_can_never_be_a_complete_watermark(tmp_path):
    day = dt.date(2026, 11, 14)
    with pytest.raises(ValueError, match="HISTORY_REQUESTED_DAY_BUNDLE_MISSING"):
        subject.extend_history(
            base_raw(),
            [entry_bundle(tmp_path, day)],
            [],
            through=dt.date(2026, 11, 15),
            build_features=False,
        )
    result = subject.extend_history(
        base_raw(), [entry_bundle(tmp_path, day)], [], through=day, build_features=False
    )
    assert result.audit["status"] == "NATIVE_HISTORY_INCOMPLETE"
    assert result.audit["unresolved_count"] == 1


def test_same_horse_number_with_different_blood_id_is_refused(tmp_path):
    day = dt.date(2026, 11, 14)
    with pytest.raises(ValueError, match="HISTORY_OFFICIAL_FULL_KEY_DIFFERS"):
        subject.extend_history(
            base_raw(),
            [entry_bundle(tmp_path, day)],
            [official_page(tmp_path, day, horse_id="2023000002")],
            through=day,
            build_features=False,
        )


def test_changed_official_bytes_are_refused(tmp_path):
    day = dt.date(2026, 11, 14)
    page = official_page(tmp_path, day)
    page.path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="HISTORY_OFFICIAL_BYTES_CHANGED"):
        subject.extend_history(
            base_raw(),
            [entry_bundle(tmp_path, day)],
            [page],
            through=day,
            build_features=False,
        )
