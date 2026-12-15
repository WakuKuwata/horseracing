"""Invented raw JRDB records → native IDs/categories → complete as-of features."""

from __future__ import annotations

import copy
import datetime as dt
from types import SimpleNamespace

import pandas as pd
import pytest
from horseracing_scrape.jrdb.layout import layout_for

from horseracing_training.jrdb_feature_cycle179.records import canonical_frame_sha
from horseracing_training.source_exclusive180 import dataset as D


def raw_history():
    rows = []
    for year, day in [(2019, "2019-01-05"), (2020, "2020-01-04")]:
        for number in [1, 2]:
            rows.append(
                {
                    "race_id": f"{year}05010101",
                    "horse_id": f"201000000{number}",
                    "horse_number": number,
                    "race_date": pd.Timestamp(day),
                    "jockey_id": f"old-jockey-{number}",
                    "trainer_id": "old-trainer",
                    "frame": number,
                    "sex": "牡",
                    "age": year - 2010,
                    "weight": 450 + number,
                    "weight_diff": 0,
                    "jockey_weight": 55.0,
                    "odds": float(2 + number),
                    "popularity": number,
                    "running_style": str(number),
                    "sire_line": f"100{number}",
                    "damsire_line": "2001",
                    "venue_code": "05",
                    "race_number": 1,
                    "distance": 1600,
                    "track_type": "芝",
                    "going": "良",
                    "weather": "晴",
                    "race_class": "未勝利",
                    "grade": None,
                    "prize_money": 5000000,
                    "finish_order": number,
                    "result_status": "finished",
                    "margin_sec": number - 1.0,
                    "last_3f": 34.0 + number,
                    "odds_observed_fallback": False,
                    "horse_row_updated_at": pd.Timestamp(day, tz="UTC"),
                }
            )
    return pd.DataFrame(rows)


def provenance():
    return {
        "read_only": True,
        "isolation_level": "repeatable read",
        "export_database": "horseracing_jrdb",
        "source_counts": {
            name: {"jrdb_result" if name == "official_win_payouts" else "jrdb": 4}
            for name in D.SOURCE_TABLES
        },
    }


def write_file(tmp_path, day, rows, *, kind="SED", codes=None):
    layout = layout_for(kind)
    raw = bytearray()
    for row in rows.itertuples():
        values = {
            "venue": "05",
            "yy": f"{day.year % 100:02d}",
            "kai": "1",
            "day_hex": "1",
            "r": "01",
            "horse_number": f"{row.horse_number:02d}",
            "blood_reg_no": "1000000" + str(row.horse_number),
            "race_date": day.strftime("%Y%m%d"),
            "jockey_code": f"3000{row.horse_number}",
            "trainer_code": "60001",
        }
        values.update(codes or {})
        line = bytearray(b" " * layout.data_length)
        for field in layout.fields:
            if field.name in values:
                line[field.slice] = values[field.name].encode().ljust(field.length)
        raw.extend(line + b"\r\n")
    path = tmp_path / kind / day.strftime("%Y%m%d") / f"{kind}{day.strftime('%y%m%d')}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    receipt = {
        "source": "jrdb",
        "kind": kind,
        "data_date": day.isoformat(),
        "variant": "archive",
        "sha256": D.sha256_bytes(raw),
        "status": "applied",
        "fetched_at": "2026-11-16T00:00:00+00:00",
        "selected": True,
        "edition": "formal" if kind == "SED" else None,
    }
    return {"path": path, "receipt": receipt, "receipt_sha": D.identity_sha(receipt)}


@pytest.fixture
def bundle(tmp_path):
    raw = raw_history()
    files = [write_file(tmp_path, day, part) for day, part in raw.groupby(raw.race_date.dt.date)]
    return raw, files, D.index_selected_identity_files(files)


def build(raw, index, **kwargs):
    return D.build_native_dataset(raw, index, provenance=provenance(), **kwargs)


def test_selected_raw_builds_native_features_without_legacy_tables(bundle, monkeypatch):
    raw, _, index = bundle
    from horseracing_scrape.jrdb import upsert_jrdb, vocab

    def forbidden(*_, **__):
        raise AssertionError("legacy lookup touched")

    monkeypatch.setattr(vocab, "load_translator", forbidden)
    monkeypatch.setattr(upsert_jrdb, "load_person_map", forbidden)
    result = build(raw, index)
    assert len(result.features) == 4 and result.audit["baseline_features"] == 77
    assert set(result.raw_rows.jockey_id) == {"jrdb:jockey:30001", "jrdb:jockey:30002"}
    assert set(result.raw_rows.trainer_id) == {"jrdb:trainer:60001"}
    assert set(result.features.sire_line) == {"1001", "1002"}
    assert result.audit["identity_bytes_verified"] is True
    assert result.audit["point_in_time_verified"] is False
    assert result.audit["legacy_id_fallback"] is False
    changed = raw.assign(jockey_id="different-legacy", trainer_id="different-old-id")
    again = build(changed, index)
    assert result.audit["feature_rows_sha"] == again.audit["feature_rows_sha"]
    assert raw.jockey_id.str.startswith("old-").all()


def test_missing_raw_person_does_not_reuse_old_id_or_form_fake_combo(tmp_path):
    raw = raw_history()
    files = [
        write_file(tmp_path, day, part, codes={"jockey_code": "00000"})
        for day, part in raw.groupby(raw.race_date.dt.date)
    ]
    result = build(raw, D.index_selected_identity_files(files))
    assert result.raw_rows.jockey_id.isna().all()
    assert result.features.jockey_win_rate_all.isna().all()
    assert result.features.combo_win_rate_all.isna().all()
    assert result.audit["native_person_missing"]["jockey_id"] == 4


def test_unfinished_rows_require_kyi_not_formal_result(tmp_path):
    raw = raw_history().iloc[:2].copy()
    raw["result_status"] = None
    day = raw.race_date.iloc[0].date()
    sed = write_file(tmp_path, day, raw)
    with pytest.raises(ValueError, match="RAW_IDENTITY_FIELD_INCOMPLETE"):
        build(raw, D.index_selected_identity_files([sed]))
    kyi = write_file(tmp_path, day, raw, kind="KYI", codes={"jockey_code": "30009"})
    result = build(raw, D.index_selected_identity_files([sed, kyi]))
    assert set(result.raw_rows.jockey_id) == {"jrdb:jockey:30009"}
    assert not result.features.complete_results.any()


@pytest.mark.parametrize("source", ["netkeiba", "jra_van", "UNKNOWN"])
def test_foreign_or_unknown_source_is_rejected(bundle, source):
    raw, _, index = bundle
    proof = provenance()
    proof["source_counts"]["horses"] = {source: 4}
    with pytest.raises(ValueError, match="FORBIDDEN_SOURCE_IN_HISTORY"):
        D.build_native_dataset(raw, index, provenance=proof)


@pytest.mark.parametrize(
    "field,value",
    [
        ("read_only", False),
        ("isolation_level", "read committed"),
        ("export_database", "horseracing"),
    ],
)
def test_unverified_snapshot_is_rejected(bundle, field, value):
    raw, _, index = bundle
    proof = provenance()
    proof[field] = value
    with pytest.raises(ValueError, match="UNVERIFIED_CANONICAL_SNAPSHOT"):
        D.build_native_dataset(raw, index, provenance=proof)


@pytest.mark.parametrize(
    "column,value", [("running_style", "逃げ"), ("sire_line", "Sunday"), ("damsire_line", "100")]
)
def test_legacy_categories_cannot_enter_native_data(bundle, column, value):
    raw, _, index = bundle
    raw = raw.copy()
    raw.loc[0, column] = value
    with pytest.raises(ValueError, match="NON_NATIVE_CATEGORY_VALUE"):
        build(raw, index)


def test_native_unknown_codes_are_missing_and_counted(bundle):
    raw, _, index = bundle
    raw = raw.copy()
    raw.loc[0, "running_style"] = "9"
    raw.loc[0, "sire_line"] = "0000"
    result = build(raw, index)
    assert pd.isna(result.raw_rows.iloc[0].running_style)
    assert result.audit["unknown_native_categories_as_na"] == {"running_style": 1, "sire_line": 1}


@pytest.mark.parametrize("change", ["missing_record", "blood", "record_bytes"])
def test_unproven_or_changed_identity_is_rejected(bundle, change):
    raw, _, index = bundle
    records = index.records.copy()
    if change == "missing_record":
        records = records.iloc[1:]
    elif change == "blood":
        records.loc[0, "blood_reg_no"] = "10000009"
    else:
        records.loc[0, "jockey_code"] = "30099"
    altered = D.RawIdentityIndex(records, index.receipts, index.audit)
    with pytest.raises(ValueError, match="RAW_IDENTITY_INDEX_CHANGED"):
        build(raw, altered)


def test_dataframe_only_requires_explicit_unverified_mode(bundle):
    raw, _, index = bundle
    with pytest.raises(ValueError, match="VERIFIED_RAW_IDENTITY_INDEX_REQUIRED"):
        build(raw, index.records)
    result = build(raw, index.records, allow_unverified_identities=True)
    assert result.audit["status"] == "UNVERIFIED_IDENTITY_INPUT"
    assert result.audit["identity_bytes_verified"] is False


@pytest.mark.parametrize("change", ["bytes", "receipt", "duplicate", "held", "source", "sokuho"])
def test_raw_index_rejects_bad_binding_or_editions(bundle, change):
    _, files, _ = bundle
    selected = copy.deepcopy(files)
    if change == "bytes":
        selected[0]["path"].write_bytes(b"changed\r\n")
    elif change == "receipt":
        selected[0]["receipt"]["status"] = "held"
    elif change == "duplicate":
        selected.append(selected[0])
    else:
        receipt = selected[0]["receipt"]
        if change == "held":
            receipt["status"] = "held"
        if change == "source":
            receipt["source"] = "netkeiba"
        if change == "sokuho":
            receipt["edition"] = "sokuho"
        selected[0]["receipt_sha"] = D.identity_sha(receipt)
    with pytest.raises(ValueError):
        D.index_selected_identity_files(selected)


def test_source_sql_never_loads_legacy_person_ids():
    assert "rh.jockey_id" not in D.CANONICAL_ROWS_SQL
    assert "rh.trainer_id" not in D.CANONICAL_ROWS_SQL
    assert "id_mappings" not in D.CANONICAL_ROWS_SQL
    assert "NULL::text as jockey_id" in D.CANONICAL_ROWS_SQL


def test_streaming_frame_sha_matches_reference_date_normalization():
    frame = raw_history()
    reference = frame.copy()
    reference["race_date"] = reference.race_date.dt.strftime("%Y-%m-%d")
    assert D.native_frame_sha(frame) == canonical_frame_sha(reference)


class Result:
    def __init__(self, value):
        self.value = value

    def scalar_one(self):
        return self.value

    def mappings(self):
        return self.value

    def __iter__(self):
        return iter(self.value)


class ReadConnection:
    dialect = SimpleNamespace(name="postgresql")

    def __init__(self, rows=(), database="horseracing_jrdb", readonly="on"):
        self.rows, self.database, self.readonly = rows, database, readonly
        self.calls = []

    def execute(self, query, *_):
        sql = str(query)
        self.calls.append(sql)
        if "current_database" in sql:
            return Result(self.database)
        if "transaction_read_only" in sql:
            return Result(self.readonly)
        if "transaction_isolation" in sql:
            return Result("repeatable read")
        if "FROM jrdb_files" in sql:
            return Result(self.rows)
        assert not any(
            word in sql.lower() for word in ("id_mappings", "insert ", "update ", "delete ")
        )
        return Result([("jrdb", 4)])


def test_reader_checks_source_snapshot_and_never_selects_legacy_person_values(monkeypatch):
    raw = raw_history()
    conn = ReadConnection()
    seen = []

    def read_sql(query, connection, params):
        seen.append(str(query))
        assert params["since"] == dt.date(2007, 1, 1)
        return raw

    monkeypatch.setattr(D.pd, "read_sql", read_sql)
    frame, proof = D.load_canonical_rows(conn)
    assert frame is raw and proof["raw_rows_sha"] == D.native_frame_sha(raw)
    assert seen == [D.CANONICAL_ROWS_SQL]
    assert not any("id_mappings" in sql for sql in conn.calls)
    with pytest.raises(ValueError, match="CANONICAL_DATABASE_IDENTITY_DIFFERS"):
        D.load_canonical_rows(ReadConnection(database="horseracing"))
    with pytest.raises(ValueError, match="UNVERIFIED_CANONICAL_SNAPSHOT"):
        D.load_canonical_rows(ReadConnection(readonly="off"))


def file_registry(files):
    return [
        {
            "kind": f["receipt"]["kind"],
            "data_date": dt.date.fromisoformat(f["receipt"]["data_date"]),
            "variant": "archive",
            "sha256": f["receipt"]["sha256"],
            "status": "applied",
            "fetched_at": dt.datetime(2026, 11, 16, tzinfo=dt.UTC),
        }
        for f in files
    ]


def test_selector_limits_decoding_to_needed_days_and_kinds(bundle, tmp_path):
    raw, files, _ = bundle
    registry = file_registry(files)
    registry.append({**registry[0], "kind": "KYI"})
    selected = D.select_identity_files(ReadConnection(registry), tmp_path, raw_rows=raw)
    assert len(selected) == 2 and all(f["receipt"]["kind"] == "SED" for f in selected)
    assert all(f["receipt_sha"] == D.identity_sha(f["receipt"]) for f in selected)
    ambiguous = registry + [{**registry[0], "sha256": "f" * 64}]
    with pytest.raises(ValueError, match="AMBIGUOUS_SELECTED_IDENTITY_VERSION"):
        D.select_identity_files(ReadConnection(ambiguous), tmp_path, raw_rows=raw)
    with pytest.raises(ValueError, match="SELECTED_IDENTITY_DAYS_INCOMPLETE"):
        D.select_identity_files(ReadConnection([]), tmp_path, raw_rows=raw)


def test_short_person_codes_follow_the_business_decoder_zero_padding(tmp_path):
    raw = raw_history().iloc[:2]
    day = raw.race_date.iloc[0].date()
    selected = write_file(tmp_path, day, raw, codes={"jockey_code": "12"})
    result = build(raw, D.index_selected_identity_files([selected]))
    assert set(result.raw_rows.jockey_id) == {"jrdb:jockey:00012"}


@pytest.mark.parametrize("change", ["year", "surrogate", "duplicate", "future"])
def test_invalid_field_or_history_boundary_is_rejected(bundle, change):
    raw, _, index = bundle
    raw = raw.copy()
    if change == "year":
        raw.loc[0, "race_id"] = "202605010101"
    elif change == "surrogate":
        raw.loc[0, "horse_id"] = "nk:2010000001"
    elif change == "duplicate":
        raw = pd.concat([raw, raw.iloc[:1]], ignore_index=True)
    else:
        raw.loc[0, "race_date"] = pd.Timestamp("2027-01-01")
    with pytest.raises(ValueError):
        build(raw, index)
