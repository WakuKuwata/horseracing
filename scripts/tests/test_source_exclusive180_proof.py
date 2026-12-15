import datetime as dt
import hashlib

import pandas as pd
import pytest
from horseracing_scrape.jrdb.layout import layout_for

from scripts.source_exclusive180.proof import (
    compare_supporting_raw_columns,
    corrected_column_lineage,
)


def member(tmp_path, kind, values):
    layout = layout_for(kind)
    line = bytearray(b" " * layout.data_length)
    for field in layout.fields:
        if field.name in values:
            line[field.slice] = str(values[field.name]).encode().ljust(field.length)
    raw = bytes(line) + b"\r\n"
    path = tmp_path / f"{kind}200104.txt"
    path.write_bytes(raw)
    return {
        "kind": kind,
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "variant": "archive",
        "fetched_at": "2026-11-16T00:00:00+00:00",
    }


def test_actual_raw_static_and_taxonomy_comparison_detects_difference(tmp_path):
    files = [
        member(
            tmp_path,
            "BAC",
            {
                "venue": "05",
                "yy": "20",
                "kai": "1",
                "day_hex": "1",
                "r": "01",
                "race_date": "20200104",
                "distance": "1600",
                "track_code": "1",
                "joken_code": "04",
                "prize_1_man": "500",
            },
        ),
        member(
            tmp_path,
            "UKC",
            {
                "blood_reg_no": "10000001",
                "birth_date": "20100310",
                "sire_line_code": "1001",
                "damsire_line_code": "2001",
            },
        ),
    ]
    raw = pd.DataFrame(
        [
            dict(
                race_id="202005010101",
                horse_id="2010000001",
                race_date=dt.date(2020, 1, 4),
                venue_code="05",
                race_number=1,
                distance=1600,
                track_type="芝",
                race_class="1勝",
                grade=None,
                prize_money=500,
                sire_line="1001",
                damsire_line="2001",
                age=10,
            )
        ]
    )
    result = compare_supporting_raw_columns(raw, files)
    assert not result["column_missing"]
    assert not result["column_mismatched"]
    raw.loc[0, "sire_line"] = "9999"
    assert compare_supporting_raw_columns(raw, files)["column_mismatched"] == {
        "sire_line": 1
    }


def test_corrected_lineage_excludes_tyb_odds_and_explains_canonical_weight():
    columns = corrected_column_lineage()["raw_columns"]
    assert "TYB odds are forbidden" in columns["odds"]["permitted_origin"]
    assert "KYI carried_weight" in columns["jockey_weight"]["permitted_origin"]
    assert "KYI initial" in columns["weight"]["permitted_origin"]


def test_unresolved_raw_evidence_never_creates_final_qualification(
    tmp_path, monkeypatch
):
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from scripts.source_exclusive180 import qualify

    monkeypatch.setattr(qualify, "ROOT", tmp_path)
    store = ArtifactStore(tmp_path)
    store.write_json("audit.json", {})
    store.write_json("export-receipt.json", {})
    store.write_json(
        "raw-column-proof.v2.json", {"status": "SUPPORTING_RAW_COLUMNS_UNRESOLVED"}
    )
    with pytest.raises(ValueError, match="RAW_COLUMN_PROOF_UNRESOLVED"):
        qualify.qualify(tmp_path)
    assert not store.path("qualification.final.json").exists()
