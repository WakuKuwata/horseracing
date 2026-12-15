from pathlib import Path

import pytest

from scripts.source_exclusive180 import export as subject


@pytest.mark.parametrize(
    "suffix",
    [
        "artifacts/market_ev/rows_v5.parquet",
        "artifacts/jrdb/vocab/tree.json",
        "artifacts/jrdb/persons/map.json",
        "artifacts/source-exclusive180/legacy/anything",
    ],
)
def test_legacy_reads_are_refused(tmp_path, suffix):
    with subject.deny_legacy_and_external_access() as audit:
        with pytest.raises(ValueError, match="FORBIDDEN_LEGACY_FILE_READ"):
            (tmp_path / suffix).read_bytes()
    assert audit["legacy_file_attempts"] == 1


def test_http_fit_and_cached_legacy_lookup_are_refused():
    import httpx
    import lightgbm
    from horseracing_scrape.jrdb import upsert_jrdb, vocab

    with subject.deny_legacy_and_external_access() as audit:
        with httpx.Client() as client:
            with pytest.raises(ValueError, match="HTTP_FORBIDDEN"):
                client.get("https://example.invalid")
        with pytest.raises(ValueError, match="FIT_FORBIDDEN"):
            lightgbm.train({}, None)
        with pytest.raises(ValueError, match="LEGACY_VOCABULARY"):
            vocab.translator_or_none()
        with pytest.raises(ValueError, match="LEGACY_PERSON_MAP"):
            upsert_jrdb.load_person_map(None)
    assert audit == {
        "legacy_file_attempts": 0,
        "legacy_lookup_attempts": 2,
        "http_attempts": 1,
        "fit_attempts": 1,
    }


def test_main_db_refused_without_printing_private_dsn(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(
        "PRIVATE_TEST_URL",
        "postgresql+psycopg://private:secret@localhost:15432/horseracing",
    )
    assert (
        subject.main(
            ["--out", str(tmp_path / "out"), "--database-env", "PRIVATE_TEST_URL"]
        )
        == 2
    )
    text = capsys.readouterr().out
    assert "CANONICAL_ENDPOINT_NOT_REGISTERED" in text
    assert "private" not in text and "secret" not in text
    assert not (tmp_path / "out").exists()


def test_column_lineage_covers_raw_projection():
    from horseracing_training.source_exclusive180.dataset import CANONICAL_ROWS_SQL
    from sqlalchemy.sql import text

    columns = subject.column_lineage()["raw_columns"]
    assert len(columns) == 32
    assert all(not record["legacy_lookup"] for record in columns.values())
    assert "rh.jockey_id" not in CANONICAL_ROWS_SQL
    assert "rh.trainer_id" not in CANONICAL_ROWS_SQL
    assert Path(subject.ROOT).is_dir()
    assert text(CANONICAL_ROWS_SQL) is not None
