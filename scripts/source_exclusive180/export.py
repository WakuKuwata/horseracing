"""Read-only reproducible export of JRDB-native training history (no collection/fits)."""

from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager
import datetime as dt
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "artifacts/source-exclusive180/dataset-base"


def require(condition, code):
    if not condition:
        raise ValueError(code)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def peak_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def safe_progress(stage, **counts):
    require(peak_rss() <= 16 * 1024**3, "EXPORT_MEMORY_BUDGET_EXCEEDED")
    print(
        json.dumps({"stage": stage, "rss_peak_bytes": peak_rss(), **counts}), flush=True
    )


def forbidden_path(value):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return False
    path = Path(os.fsdecode(value)).absolute()
    target = str(path)
    return any(
        token in target
        for token in (
            "/artifacts/market_ev/",
            "/artifacts/jrdb/vocab/",
            "/artifacts/jrdb/persons/",
            "/artifacts/source-exclusive180/legacy/",
            "rows_v5.parquet",
        )
    )


@contextmanager
def deny_legacy_and_external_access():
    """Runtime spies fail before forbidden I/O, including cached translator use."""
    import httpx
    import lightgbm
    from horseracing_scrape.jrdb import upsert_jrdb, vocab

    observed = {
        "legacy_file_attempts": 0,
        "legacy_lookup_attempts": 0,
        "http_attempts": 0,
        "fit_attempts": 0,
    }
    original_open, original_io_open = builtins.open, io.open
    originals = []

    def checked(delegate):
        def call(path, *args, **kwargs):
            if forbidden_path(path):
                observed["legacy_file_attempts"] += 1
                raise ValueError("FORBIDDEN_LEGACY_FILE_READ")
            return delegate(path, *args, **kwargs)

        return call

    def deny(kind, code):
        def call(*_, **__):
            observed[kind] += 1
            raise ValueError(code)

        return call

    for owner, name, replacement in (
        (
            httpx.Client,
            "request",
            deny("http_attempts", "HTTP_FORBIDDEN_DURING_EXPORT"),
        ),
        (
            httpx.AsyncClient,
            "request",
            deny("http_attempts", "HTTP_FORBIDDEN_DURING_EXPORT"),
        ),
        (lightgbm, "train", deny("fit_attempts", "FIT_FORBIDDEN_DURING_EXPORT")),
        (
            vocab,
            "load_translator",
            deny("legacy_lookup_attempts", "LEGACY_VOCABULARY_FORBIDDEN"),
        ),
        (
            vocab,
            "translator_or_none",
            deny("legacy_lookup_attempts", "LEGACY_VOCABULARY_FORBIDDEN"),
        ),
        (
            upsert_jrdb,
            "load_person_map",
            deny("legacy_lookup_attempts", "LEGACY_PERSON_MAP_FORBIDDEN"),
        ),
    ):
        originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)
    builtins.open, io.open = checked(original_open), checked(original_io_open)
    try:
        yield observed
    finally:
        builtins.open, io.open = original_open, original_io_open
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)


def verify_registered_raws(connection, archive_root):
    """Verify every adopted canonical member against immutable DB file-version metadata."""
    from sqlalchemy import text

    kinds = ("BAC", "KYI", "UKC", "TYB", "SED", "SRB", "HJC")
    rows = list(
        connection.execute(
            text("""
        SELECT kind,data_date,variant,sha256,status,record_length,size_bytes
        FROM jrdb_files WHERE kind IN ('BAC','KYI','UKC','TYB','SED','SRB','HJC')
          AND data_date >= '2007-01-01' AND data_date <= '2026-11-08'
          AND status IN ('applied','partially_applied')
        ORDER BY data_date,kind,variant,sha256
    """)
        ).mappings()
    )
    cache, result = {}, []
    for i, item in enumerate(rows, 1):
        row = dict(item)
        day, kind, expected = row["data_date"], row["kind"], row["sha256"]
        folder = archive_root / kind / day.strftime("%Y%m%d")
        key = (kind, day)
        if key not in cache:
            require(
                folder.is_dir() and not folder.is_symlink(),
                "REGISTERED_RAW_FOLDER_MISSING",
            )
            digests = {}
            for path in sorted(folder.glob("*.txt")):
                require(not path.is_symlink(), "REGISTERED_RAW_SYMLINK_REFUSED")
                digests.setdefault(file_sha(path), []).append(path)
            cache[key] = digests
        require(expected in cache[key], "REGISTERED_RAW_SHA_UNAVAILABLE")
        path = cache[key][expected][0]
        require(path.stat().st_size == row["size_bytes"], "REGISTERED_RAW_SIZE_DIFFERS")
        result.append(
            {
                **row,
                "data_date": day.isoformat(),
                "path": str(path),
                "bytes_verified": True,
                "source": "jrdb",
            }
        )
        if i % 1000 == 0:
            safe_progress("VERIFYING_CANONICAL_RAW_BYTES", files=i, kinds=len(kinds))
    require(rows, "CANONICAL_RAW_REGISTRY_EMPTY")
    return result


def column_lineage():
    """Specification of each exported raw input, not an invented per-cell PIT claim."""
    fields = {}
    groups = {
        "BAC / race_static": [
            "race_date",
            "race_id",
            "venue_code",
            "race_number",
            "distance",
            "track_type",
            "race_class",
            "grade",
            "prize_money",
        ],
        "KYI / entry_static with UKC or blood-number birth year": [
            "horse_id",
            "horse_number",
            "frame",
            "sex",
            "age",
        ],
        "KYI, TYB or SED / carried weight": ["jockey_weight"],
        "TYB or SED / official changes": ["going", "weather", "weight", "weight_diff"],
        "SED formal / results and final price": [
            "odds",
            "popularity",
            "finish_order",
            "result_status",
            "margin_sec",
            "last_3f",
        ],
        "SED native / running style": ["running_style"],
        "UKC native / bloodline": ["sire_line", "damsire_line"],
        "raw selected SED (completed) or KYI (uncompleted)": [
            "jockey_id",
            "trainer_id",
        ],
        "JRDB write observation metadata / historical proxy only": [
            "horse_row_updated_at",
            "odds_observed_fallback",
        ],
    }
    for origin, columns in groups.items():
        for column in columns:
            fields[column] = {"permitted_origin": origin, "legacy_lookup": False}
    return {
        "raw_columns": fields,
        "baseline_features": "market_ev.build_features; native train-only vocabularies",
        "raw_members": "provenance canonical_raw_watermark; selected identity file receipts",
        "metadata_is_not_feature": ["horse_row_updated_at", "odds_observed_fallback"],
        "historical_revised": True,
        "point_in_time_verified": False,
    }


def export(out=DEFAULT_OUT, *, database_env="HORSERACING_SOURCE180_CANONICAL_URL"):
    from sqlalchemy import create_engine, event, text
    from sqlalchemy.engine import make_url
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    raw_url = os.environ.get(database_env)
    require(raw_url is not None, "CANONICAL_DATABASE_ENV_REQUIRED")
    url = make_url(raw_url)
    require(
        url.host in {"localhost", "127.0.0.1"}
        and url.port == 15432
        and url.database == "horseracing_jrdb"
        and not url.query,
        "CANONICAL_ENDPOINT_NOT_REGISTERED",
    )
    store = ArtifactStore(out, owner_root=ROOT)
    require(
        not any(
            store.path(name).exists()
            for name in (
                "raw.parquet",
                "features77.parquet",
                "audit.json",
                "export-receipt.json",
            )
        ),
        "EXPORT_ALREADY_EXISTS",
    )
    started = dt.datetime.now(dt.UTC)
    elapsed = time.perf_counter()
    engine = create_engine(url)
    statements = []

    def sql_guard(conn, cursor, statement, parameters, context, executemany):
        normalized = statement.strip().lower()
        require(
            normalized.startswith(("select", "show", "set transaction", "set local")),
            "DATABASE_WRITE_FORBIDDEN",
        )
        require(
            re.search(r"\b(id_mappings|jockeys|trainers)\b", normalized) is None,
            "LEGACY_DATABASE_LOOKUP_FORBIDDEN",
        )
        require(
            "rh.jockey_id" not in normalized and "rh.trainer_id" not in normalized,
            "LEGACY_PERSON_COLUMN_READ_FORBIDDEN",
        )
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", sql_guard)
    try:
        with deny_legacy_and_external_access() as spies:
            from horseracing_training.source_exclusive180 import dataset as native
            from horseracing_training.source_exclusive180 import contract
            from horseracing_training import market_ev

            safe_progress("READING_CANONICAL_SNAPSHOT")
            with engine.connect() as connection:
                connection.execute(
                    text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                )
                connection.execute(text("SET LOCAL statement_timeout='120s'"))
                schema = connection.execute(
                    text("SELECT version_num FROM alembic_version")
                ).scalar_one()
                database_oid = connection.execute(
                    text("""SELECT oid::text FROM pg_database
                    WHERE datname=current_database()""")
                ).scalar_one()
                raw, provenance = native.load_canonical_rows(connection)
                safe_progress(
                    "CANONICAL_ROWS_READ",
                    rows=len(raw),
                    races=int(raw.race_id.nunique()),
                )
                files = native.select_identity_files(
                    connection, ROOT / "artifacts/jrdb", raw_rows=raw
                )
                safe_progress("IDENTITY_VERSIONS_SELECTED", files=len(files))
                watermark = verify_registered_raws(connection, ROOT / "artifacts/jrdb")
                provenance.update(
                    schema_head=schema,
                    database_oid=database_oid,
                    canonical_raw_watermark=watermark,
                    canonical_raw_watermark_sha=identity_sha(watermark),
                )
                connection.rollback()
            safe_progress("CANONICAL_RAW_BYTES_VERIFIED", files=len(watermark))
            index = native.index_selected_identity_files(files)
            safe_progress(
                "RAW_IDENTITIES_INDEXED", files=len(files), rows=len(index.records)
            )
            result = native.build_native_dataset(raw, index, provenance=provenance)
            safe_progress(
                "NATIVE_FEATURES_BUILT",
                rows=len(result.features),
                races=int(result.features.race_id.nunique()),
            )
            require(
                result.audit["status"] == "DATA_READY"
                and result.audit["identity_bytes_verified"] is True,
                "NATIVE_DATA_NOT_READY",
            )
            require(
                not result.raw_rows.jockey_id.dropna()
                .str.startswith("jrdb:jockey:")
                .eq(False)
                .any()
                and not result.raw_rows.trainer_id.dropna()
                .str.startswith("jrdb:trainer:")
                .eq(False)
                .any(),
                "NON_NATIVE_PERSON_REMAINED",
            )
            require(len(result.features) == len(raw), "EXPORTED_FIELD_CHANGED")
            store.write_parquet("raw.parquet", result.raw_rows)
            store.write_parquet("features77.parquet", result.features)
            store.write_parquet("identities.parquet", result.identities)
            store.write_json("selected-files.json", files)
            store.write_json("audit.json", result.audit)
            store.write_json("provenance.json", provenance)
            source_paths = [
                Path(__file__),
                Path(native.__file__),
                Path(contract.__file__),
                Path(market_ev.__file__),
                Path(inspect.getfile(native.decode_field)),
                Path(inspect.getfile(native.build_meta)),
                Path(inspect.getfile(native.horse_id_from_blood_no)),
                ROOT / "scrape/src/horseracing_scrape/jrdb/layout/kyi.py",
                ROOT / "scrape/src/horseracing_scrape/jrdb/layout/sed.py",
                ROOT / "scrape/src/horseracing_scrape/jrdb/upsert_jrdb.py",
            ]
            receipt = {
                "schema_version": 1,
                "status": "NATIVE_BASE_DATASET_EXPORTED",
                "source_contract_sha": contract.CONTRACT_SHA,
                "source_contract_version": contract.VERSION,
                "started_at": started,
                "completed_at": dt.datetime.now(dt.UTC),
                "elapsed_seconds": time.perf_counter() - elapsed,
                "rows": len(raw),
                "races": int(raw.race_id.nunique()),
                "source_files": len(watermark),
                "identity_files": len(files),
                "rss_peak_bytes": peak_rss(),
                "rss_budget_bytes": 16 * 1024**3,
                "sql_statements_sha": identity_sha(statements),
                "legacy_source_guards": spies,
                "database_transactions": "REPEATABLE READ READ ONLY",
                "database_writes": 0,
                "http_requests": 0,
                "new_fits": 0,
                "point_in_time_verified": False,
                "historical_revised": True,
                "column_lineage_specification": column_lineage(),
                "source_code_hashes": {
                    str(p.relative_to(ROOT)): file_sha(p) for p in source_paths
                },
                "files": {
                    name: file_sha(store.path(name))
                    for name in (
                        "raw.parquet",
                        "features77.parquet",
                        "identities.parquet",
                        "selected-files.json",
                        "audit.json",
                        "provenance.json",
                    )
                },
            }
            require(
                peak_rss() <= receipt["rss_budget_bytes"],
                "EXPORT_MEMORY_BUDGET_EXCEEDED",
            )
            store.write_json("export-receipt.json", receipt)
            safe_progress(
                "NATIVE_BASE_DATASET_EXPORTED", rows=len(raw), files=len(watermark)
            )
            return receipt
    finally:
        engine.dispose()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--database-env", default="HORSERACING_SOURCE180_CANONICAL_URL")
    args = parser.parse_args(argv)
    try:
        export(args.out, database_env=args.database_env)
        return 0
    except Exception as error:
        reason = str(error)
        reason = (
            reason
            if re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", reason)
            else type(error).__name__
        )
        print(
            json.dumps(
                {
                    "status": "EXPORT_REFUSED",
                    "reason": reason,
                    "database_writes": 0,
                    "http_requests": 0,
                    "new_fits": 0,
                }
            ),
            flush=True,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
