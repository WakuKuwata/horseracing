"""Supplement native export with canonical job-file and exact-column source evidence."""

from __future__ import annotations

import hashlib
import inspect
import datetime as dt
import os
from collections import Counter, defaultdict
from pathlib import Path

from scripts.source_exclusive180.export import ROOT, column_lineage, file_sha

SCOPED_JOBS_SQL = """
WITH scoped AS (
 SELECT DISTINCT r.race_id FROM races r JOIN race_horses rh USING(race_id)
 WHERE rh.entry_status='started' AND r.race_date BETWEEN '2007-01-01' AND '2026-11-08'
 AND r.track_type<>'障'
), refs AS (
 SELECT p.ingestion_job_id id FROM race_field_provenance p JOIN scoped USING(race_id)
 UNION SELECT p.ingestion_job_id FROM race_horse_field_provenance p JOIN scoped USING(race_id)
)
SELECT j.ingestion_job_id::text job_id,j.source,j.status,j.summary->'files' files
FROM ingestion_jobs j JOIN refs ON refs.id=j.ingestion_job_id
ORDER BY j.ingestion_job_id
"""


def corrected_column_lineage():
    lineage = column_lineage()
    origins = lineage["raw_columns"]
    changes = {
        "race_id": "BAC race key, corroborated by selected KYI/SED full keys",
        "horse_id": "KYI blood-registration number, corroborated by selected SED full key",
        "age": "KYI entry; UKC birth date, otherwise blood-registration birth year",
        "jockey_weight": "KYI carried_weight (canonical entry_static)",
        "weight": "KYI initial body weight; TYB/SED accepted body_weight transitions",
        "weight_diff": "KYI initial body-weight difference; TYB/SED accepted body_weight transitions",
        "going": "SED race_going_weather agreement across result rows",
        "weather": "SED race_going_weather agreement across result rows",
        "odds": "SED final_win_odds through official result writer; TYB odds are forbidden",
        "popularity": "SED final_win_popularity through official result writer",
        "margin_sec": "SED finish_time -> result writer time difference against race winner",
    }
    for column, origin in changes.items():
        origins[column] = {"permitted_origin": origin, "legacy_lookup": False}
    lineage["schema_version"] = "native180-column-lineage-v2"
    lineage["qualification"] = (
        "Origin specification; qualification manifest determines actual-byte coverage"
    )
    return lineage


def function_hashes():
    from horseracing_scrape.jrdb import decode, files, ids, upsert_jrdb
    from horseracing_training import market_ev
    from horseracing_training.source_exclusive180 import dataset

    owners = {
        "canonical_rows": dataset.load_canonical_rows,
        "identity_selection": dataset.select_identity_files,
        "identity_decode": dataset.index_selected_identity_files,
        "native_projection": dataset.build_native_dataset,
        "native_frame_sha": dataset.native_frame_sha,
        "features77": market_ev.build_features,
        "fixed_record_split": decode.split_records,
        "field_decode": decode.decode_field,
        "file_decode": decode.decode_file,
        "file_metadata": files.build_meta,
        "race_key": ids.race_id_from_key,
        "blood_key": ids.horse_id_from_blood_no,
        "race_static": upsert_jrdb.race_values_of,
    }
    return {
        name: {
            "path": str(Path(inspect.getfile(fn)).relative_to(ROOT)),
            "qualified_name": fn.__qualname__,
            "source_sha256": hashlib.sha256(inspect.getsource(fn).encode()).hexdigest(),
        }
        for name, fn in owners.items()
    }


def save_partial_qualification(root):
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

    store = ArtifactStore(root, owner_root=ROOT)
    receipt = store.read_json("export-receipt.json")
    lineage = corrected_column_lineage()
    store.write_json("column-lineage-v2.json", lineage)
    qualification = {
        "status": "BASE_EXPORTED_PARTIAL_PROOF",
        "training_registration_permitted": False,
        "base_export_receipt_sha256": file_sha(store.path("export-receipt.json")),
        "original_audit_status_is_not_source_qualification": True,
        "column_lineage_sha": identity_sha(lineage),
        "source_functions": function_hashes(),
        "unresolved": [
            "BAC/UKC and any TYB bundle provenance must be linked to adopted job-file SHA",
            "Original export did not capture source byte hashes at start",
        ],
        "original_export_source_code_hashes": receipt["source_code_hashes"],
        "current_source_bytes_match_export_end": all(
            file_sha(ROOT / path) == sha
            for path, sha in receipt["source_code_hashes"].items()
        ),
        "source_start_end_byte_equality_verified": False,
        "source_files_last_modified_before_export_start": {
            path: (ROOT / path).stat().st_mtime_ns / 1e9
            for path in receipt["source_code_hashes"]
        },
        "historical_revised": True,
        "point_in_time_verified": False,
        "database_writes": 0,
        "http_requests": 0,
        "new_fits": 0,
    }
    store.write_json("qualification.partial.json", qualification)
    return qualification


def link_bundle_files(connection, archive_root, *, jobs_sql=SCOPED_JOBS_SQL):
    """Resolve adopted provenance jobs to all members, including supporting fetched files."""
    from sqlalchemy import text
    from scripts.source_exclusive180.export import require

    require(
        connection.execute(text("SHOW transaction_read_only")).scalar_one() == "on",
        "PROOF_DB_NOT_READ_ONLY",
    )
    require(
        connection.execute(text("SELECT current_database()")).scalar_one()
        == "horseracing_jrdb",
        "PROOF_DB_IDENTITY_DIFFERS",
    )
    jobs = [dict(row) for row in connection.execute(text(jobs_sql)).mappings()]
    members = {}
    for job in jobs:
        require(
            job["source"] == "jrdb" and isinstance(job["files"], list) and job["files"],
            "ADOPTED_JOB_FILES_MISSING",
        )
        for member in job["files"]:
            require(
                member["kind"] in {"BAC", "KYI", "UKC", "SED", "SRB", "HJC", "TYB"},
                "UNEXPECTED_JOB_FILE_KIND",
            )
            key = (member["kind"], member["data_date"], member["sha256"])
            evidence = members.setdefault(
                key, {**member, "source": "jrdb", "referenced_job_ids": []}
            )
            evidence["referenced_job_ids"].append(job["job_id"])
    digest_cache = {}
    for (kind, day, sha), member in sorted(members.items()):
        folder = Path(archive_root) / kind / day.replace("-", "")
        require(
            folder.is_dir() and not folder.is_symlink(), "BUNDLE_RAW_FOLDER_MISSING"
        )
        cache_key = (kind, day)
        if cache_key not in digest_cache:
            found = {}
            for path in sorted(folder.glob("*.txt")):
                require(not path.is_symlink(), "BUNDLE_RAW_SYMLINK_REFUSED")
                found.setdefault(file_sha(path), path)
            digest_cache[cache_key] = found
        require(sha in digest_cache[cache_key], "ADOPTED_BUNDLE_RAW_SHA_MISSING")
        member["path"] = str(digest_cache[cache_key][sha])
        member["bytes_verified"] = True
    return list(members.values()), jobs


def compare_supporting_raw_columns(raw, members):
    """Check BAC static values exactly and UKC taxonomy values against adopted raw bytes."""
    import pandas as pd
    from horseracing_scrape.jrdb.decode import decode_file, decode_field, split_records
    from horseracing_scrape.jrdb.files import build_meta
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
    from horseracing_scrape.jrdb.layout import layout_for
    from horseracing_scrape.jrdb.upsert_jrdb import race_values_of
    from scripts.source_exclusive180.export import require, safe_progress

    bac = defaultdict(lambda: defaultdict(set))
    ukc = defaultdict(lambda: defaultdict(set))
    static = [
        "race_date",
        "venue_code",
        "race_number",
        "distance",
        "track_type",
        "race_class",
        "grade",
        "prize_money",
    ]
    counts = Counter()

    def scalar(value):
        if value is None or pd.isna(value):
            return None
        if isinstance(value, (dt.datetime, pd.Timestamp, dt.date)):
            return pd.Timestamp(value).date().isoformat()
        return value

    for index, member in enumerate(members, 1):
        kind = member["kind"]
        if kind not in {"BAC", "UKC"}:
            continue
        path = Path(member["path"])
        raw_bytes = path.read_bytes()
        require(
            hashlib.sha256(raw_bytes).hexdigest() == member["sha256"],
            "BUNDLE_BYTES_CHANGED",
        )
        name = path.name.split(".")[0] + ".txt"
        meta = build_meta(
            name,
            raw_bytes,
            variant=member["variant"],
            fetched_at=dt.datetime.fromisoformat(member["fetched_at"]),
        )
        if kind == "BAC":
            decoded = decode_file(raw_bytes, meta, profile="jrdb_canonical")
            require(not decoded.rejected_rows, "SUPPORTING_RAW_REJECTED_RECORDS")
            for row in decoded.rows:
                rid = race_id_from_key(row.key, file_year=meta.data_date.year)
                if rid is None:
                    continue
                for column, value in race_values_of(row, rid).items():
                    if column in static:
                        bac[rid][column].add(scalar(value))
        else:
            layout = layout_for(kind)
            records, rejected, _ = split_records(raw_bytes, layout.record_length - 2)
            require(not rejected, "SUPPORTING_RAW_REJECTED_RECORDS")
            selected = [
                field
                for field in layout.fields
                if field.name
                in {"blood_reg_no", "birth_date", "sire_line_code", "damsire_line_code"}
            ]
            for line, _, data in records:
                values = {
                    field.name: decode_field(data, field, line) for field in selected
                }
                hid = horse_id_from_blood_no(
                    values["blood_reg_no"], race_year=meta.data_date.year
                )
                if hid is None:
                    continue
                for column in ("sire_line", "damsire_line"):
                    ukc[hid][column].add(scalar(values[column + "_code"]))
                birth = values["birth_date"]
                if birth is not None:
                    ukc[hid]["birth_year"].add(birth.year)
        counts[kind] += 1
        if (counts["BAC"] + counts["UKC"]) % 1000 == 0:
            safe_progress(
                "VERIFYING_SUPPORTING_RAW_COLUMNS",
                supporting_files=sum(counts.values()),
            )

    checked, missing, mismatched = Counter(), Counter(), Counter()
    races = raw.drop_duplicates("race_id")
    for row in races.itertuples():
        for column in static:
            candidates = bac[str(row.race_id)][column]
            checked[column] += 1
            if not candidates:
                missing[column] += 1
            elif scalar(getattr(row, column)) not in candidates:
                mismatched[column] += 1
    for row in raw.itertuples():
        for column in ("sire_line", "damsire_line"):
            actual = scalar(getattr(row, column))
            if actual is None:
                continue
            checked[column] += 1
            candidates = ukc[str(row.horse_id)][column]
            if not candidates:
                missing[column] += 1
            elif actual not in candidates:
                mismatched[column] += 1
        checked["age"] += 1
        years = ukc[str(row.horse_id)]["birth_year"] or {int(str(row.horse_id)[:4])}
        if scalar(row.age) not in {
            pd.Timestamp(row.race_date).year - year for year in years
        }:
            mismatched["age"] += 1
    return {
        "supporting_file_counts": dict(counts),
        "column_checked": dict(checked),
        "column_missing": dict(missing),
        "column_mismatched": dict(mismatched),
        "taxonomy_mode": "historical_revised_first_nonnull_horse_master; exact value occurs in adopted UKC raw",
        "point_in_time_verified": False,
    }


def run_proof(
    root,
    *,
    database_env="HORSERACING_SOURCE180_CANONICAL_URL",
    proof_name="raw-column-proof.json",
    members_name="adopted-bundle-files.json",
    include_earlier_master_evidence=False,
):
    from sqlalchemy import create_engine, event, text
    from sqlalchemy.engine import make_url
    from horseracing_training.jrdb_feature_cycle179.records import identity_sha
    from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
    from scripts.source_exclusive180.export import (
        deny_legacy_and_external_access,
        require,
        safe_progress,
    )

    store = ArtifactStore(root, owner_root=ROOT)
    require(not store.path(proof_name).exists(), "RAW_PROOF_ALREADY_EXISTS")
    base = store.read_json("export-receipt.json")
    code_paths = [ROOT / path for path in base["source_code_hashes"]] + [Path(__file__)]
    before = {str(path.relative_to(ROOT)): file_sha(path) for path in code_paths}
    started = dt.datetime.now(dt.UTC)
    with deny_legacy_and_external_access() as spies:
        url = make_url(os.environ[database_env])
        require(
            url.database == "horseracing_jrdb"
            and url.host in {"localhost", "127.0.0.1"}
            and url.port == 15432
            and not url.query,
            "PROOF_ENDPOINT_REFUSED",
        )
        engine = create_engine(url)

        def guard(conn, cursor, statement, parameters, context, many):
            require(
                statement.strip()
                .lower()
                .startswith(("select", "show", "with", "set transaction")),
                "PROOF_DB_WRITE_FORBIDDEN",
            )
            require(
                all(
                    token not in statement.lower()
                    for token in (
                        "id_mappings",
                        "jockeys",
                        "trainers",
                        "rh.jockey_id",
                        "rh.trainer_id",
                    )
                ),
                "PROOF_LEGACY_SQL_FORBIDDEN",
            )

        event.listen(engine, "before_cursor_execute", guard)
        try:
            with engine.connect() as connection:
                connection.execute(
                    text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                )
                jobs_sql = SCOPED_JOBS_SQL
                if include_earlier_master_evidence:
                    jobs_sql = jobs_sql.replace(
                        "r.race_date BETWEEN '2007-01-01' AND '2026-11-08'",
                        "r.race_date <= '2026-11-08'",
                    ).replace("AND r.track_type<>'障'", "")
                members, jobs = link_bundle_files(
                    connection, ROOT / "artifacts/jrdb", jobs_sql=jobs_sql
                )
                connection.rollback()
        finally:
            engine.dispose()
        safe_progress(
            "ADOPTED_BUNDLE_RAW_BYTES_VERIFIED", files=len(members), jobs=len(jobs)
        )
        store.write_json(members_name, members)
        raw = store.read_parquet("raw.parquet")
        comparison = compare_supporting_raw_columns(raw, members)
        after = {str(path.relative_to(ROOT)): file_sha(path) for path in code_paths}
        require(before == after, "PROOF_EXECUTING_SOURCE_BYTES_CHANGED")
        require(
            all(
                file_sha(store.path(name)) == sha for name, sha in base["files"].items()
            ),
            "BASE_EXPORT_FILES_CHANGED",
        )
        ready = not comparison["column_missing"] and not comparison["column_mismatched"]
        proof = {
            "status": "SUPPORTING_RAW_COLUMNS_VERIFIED"
            if ready
            else "SUPPORTING_RAW_COLUMNS_UNRESOLVED",
            "base_export_receipt_sha256": file_sha(store.path("export-receipt.json")),
            "adopted_bundle_files_sha": identity_sha(members),
            "adopted_bundle_kind_counts": dict(Counter(x["kind"] for x in members)),
            "adopted_job_metadata_sha": identity_sha(jobs),
            "adopted_job_selection_sql_sha": identity_sha(jobs_sql),
            "include_earlier_master_evidence": include_earlier_master_evidence,
            "comparison": comparison,
            "source_bytes_at_start": before,
            "source_bytes_at_end": after,
            "source_start_end_byte_equality_verified": True,
            "source_functions": function_hashes(),
            "started_at": started,
            "completed_at": dt.datetime.now(dt.UTC),
            "legacy_source_guards": spies,
            "database_transactions": "REPEATABLE READ READ ONLY",
            "database_writes": 0,
            "http_requests": 0,
            "new_fits": 0,
            "historical_revised": True,
            "point_in_time_verified": False,
        }
        store.write_json(proof_name, proof)
        safe_progress(
            proof["status"],
            files=len(members),
            mismatch_columns=len(comparison["column_mismatched"]),
            missing_columns=len(comparison["column_missing"]),
        )
        return proof
