"""Private, file-only full-field consistency ledger. No labels, zeroes or fitting.

The supervisor exposes only aggregate counts. Detailed outputs and errors stay
under coordinator-private until initial image readings have been sealed.
"""

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
import gzip
import hashlib
import importlib
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]
SOURCE = "scripts/roi_explore/highhit_pdf_fullfield_join_20261108/join.py"
TEST = "scripts/roi_explore/highhit_pdf_fullfield_join_20261108/test_join.py"
PLAN = "docs/plan/highhit-pdf-fullfield-join-20261108.md"
RAW = "artifacts/highhit-inventory-20261107/db-results.parquet"
DIMENSIONS = "artifacts/143-existing-feature-roi/data/races.parquet"
PRODUCER = "scripts/roi_explore/highhit_inventory_20261107.py"
EVIDENCE = (
    "artifacts/highhit-pdf-payout-fullfield-join-design-20261108/raw-producer-source-review.json",
    "artifacts/highhit-pdf-payout-fullfield-join-design-20261108/status-source-review.json",
    "artifacts/highhit-pdf-payout-fullfield-join-design-20261108/schema-inventory.json",
)
OUTPUT_PREFIX = "artifacts/highhit-pdf-fullfield-join-20261108/"
RAW_COLUMNS = (
    "race_id", "race_date", "horse_id", "horse_number", "entry_status",
    "result_status", "finish_order", "n_started", "n_entries",
    "entry_created_at", "entry_updated_at", "result_created_at", "result_updated_at",
)
DIM_COLUMNS = ("race_id", "race_date", "venue_code", "race_number")
LIMITS = {
    "candidate_races": 821, "scheduled_panels": 840,
    "returned_raw_rows": 100000, "returned_dimension_rows": 100000,
    "qualified_started_rows": 14778, "source_file_bytes": 536870912,
    "source_files_bytes": 1073741824,
    "projected_compressed_bytes": 67108864,
    "projected_uncompressed_bytes": 268435456,
    "projected_rowgroup_rows": 1000000,
    "source_IO_estimate_bytes": 4294967296,
    "wall_seconds": 60, "RSS_bytes": 1073741824,
    "gzip_line_bytes": 16777216, "gzip_stream_bytes": 536870912,
    "gzip_rows": 2500000,
}
NOTES = (
    "同着", "出走取消", "取消", "競走除外", "除外", "競走中止", "競走の中止",
    "失格", "特払", "特払い", "返還", "不成立", "発売なし", "発売せず", "発売しない",
)
VENUES = {"福島": "03", "新潟": "04", "東京": "05", "中山": "06", "中京": "07", "京都": "08"}
EXTRA_HASH_ONLY = {
    PRODUCER, "db/src/horseracing_db/enums.py", "db/src/horseracing_db/models/core.py",
    "db/src/horseracing_db/constraints.py", "ingest/src/horseracing_ingest/mapping.py",
    "ingest/src/horseracing_ingest/layout.py", "features/src/horseracing_features/loader.py",
    "db/src/horseracing_db/validation.py", "db/src/horseracing_db/labels.py",
    "scripts/roi_explore/highhit_forward_evaluation_20261107/retry01.py",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def same(left, right, reason):
    require(canonical(left) == canonical(right), reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def path_for(name, require_file=True):
    require(type(name) is str and not Path(name).is_absolute(), "relative_path_required")
    require(name in EXTRA_HASH_ONLY or name == DIMENSIONS or name.startswith(("artifacts/highhit-", "scripts/roi_explore/highhit_pdf_", "docs/plan/highhit-pdf-")), "repository_path_scope")
    p = ROOT / name
    require(p.resolve().is_relative_to(ROOT) and not p.is_symlink(), "repository_path_escape")
    if require_file:
        require(p.is_file(), "repository_file_missing")
    return p


def syncdir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    syncdir(path.parent)
    require(path.read_bytes() == data, "durable_JSON_readback")


def json_default(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def save_stream(path, rows):
    count = size = 0
    expected = hashlib.sha256()
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            for row in rows:
                data = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, default=json_default).encode() + b"\n"
                count += 1
                size += len(data)
                require(len(data) <= LIMITS["gzip_line_bytes"] and size <= LIMITS["gzip_stream_bytes"] and count <= LIMITS["gzip_rows"], "output_stream_cap")
                expected.update(data)
                gz.write(data)
        raw.flush()
        os.fsync(raw.fileno())
    syncdir(path.parent)
    observed = hashlib.sha256()
    actual_count = actual_size = 0
    with gzip.open(path, "rb") as f:
        while line := f.readline(LIMITS["gzip_line_bytes"] + 1):
            actual_count += 1
            actual_size += len(line)
            require(len(line) <= LIMITS["gzip_line_bytes"] and actual_size <= LIMITS["gzip_stream_bytes"] and actual_count <= LIMITS["gzip_rows"], "output_readback_cap")
            observed.update(line)
    require((actual_count, actual_size, observed.hexdigest()) == (count, size, expected.hexdigest()), "durable_stream_readback")
    return {"rows": count, "uncompressed_bytes": size, "sha256": sha(path)}


class Frozen:
    def __init__(self, mapping):
        require(type(mapping) is dict and mapping, "input_bindings_required")
        self.mapping = mapping
        self.sizes = {name: path_for(name).stat().st_size for name in mapping}
        require(all(n <= LIMITS["source_file_bytes"] for n in self.sizes.values()) and sum(self.sizes.values()) <= LIMITS["source_files_bytes"], "all_repository_sourcefile_size_cap")
        self.estimated_IO_bytes = 0
        self.check()

    def check(self):
        for name, expected in self.mapping.items():
            self.account(name)
            require(type(expected) is str and len(expected) == 64 and sha(path_for(name)) == expected, "frozen_repository_input_changed")

    def account(self, name):
        self.estimated_IO_bytes += self.sizes[name]
        require(self.estimated_IO_bytes <= LIMITS["source_IO_estimate_bytes"], "estimated_sourcefile_IO_cap")

    def path(self, name):
        require(name in self.mapping, "unbound_input")
        require(Path(name).suffix.lower() != ".pdf" and name not in EXTRA_HASH_ONLY, "hash_only_file_cannot_be_parsed")
        self.account(name)
        return path_for(name)

    def read(self, name):
        return json.loads(self.path(name).read_bytes())


def libraries():
    sys.dont_write_bytecode = True
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    loaded = {}
    for name in ("numpy", "pandas", "pyarrow", "pyarrow.parquet", "pyarrow.dataset", "pyarrow.compute", "pyarrow.fs"):
        loaded[name] = importlib.import_module(name)
    loaded["pyarrow"].set_cpu_count(1)
    loaded["pyarrow"].set_io_thread_count(1)
    return loaded


def loaded_origins():
    origins = {}
    for name, module in list(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if not origin:
            continue
        p = Path(origin)
        if p.suffix == ".pyc":
            try:
                p = Path(importlib.util.source_from_cache(str(p)))
            except ValueError:
                pass
        if p.is_file():
            origins[name] = str(p.resolve())
    return origins


def runtime_description():
    packages = libraries()
    origins = loaded_origins()
    paths = {Path(p) for p in origins.values()} | {Path(sys.executable).resolve()}
    for name in ("numpy", "pandas", "pyarrow"):
        package = Path(packages[name].__file__).resolve().parent
        roots = [package, package.parent / (name + ".libs")]
        for folder in roots:
            if folder.is_dir():
                for p in folder.rglob("*"):
                    if p.is_file() and p.suffix in {".py", ".so", ".dylib", ".pyd"}:
                        paths.add(p.resolve())
    return {
        "python": platform.python_version(), "executable": str(Path(sys.executable).resolve()),
        "package_versions": {name: version(name) for name in ("pyarrow", "pandas", "numpy")},
        "runtime_files_sha256": {str(p): sha(p) for p in sorted(paths)},
        "loaded_origins": origins,
        "native_scope": "Actual Python-extension origins and package native files; OS shared-cache images are not individually hashed here.",
        "PDF591_is_inherited_evidence_not_join_runtime": True,
    }


def check_runtime(record, files):
    libraries()
    require(record["python"] == platform.python_version() == "3.12.13", "join_python_version")
    require(record["executable"] == str(Path(sys.executable).resolve()), "join_executable_origin")
    same(record["package_versions"], {name: version(name) for name in ("pyarrow", "pandas", "numpy")}, "join_package_versions")
    mapping = record["runtime_files_sha256"]
    require(record["executable"] in mapping and mapping, "join_runtime_closure_required")
    for name, expected in mapping.items():
        p = Path(name)
        require(p.is_absolute() and p.is_file() and sha(p) == expected, "join_runtime_SHA")
    bound = set(mapping) | {str(path_for(name).resolve()) for name in files.mapping}
    origins = loaded_origins()
    require(set(origins.values()) <= bound, "unbound_actual_loaded_origin")
    return origins


def closure(directory, manifest):
    require(directory.is_dir() and not directory.is_symlink(), "input_directory_scope")
    entries = list(directory.rglob("*"))
    require(not any(p.is_symlink() for p in entries) and all(p.is_file() or p.is_dir() for p in entries), "directory_special_or_symlink")
    require({str(p.relative_to(directory)) for p in entries if p.is_file()} == set(manifest) | {"files-sha256.json"}, "input_actual_file_closure")
    require(not (directory / "global-failure.json").exists(), "input_failed_prefix")


def read_stream(files, name, metadata):
    require(files.mapping.get(name) == metadata["compressed_sha256"], "stream_compressed_binding")
    h, rows, size = hashlib.sha256(), [], 0
    with gzip.open(files.path(name), "rb") as f:
        while line := f.readline(LIMITS["gzip_line_bytes"] + 1):
            size += len(line)
            require(len(line) <= LIMITS["gzip_line_bytes"] and size <= LIMITS["gzip_stream_bytes"] and len(rows) < LIMITS["gzip_rows"], "input_stream_cap")
            h.update(line)
            rows.append(json.loads(line))
    same([len(rows), size, h.hexdigest()], [metadata["records"], metadata["uncompressed_bytes"], metadata["uncompressed_sha256"]], "stream_content_manifest")
    return rows


def parquet_metadata(path, columns, pq):
    file = pq.ParquetFile(path)
    schema = file.schema_arrow
    require(set(columns) <= set(schema.names), "missing_projected_column")
    strings = {"race_id", "horse_id", "entry_status", "result_status", "venue_code"}
    integers = {"horse_number", "finish_order", "n_started", "n_entries", "race_number"}
    for name in columns:
        dtype = str(schema.field(name).type)
        if name in strings:
            require(dtype in {"string", "large_string"}, "projected_string_schema")
        elif name in integers:
            require(dtype in {"int8", "int16", "int32", "int64"}, "projected_integer_schema")
        elif name == "race_date":
            require(dtype in {"date32[day]", "date64[ms]", "string", "large_string"} or dtype.startswith("timestamp["), "projected_date_schema")
        else:
            require(dtype.startswith("timestamp["), "projected_provenance_timestamp_schema")
    compressed = uncompressed = max_rows = 0
    groups = []
    for i in range(file.metadata.num_row_groups):
        group = file.metadata.row_group(i)
        max_rows = max(max_rows, group.num_rows)
        selected = [group.column(j) for j in range(group.num_columns) if group.column(j).path_in_schema in columns]
        c = sum(col.total_compressed_size for col in selected)
        u = sum(col.total_uncompressed_size for col in selected)
        compressed += c
        uncompressed += u
        groups.append({"rowgroup": i, "rows": group.num_rows, "projected_compressed_bytes": c, "projected_uncompressed_bytes": u})
    require(compressed <= LIMITS["projected_compressed_bytes"] and uncompressed <= LIMITS["projected_uncompressed_bytes"] and max_rows <= LIMITS["projected_rowgroup_rows"], "projected_rowgroup_cap")
    return {"columns": list(columns), "projected_schema": [{"name": name, "type": str(schema.field(name).type), "nullable": schema.field(name).nullable} for name in columns], "sourcefile_bytes": path.stat().st_size, "rowgroups": groups, "projected_compressed_bytes": compressed, "projected_uncompressed_bytes": uncompressed, "statistics_inspected": False, "physical_decode_target_only_proven": False}


def integer(value, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or int(value) != value or value < minimum:
        return None
    return int(value)


def calendar_day(value):
    if isinstance(value, datetime):
        if value.tzinfo is not None or value.time().isoformat() != "00:00:00":
            return None
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if type(value) is str:
        try:
            parsed = date.fromisoformat(value)
            return value if parsed.isoformat() == value else None
        except ValueError:
            return None
    return None


def note_scan(records):
    visible = [row for row in sorted(records, key=lambda r: r["index"]) if row["admission"] != "GENERATED_WHITESPACE_ONLY"]
    tokens = ["".join(c for c in row["text"] if not c.isspace()) for row in visible]
    text = "".join(tokens)
    spans, cursor = [], 0
    for row, token in zip(visible, tokens, strict=True):
        spans.append((cursor, cursor + len(token), row))
        cursor += len(token)
    found = []
    for literal in NOTES:
        at = text.find(literal)
        while at >= 0:
            selected = [row for start, end, row in spans if start < at + len(literal) and end > at]
            found.append({"literal": literal, "offset": at, "character_refs": [{"page0": row["page0"], "index": row["index"], "origin": row["origin"], "font_sha256": row["font_sha256"], "code": row["code"], "admission": row["admission"]} for row in selected]})
            at = text.find(literal, at + 1)
    return found


def reconcile(panel, entries, dimensions, notes):
    """Pure normal-branch ledger. No probabilities, returns, y labels or zero fill."""
    flags = {
        "db_fullfield_verified": False, "db_rank_status_verified": False,
        "pdf_row_order_matched": False, "stopped_tail_internal_order_proven": False,
        "pdf_note_literal_scan_complete": True, "pdf_explicit_notes_classified": False,
        "pdf_status_annotation_observed": bool(notes), "positive_pairs_complete": False,
        "original_image_amount_QA_passed": False, "settlement_fact_qualified": False,
        "forecast_k_asof_known": False, "model_training_eligible": False,
        "price_comparison_eligible": False,
    }
    ledger = {"catalog_index": panel["catalog_index"], "physical_panel_slot": panel["physical_panel_slot"], "race_id": panel.get("race_id"), "race_date": panel.get("race_date"), "printed_race_number": panel.get("race"), "program_race_number_annotation": panel.get("program_race_number_annotation"), "flags": flags, "status": "HELD", "reasons": [], "notes": notes, "labels_released": 0, "zero_labels_generated": 0}
    ledger["reason_policy"] = "First blocking check stops dependent later checks; unreached checks are not certified."

    def held(reason):
        ledger["reasons"].append(reason)
        return ledger

    rid = panel.get("race_id")
    if type(rid) is not str or len(rid) != 12 or not rid.isascii() or not rid.isdecimal():
        return held("HELD_ID_DATE_DIMENSION_MISMATCH")
    expected = f"{panel['year']:04d}{VENUES.get(panel['venue'], '??')}{panel['kai']:02d}{panel['nichime']:02d}{panel['race']:02d}"
    if rid != expected or panel.get("program_annotation_remapped") is not False:
        return held("HELD_ID_DATE_DIMENSION_MISMATCH")
    if len(dimensions) != 1:
        return held("HELD_MISSING_RACE_DIMENSIONS")
    dim = dimensions[0]
    if dim["race_id"] != rid or calendar_day(dim["race_date"]) != panel["race_date"] or dim["venue_code"] != rid[4:6] or integer(dim["race_number"], 1) != panel["race"]:
        return held("HELD_ID_DATE_DIMENSION_MISMATCH")
    if not entries:
        return held("HELD_MISSING_RESULT_FIELD")
    ids, seen_numbers = set(), set()
    for row in entries:
        horse, number = row["horse_id"], row["horse_number"]
        if row["race_id"] != rid or calendar_day(row["race_date"]) != panel["race_date"]:
            return held("HELD_ID_DATE_DIMENSION_MISMATCH")
        if type(horse) is not str or not horse or horse.strip() != horse or horse in ids:
            return held("HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY")
        ids.add(horse)
        if number is not None:
            number = integer(number, 1)
            if number is None or number in seen_numbers:
                return held("HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY")
            seen_numbers.add(number)
        if row["entry_status"] not in {"started", "cancelled", "excluded"}:
            return held("HELD_UNKNOWN_ENTRY_STATUS")
    started = [row for row in entries if row["entry_status"] == "started"]
    if any(integer(row["n_entries"], 1) != len(entries) or integer(row["n_started"], 0) != len(started) for row in entries):
        return held("HELD_ENTRY_COUNT_MISMATCH")
    if any(integer(row["horse_number"], 1) is None or integer(row["horse_number"], 1) > 18 for row in started):
        return held("HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY")
    if any(row["result_status"] is not None or row["finish_order"] is not None for row in entries if row["entry_status"] != "started"):
        return held("HELD_NONSTARTER_RESULT_CONTRADICTION")
    if any(row["result_status"] == "disqualified" for row in started):
        return held("HELD_DISQUALIFIED_NOT_SUPPORTED")
    if any(row["result_status"] not in {"finished", "stopped"} for row in started):
        return held("HELD_UNKNOWN_OR_MISSING_STARTED_RESULT")
    strip = panel["field_horse_numbers"]
    nonstarted_numbers = {integer(row["horse_number"], 1) for row in entries if row["entry_status"] != "started"}
    if set(strip) & nonstarted_numbers:
        return held("HELD_NOT_SUPPORTED_NONSTARTER_ROW")
    if len(strip) != len(set(strip)) or len(strip) != len(started) or set(strip) != {int(row["horse_number"]) for row in started}:
        return held("HELD_ROW_ORDER_OR_STOPPED_SET_MISMATCH")
    flags["db_fullfield_verified"] = True
    finished = [row for row in started if row["result_status"] == "finished"]
    ranks = [integer(row["finish_order"], 1) for row in finished]
    if None in ranks:
        return held("HELD_FINISHED_RANK_INVALID_OR_GAPPED")
    if len(ranks) != len(set(ranks)):
        ledger["status"] = "EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE"
        return held("EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE")
    if sorted(ranks) != list(range(1, len(ranks) + 1)):
        return held("HELD_FINISHED_RANK_INVALID_OR_GAPPED")
    stopped = [row for row in started if row["result_status"] == "stopped"]
    if any(row["finish_order"] is not None and integer(row["finish_order"], 0) != 0 for row in stopped):
        return held("HELD_UNKNOWN_OR_MISSING_STARTED_RESULT")
    flags["db_rank_status_verified"] = True
    finished_order = [int(row["horse_number"]) for row in sorted(finished, key=lambda r: r["finish_order"])]
    stopped_set = {int(row["horse_number"]) for row in stopped}
    if strip[:len(finished_order)] != finished_order or set(strip[len(finished_order):]) != stopped_set:
        return held("HELD_ROW_ORDER_OR_STOPPED_SET_MISMATCH")
    flags["pdf_row_order_matched"] = True
    ledger.update(printed_headcount=panel["printed_headcount"], strip_count=len(strip), raw_all_entry_count=len(entries), raw_started_count=len(started), pdf_field_horse_numbers=strip, db_finished_order=finished_order, db_stopped_numbers=sorted(stopped_set), printed_count_semantics_confirmed=False, sale_start_headcount=None)
    if notes:
        if any(row["literal"] == "同着" for row in notes):
            ledger["status"] = "EXCLUDED_PDF_EXPLICIT_DEAD_HEAT_NOTE"
            return held("PDF_EXPLICIT_DEAD_HEAT_NOTE")
        if any(row["literal"] in {"特払", "特払い", "返還", "不成立", "発売なし", "発売せず", "発売しない"} for row in notes):
            return held("HELD_UNSUPPORTED_SPECIAL_PAYMENT")
        return held("HELD_PDF_NOTE_ROLE_NOT_SUPPORTED")
    pairs = panel["positive_pairs"]
    winners = {}
    for kind, counts in (("win", {1}), ("place", {2, 3})):
        values = pairs[kind]
        numbers = [integer(row["horse_number"], 1) for row in values]
        if len(values) not in counts or None in numbers or len(numbers) != len(set(numbers)) or not set(numbers) <= set(strip):
            return held("HELD_PAYOUT_RESULT_SET_DISAGREEMENT")
        if any(type(row["payout_yen"]) is not int or row["payout_yen"] < 100 or row["payout_yen"] % 10 or row["stake_yen"] != 100 for row in values):
            return held("HELD_UNSUPPORTED_SPECIAL_PAYMENT")
        physical = {int(row["horse_number"]) for row in finished if integer(row["finish_order"], 1) <= len(values)}
        if set(numbers) != physical:
            return held("HELD_PAYOUT_RESULT_SET_DISAGREEMENT")
        winners[kind] = sorted(numbers)
    if not set(winners["win"]) <= set(winners["place"]):
        return held("HELD_PAYOUT_RESULT_SET_DISAGREEMENT")
    flags["positive_pairs_complete"] = True
    ledger.update(status="JOIN_CONSISTENT_PENDING_QA", observed_positive_winner_numbers=winners, observed_place_positive_count=len(pairs["place"]))
    return ledger


def memory_peak_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def worker(protocol_path, private, expected_sha):
    retained = protocol_path.read_bytes()
    require(hashlib.sha256(retained).hexdigest() == expected_sha, "retained_protocol_identity")
    protocol = json.loads(retained)
    required = {"schema_version", "inputs_and_source_sha256", "runtime", "limits", "privacy", "outputs", "monitor", "candidate_protocol_path", "candidate_output_root", "candidate_audit_path", "bridge_audit_path", "auxiliary_structure_supplement_path", "raw_results_path", "race_dimensions_path"}
    require(set(protocol) == required and protocol["schema_version"] == 1, "protocol_schema")
    same(protocol["limits"], LIMITS, "fixed_limits")
    same(protocol["privacy"], {"details": "coordinator-private", "public": "aggregate-only", "initial_image_reads_sealed": False, "result_auditor_is_initial_reader": False}, "privacy_role_contract")
    require(private.resolve() == (ROOT / protocol["outputs"]["private"]).resolve(), "frozen_private_destination")
    require(protocol["raw_results_path"] == RAW and protocol["race_dimensions_path"] == DIMENSIONS, "fixed_raw_and_dimension_sources")
    files = Frozen(protocol["inputs_and_source_sha256"])
    for name in (SOURCE, TEST, PLAN, PRODUCER, RAW, DIMENSIONS, *EVIDENCE):
        require(name in files.mapping, "required_recipe_binding")
    producer_proof = files.read(EVIDENCE[0])
    require(producer_proof["source_sha256"] == files.mapping[PRODUCER] and producer_proof["where_filters_status_or_rank"] is False and producer_proof["result_join_uses_race_and_horse_keys"] is True, "all_entry_producer_proof")
    status_proof = files.read(EVIDENCE[1])
    for name, expected in status_proof["bindings_sha256"].items():
        require(files.mapping.get(name) == expected, "status_source_proof_binding")
    require(producer_proof["ORM_source_sha256"] == files.mapping.get("db/src/horseracing_db/models/core.py"), "result_primary_key_source_binding")
    same(files.mapping[SOURCE], sha(Path(__file__)), "executing_source_identity")
    origins_before = check_runtime(protocol["runtime"], files)
    candidate_protocol = files.read(protocol["candidate_protocol_path"])
    candidate_audit = files.read(protocol["candidate_audit_path"])
    require(candidate_audit["status"] == "PASS_INDEPENDENT_SAVED70_POSITIVE_PAYOUT_CANDIDATES" and candidate_audit["primary_protocol_sha256"] == files.mapping[protocol["candidate_protocol_path"]] and candidate_audit["all_bound_input_output_SHA_before_after_equal"] is True, "candidate_audit_required")
    require(candidate_audit["documents"] == 70 and candidate_audit["pages"] == 499 and candidate_audit["scheduled_panels"] == 840 and candidate_audit["ordinary_printed_headers"] == 839, "candidate_audit_scope")
    require(candidate_protocol["bridge_audit_path"] == protocol["bridge_audit_path"], "same_inherited_bridge_audit")
    bridge_audit = files.read(protocol["bridge_audit_path"])
    require(bridge_audit["status"] == "PASS_INDEPENDENT_SAVED70_SCOPED_CODE_BRIDGE" and bridge_audit["all_bound_input_output_SHA_before_after_equal"] is True, "bridge_audit_required")
    require(bridge_audit["documents"] == 70 and bridge_audit["pages"] == 499 and bridge_audit["payout_roles_certified"] == bridge_audit["training_rows_promoted"] == 0, "bridge_only_scope")
    if protocol["auxiliary_structure_supplement_path"] is not None:
        require(protocol["auxiliary_structure_supplement_path"] in files.mapping, "auxiliary_supplement_binding")
    root = protocol["candidate_output_root"].rstrip("/")
    require(root.startswith("artifacts/highhit-pdf-payout-bulk-20261107/"), "candidate_output_scope")
    manifest = files.read(root + "/files-sha256.json")
    require(len(manifest) == 352, "candidate_manifest352")
    closure(path_for(root, False), manifest)
    for name, expected in manifest.items():
        require(files.mapping.get(root + "/" + name) == candidate_audit["files_sha256"].get(root + "/" + name) == expected, "candidate_manifest_audit_binding")
    candidate_summary = files.read(root + "/summary.json")
    require(candidate_summary["status"] == "COMPLETED70_POSITIVE_CANDIDATE_ACCOUNTING_NOT_LABEL_RELEASE", "candidate_completed_not_label_release")
    require(candidate_summary["protocol_sha256"] == files.mapping[protocol["candidate_protocol_path"]], "candidate_summary_protocol")
    catalogs = files.read(candidate_protocol["catalog_path"])["links"]
    require(len(catalogs) == 70 and [doc["catalog_index"] for doc in candidate_protocol["documents"]] == list(range(70)), "fixed_document_catalog_order")
    pq = libraries()["pyarrow.parquet"]
    metadata = {"raw": parquet_metadata(files.path(RAW), RAW_COLUMNS, pq), "dimensions": parquet_metadata(files.path(DIMENSIONS), DIM_COLUMNS, pq)}
    sizes = [files.path(name).stat().st_size for name in (RAW, DIMENSIONS)]
    require(all(n <= LIMITS["source_file_bytes"] for n in sizes) and sum(sizes) <= LIMITS["source_files_bytes"], "sourcefile_size_cap")
    require(sum(metadata[k]["projected_compressed_bytes"] for k in metadata) <= LIMITS["projected_compressed_bytes"] and sum(metadata[k]["projected_uncompressed_bytes"] for k in metadata) <= LIMITS["projected_uncompressed_bytes"], "combined_projected_cap")
    # Freeze metadata equality before any selected value read; never inspect statistics.
    require(protocol["monitor"]["projected_parquet_metadata_sha256"] == hashlib.sha256(canonical(metadata)).hexdigest(), "projected_metadata_freeze")
    save(private / "projected-parquet-metadata.json", metadata)
    panels, docs = [], {}
    for doc in candidate_protocol["documents"]:
        index = doc["catalog_index"]
        sm = files.read(f"{root}/{index:03d}/stream-manifest.json")
        rows = read_stream(files, f"{root}/{index:03d}/panels.jsonl.gz", sm["panels.jsonl.gz"])
        require([row["physical_panel_slot"] for row in rows] == list(range(1, 13)), "all_document_slots")
        panels.extend(rows)
        docs[index] = doc
    candidates = [p for p in panels if p["status"] == "POSITIVE_CANDIDATES_ONLY"]
    require(len(panels) == LIMITS["scheduled_panels"] and len(candidates) == LIMITS["candidate_races"], "fixed840_821_scope")
    ids = [p["race_id"] for p in candidates]
    require(len(set(ids)) == len(ids) and all(type(rid) is str and rid.isascii() and rid.isdecimal() and len(rid) == 12 and rid.startswith("2024") for rid in ids), "unique_fixed2024_candidate_race_ids")
    require(all("2024-10-01" <= p["race_date"] <= "2024-12-31" for p in candidates), "fixed_Q42024_candidate_scope")
    raw = pq.read_table(files.path(RAW), columns=list(RAW_COLUMNS), filters=[("race_id", "in", ids)], use_threads=False, pre_buffer=False).to_pylist()
    dimensions = pq.read_table(files.path(DIMENSIONS), columns=list(DIM_COLUMNS), filters=[("race_id", "in", ids)], use_threads=False, pre_buffer=False).to_pylist()
    require(len(raw) <= LIMITS["returned_raw_rows"] and len(dimensions) <= LIMITS["returned_dimension_rows"], "returned_rows_cap")
    by_raw, by_dims = defaultdict(list), defaultdict(list)
    for row in raw:
        require(row["race_id"] in set(ids), "unexpected_returned_raw_race")
        by_raw[row["race_id"]].append(row)
    for row in dimensions:
        require(row["race_id"] in set(ids), "unexpected_returned_dimension_race")
        by_dims[row["race_id"]].append(row)
    ledger, qualified_started = [], 0
    for index in range(70):
        doc = docs[index]
        cm = files.read(f"{root}/{index:03d}/stream-manifest.json")
        adapted = read_stream(files, f"{root}/{index:03d}/adapter.jsonl.gz", cm["adapter.jsonl.gz"])
        pm = files.read(doc["source_stream_manifest_path"])
        pages = read_stream(files, doc["source_streams"]["pages"], pm["pages.jsonl.gz"])
        width = {page["page0"]: page["width"] for page in pages}
        for panel in [p for p in panels if p["catalog_index"] == index]:
            if panel["status"] != "POSITIVE_CANDIDATES_ONLY":
                reason = "SKIP_PREVIOUS_EXPLICIT_DEAD_HEAT" if panel["status"] == "EXCLUDED_DEAD_HEAT" else "SKIP_CANCELLED_NO_RACE" if panel["status"] == "CANCELLED_NO_RACE" else None
                require(reason is not None, "unexpected_previous_panel_status")
                ledger.append({"catalog_index": index, "physical_panel_slot": panel["physical_panel_slot"], "status": reason, "labels_released": 0, "zero_labels_generated": 0})
                continue
            require(panel["race_date"] == catalogs[index]["date_from_local_race_metadata"], "candidate_catalog_date")
            records = [row for row in adapted if row["page0"] == panel["page0"] and (row["x"] < width[panel["page0"]] / 2) == (panel["column"] == 0)]
            item = reconcile(panel, by_raw[panel["race_id"]], by_dims[panel["race_id"]], note_scan(records))
            ledger.append(item)
            if item["status"] == "JOIN_CONSISTENT_PENDING_QA":
                qualified_started += item["raw_started_count"]
    require(qualified_started <= LIMITS["qualified_started_rows"], "qualified_started_output_cap")
    save_stream(private / "race-ledger.jsonl.gz", ledger)
    save_stream(private / "horse-ledger.jsonl.gz", raw)
    flags_before = {name: files.mapping[name] for name in files.mapping}
    files.check()
    origins_after = check_runtime(protocol["runtime"], files)
    closure(path_for(root, False), manifest)
    require(sha(protocol_path) == expected_sha, "protocol_disk_identity_after")
    require(memory_peak_bytes() <= LIMITS["RSS_bytes"], "worker_peak_RSS_cap")
    aggregate = {"status": "COMPLETED_PRIVATE_JOIN_LEDGER_PENDING_QA", "scheduled_panels": len(panels), "candidate_races": len(candidates), "returned_raw_rows": len(raw), "returned_dimension_rows": len(dimensions), "status_counts": dict(Counter(row["status"] for row in ledger)), "qualified_started_row_count": qualified_started, "original_image_amount_QA_passed": False, "settlement_fact_qualified": False, "formal_labels_created": 0, "zero_labels_generated": 0, "ML_fits": 0, "ROI_scores": 0, "DB_calls": 0, "HTTP_calls": 0, "PDF_engine_calls": 0, "source_sha256": files.mapping[SOURCE], "can_adopt": False}
    save(private / "aggregate.json", aggregate)
    save(private / "child-completed.json", {"protocol_sha256": expected_sha, "all_input_SHA_before_after_equal": True, "files_sha256": flags_before, "runtime_files_sha256": protocol["runtime"]["runtime_files_sha256"], "loaded_origins_before": origins_before, "loaded_origins_after": origins_after, "source_IO_envelope_is_estimate_not_measured": True, "estimated_sourcefile_IO_bytes": files.estimated_IO_bytes, "physical_target_only_decode_proven": False, "price_columns_decoded": False, "peak_RSS_bytes": memory_peak_bytes(), "details_are_coordinator_private": True})


def public_destination(path):
    resolved = path.resolve()
    require(resolved.is_relative_to(ROOT / OUTPUT_PREFIX) and "coordinator-private" not in resolved.parts and not path.exists(), "new_public_aggregate_scope")


def public_aggregate(value):
    allowed = {
        "status", "scheduled_panels", "candidate_races", "returned_raw_rows",
        "returned_dimension_rows", "status_counts", "qualified_started_row_count",
        "original_image_amount_QA_passed", "settlement_fact_qualified",
        "formal_labels_created", "zero_labels_generated", "ML_fits", "ROI_scores",
        "DB_calls", "HTTP_calls", "PDF_engine_calls", "source_sha256", "can_adopt",
        "details_are_coordinator_private", "automatic_retry",
    }
    require(type(value) is dict and set(value) <= allowed, "public_aggregate_forbids_details")
    require(value["status"] in {"COMPLETED_PRIVATE_JOIN_LEDGER_PENDING_QA", "GLOBAL_STOP_PRIVATE_JOIN_LEDGER"}, "public_status")
    booleans = {"original_image_amount_QA_passed", "settlement_fact_qualified", "can_adopt", "details_are_coordinator_private", "automatic_retry"}
    for key, item in value.items():
        if key in {"status", "status_counts"}:
            continue
        if key == "source_sha256":
            require(type(item) is str and len(item) == 64 and all(c in "0123456789abcdef" for c in item), "public_source_SHA_only")
        elif key in booleans:
            require(type(item) is bool, "public_boolean_only")
        else:
            require(type(item) is int and item >= 0, "public_scalar_counts_only")
    counts = value.get("status_counts", {})
    known = {"HELD", "JOIN_CONSISTENT_PENDING_QA", "EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE", "EXCLUDED_PDF_EXPLICIT_DEAD_HEAT_NOTE", "SKIP_PREVIOUS_EXPLICIT_DEAD_HEAT", "SKIP_CANCELLED_NO_RACE"}
    require(type(counts) is dict and set(counts) <= known and all(type(n) is int and n >= 0 for n in counts.values()), "public_counts_no_identifiers")
    return value


def supervise(protocol_path, private, public):
    require(not private.exists(), "exclusive_private_output")
    require(private.resolve().is_relative_to(ROOT / OUTPUT_PREFIX / "coordinator-private"), "coordinator_private_output_scope")
    public_destination(public)
    retained = protocol_path.read_bytes()
    protocol_sha = hashlib.sha256(retained).hexdigest()
    protocol = json.loads(retained)
    same(protocol["limits"], LIMITS, "supervisor_fixed_limits")
    same(protocol["outputs"], {"private": str(private.resolve().relative_to(ROOT)), "public": str(public.resolve().relative_to(ROOT))}, "frozen_private_public_destinations")
    monitor = protocol["monitor"]
    ps = Path(monitor["ps_executable"])
    require(ps == Path("/bin/ps") and ps.is_file() and sha(ps) == monitor["ps_sha256"], "fixed_RSS_monitor_executable")
    private.mkdir(parents=True, mode=0o700)
    public.parent.mkdir(parents=True, exist_ok=True)
    save(private / "supervisor-started.json", {"protocol_sha256": protocol_sha, "started_at_utc": datetime.now(timezone.utc).isoformat(), "private_child_only": True, "argv_or_environment_logged": False, "automatic_retry": False})
    started, peak = time.monotonic(), 0
    process = None
    reason = None
    try:
        with (private / "child.stdout").open("xb") as stdout, (private / "child.stderr").open("xb") as stderr:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child-protocol", str(protocol_path), "--child-private", str(private), "--expected-protocol-sha", protocol_sha], stdout=stdout, stderr=stderr)
            while process.poll() is None:
                if time.monotonic() - started > LIMITS["wall_seconds"]:
                    reason = "GLOBAL_STOP_WALL_CLOCK_CAP"
                    break
                probe = subprocess.run([str(ps), "-p", str(process.pid), "-o", "rss="], capture_output=True, timeout=2, check=False)
                value = probe.stdout.strip()
                if probe.returncode != 0 or not value.isdigit():
                    if process.poll() is not None:
                        break
                    reason = "GLOBAL_STOP_RSS_MONITOR_UNKNOWN"
                    break
                peak = max(peak, int(value) * 1024)
                if peak > LIMITS["RSS_bytes"]:
                    reason = "GLOBAL_STOP_RSS_CAP"
                    break
                time.sleep(.1)
            if reason is not None:
                process.kill()
            code = process.wait(timeout=5)
            stdout.flush()
            os.fsync(stdout.fileno())
            stderr.flush()
            os.fsync(stderr.fileno())
        require(time.monotonic() - started <= LIMITS["wall_seconds"], "supervisor_completion_deadline")
        require(reason is None and code == 0, reason or "GLOBAL_STOP_CHILD_FAILED")
        require(sha(protocol_path) == protocol_sha and sha(ps) == monitor["ps_sha256"], "supervisor_binding_changed")
        completed = json.loads((private / "child-completed.json").read_bytes())
        require(completed["protocol_sha256"] == protocol_sha and completed["all_input_SHA_before_after_equal"] is True, "child_completion_receipt")
        aggregate = json.loads((private / "aggregate.json").read_bytes())
        save(private / "execution.json", {"status": "PASS_PRIVATE_CHILD", "child_PID": process.pid, "return_code": code, "elapsed_seconds": time.monotonic() - started, "monitored_peak_RSS_bytes": peak, "argv_or_environment_logged": False})
    except Exception as exc:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        save(private / "global-failure.json", {"status": "GLOBAL_STOP_NO_AUTOMATIC_RETRY", "exception_type": type(exc).__name__, "reason": reason or "GLOBAL_STOP_PRIVATE_DETAILS", "private_traceback": traceback.format_exc(), "partial_prefix_is_not_success": True, "retry_authorized": False})
        aggregate = {"status": "GLOBAL_STOP_PRIVATE_JOIN_LEDGER", "formal_labels_created": 0, "zero_labels_generated": 0, "details_are_coordinator_private": True, "automatic_retry": False, "can_adopt": False}
    save(private / "files-sha256.json", {str(p.relative_to(private)): sha(p) for p in sorted(private.rglob("*")) if p.is_file()})
    aggregate = public_aggregate(aggregate)
    save(public, aggregate)
    print(json.dumps(aggregate))
    return aggregate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--private-out", type=Path)
    parser.add_argument("--public-summary", type=Path)
    parser.add_argument("--child-protocol", type=Path)
    parser.add_argument("--child-private", type=Path)
    parser.add_argument("--expected-protocol-sha")
    parser.add_argument("--describe-runtime", type=Path)
    args = parser.parse_args()
    if args.describe_runtime is not None:
        require(not args.describe_runtime.exists() and args.protocol is None and args.child_protocol is None, "exclusive_runtime_metadata_only")
        require(args.describe_runtime.resolve().is_relative_to(ROOT / OUTPUT_PREFIX), "runtime_metadata_output_scope")
        args.describe_runtime.parent.mkdir(parents=True, exist_ok=True)
        save(args.describe_runtime, runtime_description())
        print(json.dumps({"status": "JOIN_RUNTIME_METADATA_ONLY_NO_DATA"}))
        return
    if args.child_protocol is not None:
        require(args.child_private is not None and args.expected_protocol_sha is not None and args.protocol is None, "child_arguments")
        require(args.child_private.resolve().is_relative_to(ROOT / OUTPUT_PREFIX / "coordinator-private") and args.child_private.is_dir(), "child_private_output_scope")
        try:
            worker(args.child_protocol, args.child_private, args.expected_protocol_sha)
        except Exception as exc:
            save(args.child_private / "child-failure.json", {"exception_type": type(exc).__name__, "private_traceback": traceback.format_exc(), "automatic_retry": False})
            raise SystemExit(1) from None
        return
    require(args.protocol is not None and args.private_out is not None and args.public_summary is not None, "supervisor_arguments")
    result = supervise(args.protocol, args.private_out, args.public_summary)
    if result["status"].startswith("GLOBAL_STOP"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
