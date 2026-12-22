"""Independent saved full-field audit. Source authoring only until frozen review.

No primary qualification code is imported. Input amounts and ranks stay in the
private machine child. Independent facts are durably sealed BEFORE the primary
race ledger is parsed. The shared audited PDF extraction is inherited evidence,
not a second original-PDF guarantee. This creates no labels or adoption rights.

Protocol (exact keys): schema_version, inputs_and_source_sha256, runtime, limits,
privacy, outputs, monitor, primary_protocol_path, primary_output_root.
monitor adds projected_parquet_metadata_sha256, ps_executable, ps_sha256.
outputs has private/public. runtime is the frozen 2197-file/592-origin record.
All primary input bindings and complete primary output closure must be included;
primary output bytes may be hashed early but ledger JSON is parsed only last.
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
import re
import resource
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]
SOURCE = "scripts/roi_explore/highhit_pdf_fullfield_independent_audit_20261108/audit.py"
TEST = "scripts/roi_explore/highhit_pdf_fullfield_independent_audit_20261108/test_audit.py"
PLAN = "docs/plan/highhit-pdf-fullfield-independent-audit-20261108.md"
OUTPUT_PREFIX = "artifacts/highhit-pdf-fullfield-independent-audit-20261108/"
PRIMARY_SOURCE = "scripts/roi_explore/highhit_pdf_fullfield_join_20261108/join.py"
PRIMARY_PROTOCOL_SHA = "9cc0874756f72e8c9dd63c5f306aa34b4446c8748a6f5966242d3863372efd5d"
PRIMARY_SOURCE_SHA = "a9dc9d0d68e8c47e1d7f94fbfd75387e6f629c99ab92eb7b887feb06781e9a42"
PLAN_SHA = "a5af2ae4a1cbb97b7211f2528a6f3befeef14c28be9cb5ae9d9fbf6bfb14fc0e"
RAW = "artifacts/highhit-inventory-20261107/db-results.parquet"
DIMENSIONS = "artifacts/143-existing-feature-roi/data/races.parquet"
RAW_COLUMNS = (
    "race_id", "race_date", "horse_id", "horse_number", "entry_status",
    "result_status", "finish_order", "n_started", "n_entries", "entry_created_at",
    "entry_updated_at", "result_created_at", "result_updated_at",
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
HASH_ONLY = {
    "scripts/roi_explore/highhit_inventory_20261107.py",
    "db/src/horseracing_db/enums.py", "db/src/horseracing_db/models/core.py",
    "db/src/horseracing_db/constraints.py", "ingest/src/horseracing_ingest/mapping.py",
    "ingest/src/horseracing_ingest/layout.py", "features/src/horseracing_features/loader.py",
    "db/src/horseracing_db/validation.py", "db/src/horseracing_db/labels.py",
    "scripts/roi_explore/highhit_forward_evaluation_20261107/retry01.py",
}
VENUES = {"福島": "03", "新潟": "04", "東京": "05", "中山": "06", "中京": "07", "京都": "08"}
NOTE_LITERALS = (
    "同着", "出走取消", "取消", "競走除外", "除外", "競走中止", "競走の中止",
    "失格", "特払", "特払い", "返還", "不成立", "発売なし", "発売せず", "発売しない",
)
SPECIAL_NOTES = {"特払", "特払い", "返還", "不成立", "発売なし", "発売せず", "発売しない"}
TRACE_FIELDS = (
    "page0", "index", "font_sha256", "code", "generated_flag", "origin",
    "signature", "kind", "numeric_value", "admission", "scope_ids",
)
HEADER = re.compile(
    r"(?P<month>[0-9]{1,2})月(?P<day>[0-9]{1,2})日.*?[(（]"
    r"(?P<year>20[0-9]{2})年(?P<kai>[0-9]{1,2})"
    r"(?P<venue>福島|新潟|東京|中山|中京|京都)[)）].*?"
    r"第(?P<nichime>[0-9]{1,2})日第(?P<race>[0-9]{1,2})競走"
)
FLAGS = {
    "db_fullfield_verified": False, "db_rank_status_verified": False,
    "pdf_row_order_matched": False, "stopped_tail_internal_order_proven": False,
    "pdf_note_literal_scan_complete": True, "pdf_explicit_notes_classified": False,
    "pdf_status_annotation_observed": False, "positive_pairs_complete": False,
    "original_image_amount_QA_passed": False, "settlement_fact_qualified": False,
    "forecast_k_asof_known": False, "model_training_eligible": False,
    "price_comparison_eligible": False,
}
REASON_POLICY = "First blocking check stops dependent later checks; unreached checks are not certified."


class AuditStop(Exception):
    """Messages are fixed error codes; details never go to public output."""


def need(condition, code):
    if not condition:
        raise AuditStop(code)


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def equivalent(left, right):
    return packed(left) == packed(right)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1048576):
            h.update(block)
    return h.hexdigest()


def repository_path(name):
    need(type(name) is str and name and not Path(name).is_absolute(), "relative_repository_path")
    need(name in HASH_ONLY or name == DIMENSIONS or name.startswith(("artifacts/highhit-", "scripts/roi_explore/highhit_pdf_", "docs/plan/highhit-pdf-")), "repository_scope")
    p = ROOT / name
    need(p.resolve().is_relative_to(ROOT) and not p.is_symlink(), "repository_path_escape")
    need(p.is_file(), "bound_file_missing")
    return p


def directory_sync(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_json(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    directory_sync(path.parent)
    need(path.read_bytes() == data, "exclusive_json_readback")


def write_rows(path, rows):
    line_digest, count, size = hashlib.sha256(), 0, 0
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as target:
            for row in rows:
                line = packed(row) + b"\n"
                count += 1
                size += len(line)
                need(len(line) <= LIMITS["gzip_line_bytes"] and size <= LIMITS["gzip_stream_bytes"] and count <= LIMITS["gzip_rows"], "output_stream_cap")
                line_digest.update(line)
                target.write(line)
        raw.flush()
        os.fsync(raw.fileno())
    directory_sync(path.parent)
    observed, read_count, read_size = hashlib.sha256(), 0, 0
    with gzip.open(path, "rb") as source:
        while line := source.readline(LIMITS["gzip_line_bytes"] + 1):
            need(len(line) <= LIMITS["gzip_line_bytes"], "output_readback_line_cap")
            read_count += 1
            read_size += len(line)
            need(read_count <= LIMITS["gzip_rows"] and read_size <= LIMITS["gzip_stream_bytes"], "output_readback_stream_cap")
            observed.update(line)
    need((read_count, read_size, observed.hexdigest()) == (count, size, line_digest.hexdigest()), "sealed_stream_readback")
    return {"records": count, "uncompressed_bytes": size, "uncompressed_sha256": observed.hexdigest(), "compressed_sha256": digest(path)}


class BoundFiles:
    def __init__(self, mapping, blocked_parse_prefix):
        need(type(mapping) is dict and mapping, "bindings_required")
        self.mapping = mapping
        self.blocked_parse_prefix = blocked_parse_prefix.rstrip("/") + "/"
        self.primary_read_enabled = False
        self.sizes = {name: repository_path(name).stat().st_size for name in mapping}
        need(max(self.sizes.values()) <= LIMITS["source_file_bytes"] and sum(self.sizes.values()) <= LIMITS["source_files_bytes"], "all_bound_file_size_cap")
        self.estimated_io = 0
        self.check()

    def account(self, name):
        need(name in self.mapping, "unbound_input")
        self.estimated_io += self.sizes[name]
        need(self.estimated_io <= LIMITS["source_IO_estimate_bytes"], "source_io_estimate_cap")

    def check(self):
        for name, expected in self.mapping.items():
            self.account(name)
            need(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected) is not None and digest(repository_path(name)) == expected, "bound_sha_changed")

    def path(self, name):
        self.account(name)
        need(name not in HASH_ONLY and Path(name).suffix.lower() != ".pdf", "hash_only_content_forbidden")
        need(not name.startswith(self.blocked_parse_prefix) or self.primary_read_enabled, "primary_access_before_facts_seal")
        return repository_path(name)

    def json(self, name):
        return json.loads(self.path(name).read_bytes())


def closure(directory, manifest):
    need(directory.is_dir() and not directory.is_symlink(), "closure_directory")
    paths = list(directory.rglob("*"))
    need(not any(p.is_symlink() for p in paths) and all(p.is_dir() or p.is_file() for p in paths), "closure_special_file")
    observed = {str(p.relative_to(directory)) for p in paths if p.is_file()}
    need(observed == set(manifest) | {"files-sha256.json"}, "complete_file_closure")
    need("global-failure.json" not in observed, "failed_prefix_not_success")


def read_rows(files, name, metadata):
    need(files.mapping.get(name) == metadata["compressed_sha256"], "stream_compressed_sha_binding")
    rows, size, h = [], 0, hashlib.sha256()
    with gzip.open(files.path(name), "rb") as source:
        while line := source.readline(LIMITS["gzip_line_bytes"] + 1):
            size += len(line)
            need(len(line) <= LIMITS["gzip_line_bytes"] and size <= LIMITS["gzip_stream_bytes"] and len(rows) < LIMITS["gzip_rows"], "input_stream_cap")
            rows.append(json.loads(line))
            h.update(line)
    need(equivalent([len(rows), size, h.hexdigest()], [metadata["records"], metadata["uncompressed_bytes"], metadata["uncompressed_sha256"]]), "stream_full_content_manifest")
    return rows


def initialize_libraries():
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    packages = {}
    for name in ("numpy", "pandas", "pyarrow", "pyarrow.parquet", "pyarrow.dataset", "pyarrow.compute", "pyarrow.fs"):
        packages[name] = importlib.import_module(name)
    packages["pyarrow"].set_cpu_count(1)
    packages["pyarrow"].set_io_thread_count(1)
    return packages


def origins():
    result = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename)
            if path.suffix == ".pyc":
                try:
                    path = Path(importlib.util.source_from_cache(str(path)))
                except ValueError:
                    pass
            if path.is_file():
                result[name] = str(path.resolve())
    return result


def check_runtime(record, files):
    packages = initialize_libraries()
    # Version discovery is deliberately completed before capturing actual origins.
    observed_versions = {name: version(name) for name in ("pyarrow", "pandas", "numpy")}
    need(record["python"] == platform.python_version() == "3.12.13", "python_version")
    need(record["executable"] == str(Path(sys.executable).resolve()), "python_executable")
    need(equivalent(record["package_versions"], observed_versions), "package_versions")
    mapping = record["runtime_files_sha256"]
    need(len(mapping) == 2197 and len(record["loaded_origins"]) == 592, "frozen_2197_592_runtime_closure")
    need(record["executable"] in mapping and set(record["loaded_origins"].values()) <= set(mapping), "frozen_origin_membership")
    runtime_bytes = 0
    for name, expected in mapping.items():
        path = Path(name)
        need(path.is_absolute() and path.is_file() and digest(path) == expected, "runtime_file_sha")
        runtime_bytes += path.stat().st_size
    allowed = set(mapping) | {str(repository_path(name).resolve()) for name in files.mapping}
    loaded = origins()
    need(set(loaded.values()) <= allowed, "unbound_actual_loaded_origin")
    return packages, {"loaded_origins": loaded, "runtime_hash_bytes": runtime_bytes}


def projected_footer(path, columns, parquet):
    source = parquet.ParquetFile(path)
    schema = source.schema_arrow
    need(len(schema.names) == len(set(schema.names)) and set(columns) <= set(schema.names), "projected_columns_schema")
    strings = {"race_id", "horse_id", "entry_status", "result_status", "venue_code"}
    integers = {"horse_number", "finish_order", "n_started", "n_entries", "race_number"}
    for name in columns:
        kind = str(schema.field(name).type)
        if name in strings:
            need(kind in {"string", "large_string"}, "projected_string_type")
        elif name in integers:
            need(kind in {"int8", "int16", "int32", "int64"}, "projected_integer_type")
        elif name == "race_date":
            need(kind in {"date32[day]", "date64[ms]", "string", "large_string"} or kind.startswith("timestamp["), "projected_date_type")
        else:
            need(kind.startswith("timestamp["), "provenance_timestamp_type")
    groups, compressed, uncompressed = [], 0, 0
    for number in range(source.metadata.num_row_groups):
        group = source.metadata.row_group(number)
        need(group.num_rows <= LIMITS["projected_rowgroup_rows"], "projected_rowgroup_cap")
        selected = [group.column(i) for i in range(group.num_columns) if group.column(i).path_in_schema in columns]
        c = sum(col.total_compressed_size for col in selected)
        u = sum(col.total_uncompressed_size for col in selected)
        compressed += c
        uncompressed += u
        groups.append({"rowgroup": number, "rows": group.num_rows, "projected_compressed_bytes": c, "projected_uncompressed_bytes": u})
    need(compressed <= LIMITS["projected_compressed_bytes"] and uncompressed <= LIMITS["projected_uncompressed_bytes"], "projection_size_cap")
    return {"columns": list(columns), "projected_schema": [{"name": name, "type": str(schema.field(name).type), "nullable": schema.field(name).nullable} for name in columns], "sourcefile_bytes": path.stat().st_size, "rowgroups": groups, "projected_compressed_bytes": compressed, "projected_uncompressed_bytes": uncompressed, "statistics_inspected": False, "physical_decode_target_only_proven": False}


def whole(value, minimum=0):
    # Same numeric acceptance as primary; bool is explicitly excluded.
    if type(value) in (int, float) and math.isfinite(value) and value >= minimum and value == int(value):
        return int(value)
    return None


def day(value):
    if type(value) is datetime:
        return value.date().isoformat() if value.tzinfo is None and value.time().isoformat() == "00:00:00" else None
    if type(value) is date:
        return value.isoformat()
    if type(value) is str:
        try:
            normalized = date.fromisoformat(value).isoformat()
            return normalized if value == normalized else None
        except ValueError:
            return None
    return None


def compact(text):
    return "".join(c for c in text if not c.isspace())


def independent_notes(records):
    """Character-index order; overlapping literals preserved, including 取消."""
    ordered = sorted((r for r in records if r["admission"] != "GENERATED_WHITESPACE_ONLY"), key=lambda r: r["index"])
    owners, chars = [], []
    for position, row in enumerate(ordered):
        token = compact(row["text"])
        chars.extend(token)
        owners.extend([position] * len(token))
    text, found = "".join(chars), []
    for literal in NOTE_LITERALS:
        for match in re.finditer("(?=" + re.escape(literal) + ")", text):
            indices = sorted(set(owners[match.start():match.start() + len(literal)]))
            found.append({"literal": literal, "offset": match.start(), "character_refs": [{key: ordered[i][key] for key in ("page0", "index", "origin", "font_sha256", "code", "admission")} for i in indices]})
    return found


def line_groups(records, tolerance):
    """Descending-baseline bands; a band never expands transitively."""
    pending = sorted(records, key=lambda r: (-r["y"], r["x"], r["index"]))
    result = []
    while pending:
        baseline = pending[0]["y"]
        end = 1
        while end < len(pending) and baseline - pending[end]["y"] <= tolerance:
            end += 1
        band = sorted(pending[:end], key=lambda r: (r["x"], r["index"]))
        result.append({"baseline": baseline, "records": band, "text": "".join(row["text"] for row in band)})
        pending = pending[end:]
    return result


def check_adapter_backlinks(characters, adapter, admissions, codes):
    raw, adapted, admission, consensus = {}, {}, {}, {}
    for row in characters:
        key = row["page0"], row["index"]
        need(key not in raw, "duplicate_source_character")
        raw[key] = row
    for row in admissions:
        key = row["page0"], row["character_index"]
        need(key not in admission, "duplicate_character_admission")
        admission[key] = row
    for row in codes:
        key = row["page0"], row["font_sha256"], row["code"]
        need(key not in consensus, "duplicate_code_consensus")
        consensus[key] = row
    target_fonts = {r["font_sha256"] for r in admissions} | {r["font_sha256"] for r in codes}
    used = set()
    for row in adapter:
        key = row["page0"], row["index"]
        need(key in raw and key not in adapted, "adapter_source_character_closure")
        adapted[key] = row
        source = raw[key]
        need(equivalent([row["font_sha256"], row["code"], row["generated_flag"], row["origin"], row["x"], row["y"]], [source["font_sha256"], source["unicode"], source["generated_flag"], [source["x"], source["y"]], source["x"], source["y"]]), "adapter_raw_backlink")
        need(type(source["unicode"]) is int and type(source["generated_flag"]) is int and all(type(source[k]) in (int, float) and math.isfinite(source[k]) for k in ("x", "y")), "raw_character_types")
        if source["font_sha256"] in target_fonts:
            need(key in admission, "missing_target_admission")
            bound = admission[key]
            used.add(key)
            need(equivalent([bound["font_sha256"], bound["code"], bound["generated_flag"], bound["origin"], bound["native_font_id"], bound["text_object_matrix"], bound["textobject_handle_within_page"]], [source["font_sha256"], source["unicode"], source["generated_flag"], [source["x"], source["y"]], source["font_id_within_page"], source["text_object_matrix"], source["text_object_handle_within_page"]]), "admission_raw_backlink")
            need(row["admission"] == bound["character_admission"] and equivalent(row["scope_ids"], bound["all_candidate_scope_ids"]) and row["signature"] == bound["signature"], "adapter_admission_parity")
            if row["admission"] == "NUMERIC_MEANING_CANDIDATE":
                code = consensus.get((row["page0"], row["font_sha256"], row["code"]))
                need(code is not None and not bound["context_hold_reasons"] and code["classification"] == "NUMERIC_MEANING_CANDIDATE", "numeric_consensus_required")
                number = bound["numeric_value"]
                need(type(number) is int and number > 0 and row["numeric_value"] == code["numeric_value"] == number and row["kind"] == code["kind"] and code["signature"] == bound["signature"], "numeric_instance_consensus_parity")
                expected = str(number) if row["kind"] == "plain_integer" else "[number:" + row["kind"] + ":" + str(number) + "]"
            else:
                need(row["numeric_value"] is None and bound["numeric_value"] is None and row["kind"] is None, "non_numeric_no_value")
                expected = "[unresolved-authenticated-code]"
        else:
            code, generated = source["unicode"], source["generated_flag"]
            need(row["kind"] is None and row["numeric_value"] is None and row["signature"] is None and row["scope_ids"] == [], "ordinary_no_bridge_role")
            if generated == 1 and code in {9, 10, 13, 32}:
                expected, admission_kind = chr(code), "GENERATED_WHITESPACE_ONLY"
            elif generated == 0 and 32 <= code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF:
                expected, admission_kind = chr(code), "ORDINARY_UNICODE_NOT_NUMERIC_BRIDGE"
            else:
                expected, admission_kind = "[unresolved-ordinary-code]", "HELD"
            need(row["admission"] == admission_kind, "ordinary_admission_parity")
        need(row["text"] == expected and row["role_assigned"] is False, "adapter_text_not_role_certificate")
    need(set(raw) == set(adapted) and used == set(admission), "all_character_admission_closure")
    return adapted


def trace_members(trace, records):
    by_key = {(row["page0"], row["index"]): row for row in records}
    need(len(by_key) == len(records), "duplicate_panel_character")
    selected, seen = [], set()
    for row in trace:
        key = row["page0"], row["index"]
        need(key in by_key and key not in seen, "trace_scope_unique")
        seen.add(key)
        actual = by_key[key]
        need(equivalent(row, {key: actual[key] for key in TRACE_FIELDS}), "trace_adapter_backlink")
        selected.append(actual)
    return selected


def parse_observed_pairs(records, n_baseline):
    """Isolate raw marker interval before assigning region-only horse roles.

    The baseline constrains geometry only; it is not a starter count or k.
    Exact region and pair token traces retain order, including token whitespace.
    """
    ordered = sorted(records, key=lambda r: r["index"])
    raw_text = "".join(row["text"] for row in ordered)
    marker = "払戻金・給付金"
    need(raw_text.count(marker) == 1, "single_payout_marker")
    start = raw_text.index(marker) + len(marker)
    end = raw_text.find("枠連", start)
    need(end >= 0, "next_bet_delimiter")
    cursor, region = 0, []
    for row in ordered:
        last = cursor + len(row["text"])
        if last > start and cursor < end:
            need(cursor >= start and last <= end, "payout_region_split_token")
            region.append(row)
        cursor = last
    need(region and type(n_baseline) in (int, float) and math.isfinite(n_baseline), "payout_region_baseline")
    need(all(type(row["y"]) in (int, float) and math.isfinite(row["y"]) and row["y"] < n_baseline + 1 for row in region), "payout_region_below_headcount")
    atoms = []
    for row in region:
        if row["kind"] in {"enclosed_integer", "legacy_pilot_numeric"}:
            need(row["admission"] == "NUMERIC_MEANING_CANDIDATE" and whole(row["numeric_value"], 1) in range(1, 19), "payout_horse_role")
            atoms.append(compact("@" + str(row["numeric_value"]) + ";"))
        else:
            atoms.append(compact(row["text"]))
    text = "".join(atoms)
    need(text.startswith("単勝") and text.count("単勝") == text.count("複勝") == 1, "normal_payout_prefix")
    place_start = text.index("複勝") + len("複勝")
    pieces = (("win", text[len("単勝"):place_start - len("複勝")], len("単勝")), ("place", text[place_start:], place_start))
    result = {"region_characters": [{key: row[key] for key in TRACE_FIELDS} for row in region]}
    pattern = re.compile(r"@([1-9]|1[0-8]);([1-9][0-9,，]*)円")
    for kind, part, part_start in pieces:
        pairs, cursor = [], 0
        while cursor < len(part):
            match = pattern.match(part, cursor)
            need(match is not None, "payout_prefix_full_consumption")
            money = match.group(2)
            need(re.fullmatch(r"[1-9][0-9]*|[1-9][0-9]{0,2}(?:[,，][0-9]{3})+", money) is not None, "amount_separator_grammar")
            begin, finish = part_start + match.start(), part_start + match.end()
            offset, selected = 0, []
            for row, atom in zip(region, atoms, strict=True):
                if offset < finish and offset + len(atom) > begin:
                    selected.append(row)
                offset += len(atom)
            need(selected and selected[0]["kind"] in {"enclosed_integer", "legacy_pilot_numeric"}, "pair_first_token_horse_role")
            pairs.append({"horse_number": int(match.group(1)), "payout_yen": int(money.replace(",", "").replace("，", "")), "stake_yen": 100, "characters": [{key: row[key] for key in TRACE_FIELDS} for row in selected]})
            cursor = match.end()
        result[kind] = pairs
    return result


def pdf_panel_facts(panel, page, records, catalog):
    """Validate panel identity/strip/trace against independently selected stream."""
    key = panel["catalog_index"], panel["physical_panel_slot"]
    need(panel["page0"] == (key[1] - 1) // 2 and panel["column"] == (key[1] - 1) % 2, "physical_slot_geometry")
    need(all(row["page0"] == panel["page0"] and (row["x"] < page["width"] / 2) == (panel["column"] == 0) for row in records), "panel_character_column_scope")
    notes = independent_notes(records)
    if panel["status"] == "CANCELLED_NO_RACE":
        need(key == (53, 8) and panel["positive_pairs"] is None and "競走の中止" in {row["literal"] for row in notes}, "cancelled_slot_literal_evidence")
        return {"notes": notes, "ordinary_pdf_reconstructed": False, "cancelled_slot_checked": True}
    visible = [row for row in records if row["admission"] != "GENERATED_WHITESPACE_ONLY"]
    header_lines = []
    for band in line_groups(visible, 3.0):
        match = HEADER.search(compact(band["text"]))
        if match is not None:
            header_lines.append((band, match.groupdict()))
    need(len(header_lines) == 1, "one_independent_printed_header")
    band, observed = header_lines[0]
    for name, value in observed.items():
        need(panel[name] == (value if name == "venue" else int(value)), "independent_printed_identity")
    need(panel["race_date"] == date(panel["year"], panel["month"], panel["day"]).isoformat() == catalog["date_from_local_race_metadata"], "printed_catalog_date")
    need((panel["venue"], panel["kai"], panel["nichime"]) == (catalog["venue_japanese"], catalog["kai"], catalog["nichime"]), "printed_catalog_meeting")
    header_chars = trace_members(panel["header_characters"], records)
    need(equivalent([r["index"] for r in header_chars], [r["index"] for r in band["records"]]), "complete_header_trace")
    count_lines = []
    for item in line_groups(visible, 1.0):
        match = re.fullmatch(r"[(（]([0-9]{1,2})頭[)）]", compact(item["text"]))
        if match is not None:
            count_lines.append((item, int(match.group(1))))
    need(len(count_lines) == 1 and count_lines[0][1] == panel["printed_headcount"] and 1 <= panel["printed_headcount"] <= 18, "printed_headcount_literal")
    baseline = min(r["x"] for r in band["records"])
    upper_candidates = []
    for path in page["paths"]:
        for segment in path["line_segments"]:
            first, second = segment["start"], segment["end"]
            left, right = min(first[0], second[0]), max(first[0], second[0])
            y = (first[1] + second[1]) / 2
            inside = (0 <= left <= right < page["width"] / 2) if panel["column"] == 0 else (page["width"] / 2 <= left <= right <= page["width"])
            if inside and abs(first[1] - second[1]) <= .01 and right - left >= 350 and abs(left - baseline) <= 2 and count_lines[0][0]["baseline"] < y < band["baseline"] - 10:
                upper_candidates.append(y)
    need(upper_candidates, "actual_table_upper_border")
    lower, upper = count_lines[0][0]["baseline"] + 1, max(upper_candidates) - 1
    strip_chars = [r for r in visible if baseline + 8 <= r["x"] <= baseline + 18 and lower < r["y"] < upper]
    numbers = []
    for row in line_groups(strip_chars, .1):
        need(all(re.fullmatch("[0-9]", r["text"]) is not None and r["kind"] in {None, "plain_integer"} for r in row["records"]), "strip_digit_role")
        need(re.fullmatch("[1-9]|1[0-8]", row["text"]) is not None, "strip_complete_number")
        numbers.append(int(row["text"]))
    need(equivalent(numbers, panel["field_horse_numbers"]) and 1 <= len(numbers) <= 18 and len(set(numbers)) == len(numbers), "independent_field_strip")
    traced_strip = trace_members(panel["field_number_characters"], records)
    need({r["index"] for r in traced_strip} == {r["index"] for r in strip_chars}, "strip_trace_complete")
    need(equivalent(panel["number_strip_x"], [baseline + 8, baseline + 18]) and equivalent(panel["number_strip_y_exclusive"], [lower, upper]), "strip_bounds_backlink")
    normal_text = compact("".join(r["text"] for r in sorted(visible, key=lambda r: r["index"])))
    annotations = re.findall(r"番組第([0-9]{1,2})競走を順序変更", normal_text)
    need(len(annotations) <= 1 and panel["program_race_number_annotation"] == (int(annotations[0]) if annotations else None) and panel["program_annotation_remapped"] is False, "program_annotation_not_identity_remap")
    if panel["status"] == "EXCLUDED_DEAD_HEAT":
        need("同着" in {r["literal"] for r in notes} and panel["positive_pairs"] is None, "excluded_pdf_tie_literal")
    else:
        need(panel["status"] == "POSITIVE_CANDIDATES_ONLY", "supported_candidate_status")
        observed_pairs = parse_observed_pairs(visible, count_lines[0][0]["baseline"])
        need(equivalent(observed_pairs["region_characters"], panel["positive_pairs"]["region_characters"]), "exact_payout_region_token_trace")
        for kind in ("win", "place"):
            recorded = [{key: row[key] for key in ("horse_number", "payout_yen", "stake_yen", "characters")} for row in panel["positive_pairs"][kind]]
            need(equivalent(observed_pairs[kind], recorded), "independent_role_pair_backlink")
            for pair in panel["positive_pairs"][kind]:
                trace_members(pair["characters"], records)
        trace_members(panel["positive_pairs"]["region_characters"], records)
    return {"notes": notes, "ordinary_pdf_reconstructed": True, "cancelled_slot_checked": False, "printed_count_semantics_confirmed": False}


class PredicateBook:
    def __init__(self):
        self.rows = {}

    def add(self, name, condition=None, requires=()):
        need(name not in self.rows and all(key in self.rows for key in requires), "predicate_dependency_schema")
        unmet = [key for key in requires if self.rows[key]["state"] != "PASS"]
        self.rows[name] = {"state": "UNREACHED" if unmet else "PASS" if condition else "FAIL", "requires": list(requires), "unmet": unmet}


def derive_facts(panel, entries, dimensions, notes):
    """Independent dictionary/set facts; no primary data/access or I/O."""
    book, stages = PredicateBook(), []
    result = {"catalog_index": panel["catalog_index"], "physical_panel_slot": panel["physical_panel_slot"], "predicates": book.rows, "additional_findings": [], "notes": notes, "labels_released": 0, "zero_labels_generated": 0}
    if panel["status"] != "POSITIVE_CANDIDATES_ONLY":
        status = {"EXCLUDED_DEAD_HEAT": "SKIP_PREVIOUS_EXPLICIT_DEAD_HEAT", "CANCELLED_NO_RACE": "SKIP_CANCELLED_NO_RACE"}.get(panel["status"])
        need(status is not None, "unsupported_previous_panel_state")
        result["expected_primary"] = {"catalog_index": panel["catalog_index"], "physical_panel_slot": panel["physical_panel_slot"], "status": status, "labels_released": 0, "zero_labels_generated": 0}
        result["all_evaluated_failures"] = []
        result["independent_first_blocking_reason"] = None
        return result

    def fact(name, condition, reason, requires=()):
        book.add(name, condition, requires)
        stages.append((name, reason))

    rid = panel.get("race_id")
    identity_types = type(rid) is str and re.fullmatch("[0-9]{12}", rid) is not None and all(type(panel.get(key)) is int for key in ("year", "kai", "nichime", "race"))
    identity = identity_types and rid == str(panel["year"]).zfill(4) + VENUES.get(panel.get("venue"), "??") + str(panel["kai"]).zfill(2) + str(panel["nichime"]).zfill(2) + str(panel["race"]).zfill(2) and panel.get("program_annotation_remapped") is False
    fact("panel_identity", identity, "HELD_ID_DATE_DIMENSION_MISMATCH")
    fact("one_dimension", len(dimensions) == 1, "HELD_MISSING_RACE_DIMENSIONS")
    dim = dimensions[0] if len(dimensions) == 1 else {}
    fact("dimension_identity", bool(dim) and dim.get("race_id") == rid and day(dim.get("race_date")) == panel.get("race_date") and dim.get("venue_code") == (rid[4:6] if type(rid) is str else None) and whole(dim.get("race_number"), 1) == panel.get("race"), "HELD_ID_DATE_DIMENSION_MISMATCH", ("panel_identity", "one_dimension"))
    fact("entries_present", bool(entries), "HELD_MISSING_RESULT_FIELD")
    horses, numbered, all_dates, statuses = defaultdict(list), defaultdict(list), True, True
    row_checks = []
    for row in entries:
        horse, number = row.get("horse_id"), row.get("horse_number")
        date_ok = row.get("race_id") == rid and day(row.get("race_date")) == panel.get("race_date")
        all_dates = all_dates and date_ok
        horse_ok = type(horse) is str and bool(horse) and horse == horse.strip()
        if horse_ok:
            horses[horse].append(row)
        parsed = whole(number, 1) if number is not None else None
        number_ok = number is None or parsed is not None
        if parsed is not None:
            numbered[parsed].append(row)
        status_ok = row.get("entry_status") in {"started", "cancelled", "excluded"}
        statuses = statuses and status_ok
        row_checks.append((date_ok, horse_ok, number_ok, status_ok, horse, parsed))
    # Primary visits date/identity/status per raw row, not all dates then all IDs.
    seen_h, seen_n, row_first = set(), set(), None
    for date_ok, horse_ok, number_ok, status_ok, horse, number in row_checks:
        if row_first is None:
            if not date_ok:
                row_first = "HELD_ID_DATE_DIMENSION_MISMATCH"
            elif not horse_ok or horse in seen_h or not number_ok or number is not None and number in seen_n:
                row_first = "HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY"
            elif not status_ok:
                row_first = "HELD_UNKNOWN_ENTRY_STATUS"
        if horse_ok:
            seen_h.add(horse)
        if number is not None:
            seen_n.add(number)
    fact("entry_rows_primary_visit", row_first is None, row_first or "HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY", ("entries_present",))
    book.add("all_entry_dates", all_dates, ("entries_present",))
    book.add("all_entry_identities", all(c[1] and c[2] for c in row_checks) and all(len(v) == 1 for v in horses.values()) and all(len(v) == 1 for v in numbered.values()), ("entries_present",))
    book.add("all_entry_statuses", statuses, ("entries_present",))
    started = [row for row in entries if row.get("entry_status") == "started"]
    nonstarted = [row for row in entries if row.get("entry_status") in {"cancelled", "excluded"}]
    result["partition"] = {"all_entries": len(entries), "started": len(started), "nonstarted": len(nonstarted), "disjoint_and_complete": len(started) + len(nonstarted) == len(entries)}
    fact("entry_counts", all(whole(r.get("n_entries"), 1) == len(entries) and whole(r.get("n_started"), 0) == len(started) for r in entries), "HELD_ENTRY_COUNT_MISMATCH", ("entries_present", "all_entry_statuses"))
    fact("started_numbers", all(whole(r.get("horse_number"), 1) in range(1, 19) for r in started), "HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY", ("all_entry_statuses",))
    fact("nonstarter_results_empty", all(r.get("result_status") is None and r.get("finish_order") is None for r in nonstarted), "HELD_NONSTARTER_RESULT_CONTRADICTION", ("all_entry_statuses",))
    fact("no_disqualified", all(r.get("result_status") != "disqualified" for r in started), "HELD_DISQUALIFIED_NOT_SUPPORTED", ("all_entry_statuses",))
    fact("known_started_results", all(r.get("result_status") in {"finished", "stopped"} for r in started), "HELD_UNKNOWN_OR_MISSING_STARTED_RESULT", ("all_entry_statuses",))
    strip = panel["field_horse_numbers"]
    need(type(strip) is list and all(type(n) is int and 1 <= n <= 18 for n in strip), "strict_candidate_strip_schema")
    non_numbers = {whole(r.get("horse_number"), 1) for r in nonstarted}
    start_numbers = {whole(r.get("horse_number"), 1) for r in started}
    fact("strip_excludes_nonstarter", not set(strip).intersection(non_numbers), "HELD_NOT_SUPPORTED_NONSTARTER_ROW", ("all_entry_statuses",))
    fact("strip_started_bijection", len(strip) == len(set(strip)) == len(started) and set(strip) == start_numbers, "HELD_ROW_ORDER_OR_STOPPED_SET_MISMATCH", ("started_numbers", "all_entry_statuses"))
    finished = [r for r in started if r.get("result_status") == "finished"]
    stopped = [r for r in started if r.get("result_status") == "stopped"]
    ranks = [whole(r.get("finish_order"), 1) for r in finished]
    rank_valid = None not in ranks
    fact("finished_ranks_integer", rank_valid, "HELD_FINISHED_RANK_INVALID_OR_GAPPED", ("known_started_results",))
    fact("finished_ranks_unique", len(ranks) == len(set(ranks)), "EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE", ("finished_ranks_integer",))
    fact("finished_ranks_complete", rank_valid and set(ranks) == set(range(1, len(finished) + 1)), "HELD_FINISHED_RANK_INVALID_OR_GAPPED", ("finished_ranks_integer", "finished_ranks_unique"))
    fact("stopped_rank_empty_or_zero", all(r.get("finish_order") is None or whole(r.get("finish_order"), 0) == 0 for r in stopped), "HELD_UNKNOWN_OR_MISSING_STARTED_RESULT", ("known_started_results",))
    ordered_finished = [whole(r.get("horse_number"), 1) for _, r in sorted(zip(ranks, finished), key=lambda pair: pair[0])] if rank_valid else []
    stopped_numbers = {whole(r.get("horse_number"), 1) for r in stopped}
    fact("finished_prefix_stopped_tail", strip[:len(ordered_finished)] == ordered_finished and set(strip[len(ordered_finished):]) == stopped_numbers, "HELD_ROW_ORDER_OR_STOPPED_SET_MISMATCH", ("finished_ranks_complete", "stopped_rank_empty_or_zero", "strip_started_bijection"))
    result["rank_facts"] = {"finished_count": len(finished), "stopped_count": len(stopped), "finished_order": ordered_finished if rank_valid else None, "stopped_numbers": sorted(n for n in stopped_numbers if n is not None), "stopped_tail_internal_order_proven": False}
    literal_set = {row["literal"] for row in notes}
    note_reason = "PDF_EXPLICIT_DEAD_HEAT_NOTE" if "同着" in literal_set else "HELD_UNSUPPORTED_SPECIAL_PAYMENT" if literal_set & SPECIAL_NOTES else "HELD_PDF_NOTE_ROLE_NOT_SUPPORTED"
    fact("no_unsupported_notes", not notes, note_reason)
    winners = {}
    for kind, allowed_count in (("win", {1}), ("place", {2, 3})):
        values = panel["positive_pairs"][kind]
        numbers = [whole(r.get("horse_number"), 1) for r in values]
        valid = len(values) in allowed_count and None not in numbers and len(numbers) == len(set(numbers)) and set(numbers) <= set(strip)
        fact(kind + "_pair_membership", valid, "HELD_PAYOUT_RESULT_SET_DISAGREEMENT")
        money_ok = all(type(r.get("payout_yen")) is int and r["payout_yen"] >= 100 and r["payout_yen"] % 10 == 0 and r.get("stake_yen") == 100 for r in values)
        fact(kind + "_payment_contract", money_ok, "HELD_UNSUPPORTED_SPECIAL_PAYMENT", (kind + "_pair_membership",))
        # 100.0 is accepted by primary equality; record stricter type finding only.
        if any(type(r.get("stake_yen")) is not int for r in values):
            result["additional_findings"].append(kind + "_stake_not_exact_integer")
        physical = {whole(r.get("horse_number"), 1) for r in finished if whole(r.get("finish_order"), 1) is not None and whole(r.get("finish_order"), 1) <= len(values)}
        fact(kind + "_rank_target_set", set(numbers) == physical, "HELD_PAYOUT_RESULT_SET_DISAGREEMENT", (kind + "_pair_membership", "finished_ranks_complete", "started_numbers"))
        winners[kind] = sorted(n for n in numbers if n is not None)
    fact("win_subset_place", set(winners["win"]) <= set(winners["place"]), "HELD_PAYOUT_RESULT_SET_DISAGREEMENT", ("win_pair_membership", "place_pair_membership"))

    first = None
    for name, reason in stages:
        if book.rows[name]["state"] != "PASS":
            first = (name, reason)
            break
    reached = [name for name, _ in stages[:next((i for i, pair in enumerate(stages) if pair == first), len(stages))]]
    flags = dict(FLAGS)
    flags["pdf_status_annotation_observed"] = bool(notes)
    flags["db_fullfield_verified"] = "strip_started_bijection" in reached
    flags["db_rank_status_verified"] = "stopped_rank_empty_or_zero" in reached
    flags["pdf_row_order_matched"] = "finished_prefix_stopped_tail" in reached
    flags["positive_pairs_complete"] = first is None
    expected = {"catalog_index": panel["catalog_index"], "physical_panel_slot": panel["physical_panel_slot"], "race_id": rid, "race_date": panel.get("race_date"), "printed_race_number": panel.get("race"), "program_race_number_annotation": panel.get("program_race_number_annotation"), "flags": flags, "status": "JOIN_CONSISTENT_PENDING_QA" if first is None else "EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE" if first[1] == "EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE" else "EXCLUDED_PDF_EXPLICIT_DEAD_HEAT_NOTE" if first[1] == "PDF_EXPLICIT_DEAD_HEAT_NOTE" else "HELD", "reasons": [] if first is None else [first[1]], "notes": notes, "labels_released": 0, "zero_labels_generated": 0, "reason_policy": REASON_POLICY}
    if flags["pdf_row_order_matched"]:
        expected.update(printed_headcount=panel["printed_headcount"], strip_count=len(strip), raw_all_entry_count=len(entries), raw_started_count=len(started), pdf_field_horse_numbers=strip, db_finished_order=ordered_finished, db_stopped_numbers=sorted(stopped_numbers), printed_count_semantics_confirmed=False, sale_start_headcount=None)
    if first is None:
        expected.update(observed_positive_winner_numbers=winners, observed_place_positive_count=len(panel["positive_pairs"]["place"]))
    result.update(expected_primary=expected, independent_first_blocking_reason=first[1] if first else None, primary_reached_predicates=reached, primary_unreached_predicates=[name for name, _ in stages if name not in reached and (first is None or name != first[0])], all_evaluated_failures=[name for name, value in book.rows.items() if value["state"] == "FAIL"], predicate_unreached=[name for name, value in book.rows.items() if value["state"] == "UNREACHED"])
    return result


def coverage(rows, documents=70, slots=12):
    indexed = {}
    for row in rows:
        key = row["catalog_index"], row["physical_panel_slot"]
        need(all(type(n) is int for n in key) and key not in indexed, "duplicate_or_invalid_panel_key")
        indexed[key] = row
    need(set(indexed) == {(d, s) for d in range(documents) for s in range(1, slots + 1)}, "all_physical_panel_slots")
    return indexed


def compare_primary(facts, primary_rows):
    expected = {(row["catalog_index"], row["physical_panel_slot"]): row for row in facts}
    actual = {}
    for row in primary_rows:
        key = row["catalog_index"], row["physical_panel_slot"]
        need(key not in actual, "duplicate_primary_panel_key")
        actual[key] = row
    need(set(actual) == set(expected), "primary_all_panel_key_closure")
    results = []
    for key, fact in expected.items():
        left, right = fact["expected_primary"], actual[key]
        different = [name for name in sorted(set(left) | set(right)) if name not in left or name not in right or not equivalent(left[name], right[name])]
        results.append({"catalog_index": key[0], "physical_panel_slot": key[1], "same": not different, "different_fields": different, "independent_first_blocking_reason": fact["independent_first_blocking_reason"], "additional_predicate_failures": fact["all_evaluated_failures"], "dependent_unreached": fact.get("predicate_unreached", [])})
    return results


def sealed_then_compare(facts, private, primary_reader):
    metadata = write_rows(private / "independent-facts.jsonl.gz", facts)
    save_json(private / "independent-facts-sealed.json", {"status": "INDEPENDENT_FACTS_SEALED_BEFORE_PRIMARY_PARSE", "facts": metadata, "primary_ledger_parse_calls_before_seal": 0})
    # The callback is the sole capability for parsing primary ledger values.
    return metadata, compare_primary(facts, primary_reader())


def raw_ledger_multiset(rows):
    """JSON representation of only the frozen projection, including timestamps."""
    normalized = []
    for row in rows:
        need(set(row) == set(RAW_COLUMNS), "horse_ledger_exact13_columns")
        value = {key: item.isoformat() if isinstance(item, (date, datetime)) else item for key, item in row.items()}
        normalized.append(packed(value))
    return Counter(normalized)


def source_lineage(files, primary):
    need(primary["raw_results_path"] == RAW and primary["race_dimensions_path"] == DIMENSIONS and equivalent(primary["limits"], LIMITS), "primary_fixed_input_contract")
    for name, expected in primary["inputs_and_source_sha256"].items():
        need(files.mapping.get(name) == expected, "all_primary_recipe_bindings_inherited")
    need(files.mapping.get(PRIMARY_SOURCE) == PRIMARY_SOURCE_SHA and files.mapping.get(PLAN) == PLAN_SHA, "source_plan_anchors")
    evidence = "artifacts/highhit-pdf-payout-fullfield-join-design-20261108/"
    producer = files.json(evidence + "raw-producer-source-review.json")
    need(producer["source_sha256"] == files.mapping.get("scripts/roi_explore/highhit_inventory_20261107.py") and producer["where_filters_status_or_rank"] is False and producer["result_join_uses_race_and_horse_keys"] is True and producer["ORM_source_sha256"] == files.mapping.get("db/src/horseracing_db/models/core.py"), "all_entry_left_join_producer_evidence")
    status = files.json(evidence + "status-source-review.json")
    for name, expected in status["bindings_sha256"].items():
        need(files.mapping.get(name) == expected, "status_semantics_source_binding")
    candidate = files.json(primary["candidate_protocol_path"])
    audit = files.json(primary["candidate_audit_path"])
    bridge_audit = files.json(primary["bridge_audit_path"])
    need(audit["status"] == "PASS_INDEPENDENT_SAVED70_POSITIVE_PAYOUT_CANDIDATES" and audit["primary_protocol_sha256"] == files.mapping[primary["candidate_protocol_path"]] and audit["all_bound_input_output_SHA_before_after_equal"] is True, "audited_candidate_lineage")
    need((audit["documents"], audit["pages"], audit["scheduled_panels"], audit["ordinary_printed_headers"]) == (70, 499, 840, 839), "candidate_audit_scope")
    need(bridge_audit["status"] == "PASS_INDEPENDENT_SAVED70_SCOPED_CODE_BRIDGE" and bridge_audit["all_bound_input_output_SHA_before_after_equal"] is True and bridge_audit["payout_roles_certified"] == bridge_audit["training_rows_promoted"] == 0, "audited_bridge_not_role_certificate")
    need(candidate["bridge_audit_path"] == primary["bridge_audit_path"], "shared_audited_bridge")
    bridge_protocol = files.json(candidate["bridge_protocol_path"])
    need(bridge_audit["primary_protocol_sha256"] == files.mapping[candidate["bridge_protocol_path"]], "bridge_protocol_anchor")
    roots = []
    for root, audit_record, expected_count in ((primary["candidate_output_root"], audit, 352), (candidate["bridge_output_root"], bridge_audit, 492)):
        root = root.rstrip("/")
        manifest = files.json(root + "/files-sha256.json")
        need(len(manifest) == expected_count, "inherited_output_manifest_count")
        closure(ROOT / root, manifest)
        for name, expected in manifest.items():
            need(files.mapping.get(root + "/" + name) == audit_record["files_sha256"].get(root + "/" + name) == expected, "audited_stream_output_binding")
        roots.append((root, manifest))
    for recipe in (candidate, bridge_protocol):
        for name, expected in recipe["inputs_and_source_sha256"].items():
            if name in files.mapping:
                need(files.mapping[name] == expected, "inherited_recipe_disagreement")
    return candidate, roots


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def worker(protocol_path, private, expected_sha):
    retained = protocol_path.read_bytes()
    need(hashlib.sha256(retained).hexdigest() == expected_sha, "retained_protocol_sha")
    protocol = json.loads(retained)
    need(set(protocol) == {"schema_version", "inputs_and_source_sha256", "runtime", "limits", "privacy", "outputs", "monitor", "primary_protocol_path", "primary_output_root"} and type(protocol["schema_version"]) is int and protocol["schema_version"] == 1, "audit_protocol_schema")
    need(equivalent(protocol["limits"], LIMITS), "fixed_limits")
    need(equivalent(protocol["privacy"], {"details": "coordinator-private", "public": "aggregate-only", "initial_image_reads_sealed": False, "result_auditor_is_initial_reader": False}), "unchanged_machine_only_privacy")
    need(private.resolve() == (ROOT / protocol["outputs"]["private"]).resolve(), "frozen_private_output")
    primary_root = protocol["primary_output_root"].rstrip("/")
    need(primary_root.startswith("artifacts/highhit-pdf-fullfield-join-20261108/coordinator-private/"), "primary_private_scope")
    files = BoundFiles(protocol["inputs_and_source_sha256"], primary_root)
    for name in (SOURCE, TEST, PLAN, protocol["primary_protocol_path"], primary_root + "/race-ledger.jsonl.gz", primary_root + "/horse-ledger.jsonl.gz", primary_root + "/files-sha256.json", primary_root + "/child-completed.json"):
        need(name in files.mapping, "required_input_binding")
    need(files.mapping[SOURCE] == digest(Path(__file__)) and files.mapping[protocol["primary_protocol_path"]] == PRIMARY_PROTOCOL_SHA, "executing_source_primary_protocol")
    primary = files.json(protocol["primary_protocol_path"])
    candidate, audited_roots = source_lineage(files, primary)
    packages, runtime_before = check_runtime(protocol["runtime"], files)
    need(equivalent(protocol["runtime"], primary["runtime"]), "same_frozen_2197_runtime")
    parquet = packages["pyarrow.parquet"]
    metadata = {"raw": projected_footer(files.path(RAW), RAW_COLUMNS, parquet), "dimensions": projected_footer(files.path(DIMENSIONS), DIM_COLUMNS, parquet)}
    need(hashlib.sha256(packed(metadata)).hexdigest() == protocol["monitor"]["projected_parquet_metadata_sha256"], "pre_value_footer_freeze")
    need(sum(row["projected_compressed_bytes"] for row in metadata.values()) <= LIMITS["projected_compressed_bytes"] and sum(row["projected_uncompressed_bytes"] for row in metadata.values()) <= LIMITS["projected_uncompressed_bytes"], "combined_projection_cap")
    save_json(private / "projected-parquet-metadata.json", metadata)
    candidate_root = primary["candidate_output_root"].rstrip("/")
    catalogs = files.json(candidate["catalog_path"])["links"]
    need(len(catalogs) == 70 and [d["catalog_index"] for d in candidate["documents"]] == list(range(70)), "catalog_document_closure")
    panels = []
    for document in candidate["documents"]:
        prefix = candidate_root + "/" + str(document["catalog_index"]).zfill(3)
        stream_metadata = files.json(prefix + "/stream-manifest.json")
        rows = read_rows(files, prefix + "/panels.jsonl.gz", stream_metadata["panels.jsonl.gz"])
        need([row["physical_panel_slot"] for row in rows] == list(range(1, 13)), "document_slot_order")
        panels.extend(rows)
    panel_by_key = coverage(panels)
    candidates = [row for row in panels if row["status"] == "POSITIVE_CANDIDATES_ONLY"]
    candidate_ids = [row["race_id"] for row in candidates]
    need(len(candidates) == LIMITS["candidate_races"] and len(set(candidate_ids)) == len(candidate_ids) and all(type(rid) is str and re.fullmatch("2024[0-9]{8}", rid) is not None for rid in candidate_ids), "fixed_candidate_identity_closure")
    need(all("2024-10-01" <= row["race_date"] <= "2024-12-31" for row in candidates), "candidate_date_scope")
    raw = parquet.read_table(files.path(RAW), columns=list(RAW_COLUMNS), filters=[("race_id", "in", candidate_ids)], use_threads=False, pre_buffer=False).to_pylist()
    dimensions = parquet.read_table(files.path(DIMENSIONS), columns=list(DIM_COLUMNS), filters=[("race_id", "in", candidate_ids)], use_threads=False, pre_buffer=False).to_pylist()
    need(len(raw) <= LIMITS["returned_raw_rows"] and len(dimensions) <= LIMITS["returned_dimension_rows"], "returned_row_cap")
    indexed_raw, indexed_dim = defaultdict(list), defaultdict(list)
    for source, index in ((raw, indexed_raw), (dimensions, indexed_dim)):
        for row in source:
            need(row["race_id"] in set(candidate_ids), "unexpected_filtered_race")
            index[row["race_id"]].append(row)
    facts, page_count, pdf_receipts = [], 0, []
    for document in candidate["documents"]:
        index = document["catalog_index"]
        prefix = candidate_root + "/" + str(index).zfill(3)
        cm = files.json(prefix + "/stream-manifest.json")
        sm = files.json(document["source_stream_manifest_path"])
        bm = files.json(document["bridge_stream_manifest_path"])
        adapter = read_rows(files, prefix + "/adapter.jsonl.gz", cm["adapter.jsonl.gz"])
        auxiliary = read_rows(files, prefix + "/auxiliary.jsonl.gz", cm["auxiliary.jsonl.gz"])
        pages = read_rows(files, document["source_streams"]["pages"], sm["pages.jsonl.gz"])
        characters = read_rows(files, document["source_streams"]["characters"], sm["characters.jsonl.gz"])
        admissions = read_rows(files, document["bridge_streams"]["character_admission"], bm["character_admission.jsonl.gz"])
        codes = read_rows(files, document["bridge_streams"]["code_consensus"], bm["code_consensus.jsonl.gz"])
        proofs = read_rows(files, document["bridge_streams"]["page_proofs"], bm["page_proofs.jsonl.gz"])
        check_adapter_backlinks(characters, adapter, admissions, codes)
        need([p["page0"] for p in pages] == list(range(len(pages))) and len(pages) in {7, 8} and [p["page0"] for p in proofs] == list(range(len(pages))), "all_source_bridge_pages")
        need({(r["catalog_index"], r["page0"], r["column"]) for r in auxiliary} == {(index, page0, column) for page0 in range(6, len(pages)) for column in (0, 1)} and len(auxiliary) == 2 * (len(pages) - 6), "all_auxiliary_stream_rows")
        page_count += len(pages)
        by_page = defaultdict(list)
        for row in adapter:
            need(type(row["page0"]) is int and row["page0"] in range(len(pages)), "adapter_page_range")
            by_page[row["page0"]].append(row)
        for page, proof in zip(pages, proofs, strict=True):
            need(page["character_count"] == len(by_page[page["page0"]]) and proof["catalog_index"] == index, "page_character_scope")
            need(all(equivalent(value, page[key]) for key, value in proof["page_geometry_and_coverage"].items()), "bridge_page_geometry_backlink")
        for slot in range(1, 13):
            panel = panel_by_key[index, slot]
            page = pages[(slot - 1) // 2]
            records = [r for r in by_page[page["page0"]] if (r["x"] < page["width"] / 2) == ((slot - 1) % 2 == 0)]
            pdf = pdf_panel_facts(panel, page, records, catalogs[index])
            if panel["status"] != "CANCELLED_NO_RACE":
                need(not proofs[page["page0"]]["page_hold_reasons"], "inherited_bridge_page_not_held")
            rid = panel.get("race_id")
            fact = derive_facts(panel, indexed_raw[rid], indexed_dim[rid], pdf["notes"])
            fact["pdf_stream_facts"] = pdf
            facts.append(fact)
        pdf_receipts.append({"catalog_index": index, "characters": len(characters), "adapter": len(adapter), "admissions": len(admissions), "codes": len(codes), "pages": len(pages)})
    need(page_count == 499, "source_all499_pages")
    coverage(facts)
    need(not files.primary_read_enabled, "primary_parse_still_disabled")

    def primary_reader():
        # Sole transition: prior independent stream and receipt already exist.
        need((private / "independent-facts-sealed.json").is_file(), "facts_receipt_before_primary_read")
        files.primary_read_enabled = True
        manifest = files.json(primary_root + "/files-sha256.json")
        closure(ROOT / primary_root, manifest)
        for name, expected in manifest.items():
            need(files.mapping.get(primary_root + "/" + name) == expected, "primary_output_closure_bindings")
        completed = files.json(primary_root + "/child-completed.json")
        need(completed["protocol_sha256"] == PRIMARY_PROTOCOL_SHA and completed["all_input_SHA_before_after_equal"] is True, "primary_complete_receipt")
        # Primary write_rows metadata lacks uncompressed digest; recompute it
        # under finite gzip caps, with frozen compressed SHA already checked.
        ledger_name = primary_root + "/race-ledger.jsonl.gz"
        result, size = [], 0
        with gzip.open(files.path(ledger_name), "rb") as source:
            while line := source.readline(LIMITS["gzip_line_bytes"] + 1):
                size += len(line)
                need(len(line) <= LIMITS["gzip_line_bytes"] and size <= LIMITS["gzip_stream_bytes"] and len(result) < LIMITS["scheduled_panels"], "primary_ledger_stream_cap")
                result.append(json.loads(line))
        horses, horse_size = [], 0
        with gzip.open(files.path(primary_root + "/horse-ledger.jsonl.gz"), "rb") as source:
            while line := source.readline(LIMITS["gzip_line_bytes"] + 1):
                horse_size += len(line)
                need(len(line) <= LIMITS["gzip_line_bytes"] and horse_size <= LIMITS["gzip_stream_bytes"] and len(horses) < LIMITS["returned_raw_rows"], "primary_horse_stream_cap")
                horses.append(json.loads(line))
        need(raw_ledger_multiset(horses) == raw_ledger_multiset(raw), "primary_horse_projection_multiset_parity")
        return result

    sealed, comparison = sealed_then_compare(facts, private, primary_reader)
    write_rows(private / "primary-comparison.jsonl.gz", comparison)
    save_json(private / "pdf-stream-coverage.json", {"documents": pdf_receipts, "pages": page_count, "scheduled_panels": len(facts), "common_pdf_extraction_lineage_is_inherited": True})
    mismatches = sum(not row["same"] for row in comparison)
    qualified = sum(f["expected_primary"].get("raw_started_count", 0) for f in facts if f["expected_primary"]["status"] == "JOIN_CONSISTENT_PENDING_QA")
    need(qualified <= LIMITS["qualified_started_rows"], "qualified_output_cap")
    files.check()
    _, runtime_after = check_runtime(protocol["runtime"], files)
    for root, manifest in audited_roots:
        closure(ROOT / root, manifest)
    primary_manifest = files.json(primary_root + "/files-sha256.json")
    closure(ROOT / primary_root, primary_manifest)
    need(digest(protocol_path) == expected_sha and rss_bytes() <= LIMITS["RSS_bytes"], "post_protocol_rss_guard")
    aggregate = {"status": "PASS_INDEPENDENT_FULLFIELD_RECOMPUTE_PENDING_QA" if mismatches == 0 else "FAIL_INDEPENDENT_FULLFIELD_COMPARISON", "scheduled_panels": len(facts), "candidate_races": len(candidates), "returned_raw_rows": len(raw), "returned_dimension_rows": len(dimensions), "primary_mismatch_panels": mismatches, "additional_findings": sum(len(f["additional_findings"]) for f in facts), "predicate_failure_count": sum(len(f["all_evaluated_failures"]) for f in facts), "dependent_unreached_count": sum(len(f.get("predicate_unreached", [])) for f in facts), "qualified_started_row_count": qualified, "original_image_amount_QA_passed": False, "settlement_fact_qualified": False, "formal_labels_created": 0, "zero_labels_generated": 0, "ML_fits": 0, "ROI_scores": 0, "DB_calls": 0, "HTTP_calls": 0, "PDF_engine_calls": 0, "price_columns_decoded": False, "can_adopt": False, "source_sha256": files.mapping[SOURCE]}
    save_json(private / "aggregate.json", public_aggregate(aggregate))
    save_json(private / "child-completed.json", {"protocol_sha256": expected_sha, "all_input_SHA_before_after_equal": True, "independent_facts": sealed, "primary_parsed_only_after_facts_seal": True, "inputs_sha256": files.mapping, "runtime_before": runtime_before, "runtime_after": runtime_after, "source_io_estimated_bytes": files.estimated_io, "runtime_hash_io_separate": True, "source_IO_envelope_is_estimate_not_measured": True, "physical_target_only_decode_proven": False, "price_columns_decoded": False, "peak_RSS_bytes": rss_bytes(), "all_A_B_initials_sealed_is_not_asserted": True})


def public_aggregate(value):
    counts = {"scheduled_panels", "candidate_races", "returned_raw_rows", "returned_dimension_rows", "primary_mismatch_panels", "additional_findings", "predicate_failure_count", "dependent_unreached_count", "qualified_started_row_count", "formal_labels_created", "zero_labels_generated", "ML_fits", "ROI_scores", "DB_calls", "HTTP_calls", "PDF_engine_calls"}
    booleans = {"original_image_amount_QA_passed", "settlement_fact_qualified", "price_columns_decoded", "can_adopt", "automatic_retry", "details_are_coordinator_private"}
    need(type(value) is dict and set(value) <= counts | booleans | {"status", "source_sha256", "phase", "errorclass"}, "public_allowlist")
    need(value.get("status") in {"PASS_INDEPENDENT_FULLFIELD_RECOMPUTE_PENDING_QA", "FAIL_INDEPENDENT_FULLFIELD_COMPARISON", "GLOBAL_STOP_INDEPENDENT_FULLFIELD_AUDIT"}, "public_status")
    for name, item in value.items():
        if name in counts:
            need(type(item) is int and item >= 0, "public_count_type")
        elif name in booleans:
            need(type(item) is bool, "public_boolean_type")
        elif name == "source_sha256":
            need(type(item) is str and re.fullmatch("[0-9a-f]{64}", item) is not None, "public_sha_type")
        elif name in {"phase", "errorclass"}:
            need(item in {"supervisor", "child", "AuditStop", "Exception", "TimeoutExpired", "OSError"}, "public_error_enum")
    for name in ("formal_labels_created", "zero_labels_generated", "ML_fits", "ROI_scores", "DB_calls", "HTTP_calls", "PDF_engine_calls"):
        need(value.get(name, 0) == 0, "public_no_new_label_fit_return_or_external_call")
    need(value.get("can_adopt", False) is False and value.get("price_columns_decoded", False) is False and value.get("original_image_amount_QA_passed", False) is False and value.get("settlement_fact_qualified", False) is False, "qualification_not_promoted")
    return value


def supervise(protocol_path, private, public):
    need(not private.exists() and private.resolve().is_relative_to(ROOT / OUTPUT_PREFIX / "coordinator-private"), "exclusive_private_destination")
    need(not public.exists() and public.resolve().is_relative_to(ROOT / OUTPUT_PREFIX) and "coordinator-private" not in public.resolve().parts, "exclusive_public_destination")
    retained = protocol_path.read_bytes()
    protocol_sha = hashlib.sha256(retained).hexdigest()
    protocol = json.loads(retained)
    need(equivalent(protocol["limits"], LIMITS) and equivalent(protocol["outputs"], {"private": str(private.resolve().relative_to(ROOT)), "public": str(public.resolve().relative_to(ROOT))}), "supervisor_frozen_limits_outputs")
    monitor = protocol["monitor"]
    ps = Path(monitor["ps_executable"])
    need(ps == Path("/bin/ps") and ps.is_file() and digest(ps) == monitor["ps_sha256"], "monitor_executable_binding")
    private.mkdir(parents=True, mode=0o700)
    public.parent.mkdir(parents=True, exist_ok=True)
    save_json(private / "supervisor-started.json", {"protocol_sha256": protocol_sha, "started_at_utc": datetime.now(timezone.utc).isoformat(), "automatic_retry": False, "argv_or_environment_logged": False})
    process, peak, started = None, 0, time.monotonic()
    try:
        with (private / "child.stdout").open("xb") as stdout, (private / "child.stderr").open("xb") as stderr:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child-protocol", str(protocol_path), "--child-private", str(private), "--expected-protocol-sha", protocol_sha], stdout=stdout, stderr=stderr)
            while process.poll() is None:
                need(time.monotonic() - started <= LIMITS["wall_seconds"], "child_observation_deadline")
                probe = subprocess.run([str(ps), "-p", str(process.pid), "-o", "rss="], capture_output=True, timeout=2, check=False)
                if probe.returncode != 0 or not probe.stdout.strip().isdigit():
                    need(process.poll() is not None, "child_rss_monitor_unknown")
                    break
                peak = max(peak, int(probe.stdout.strip()) * 1024)
                need(peak <= LIMITS["RSS_bytes"], "child_rss_cap")
                time.sleep(.1)
            code = process.wait(timeout=5)
            stdout.flush()
            os.fsync(stdout.fileno())
            stderr.flush()
            os.fsync(stderr.fileno())
        need(code == 0 and time.monotonic() - started <= LIMITS["wall_seconds"], "child_complete_deadline")
        need(digest(protocol_path) == protocol_sha and digest(ps) == monitor["ps_sha256"], "supervisor_binding_unchanged")
        completed = json.loads((private / "child-completed.json").read_bytes())
        need(completed["protocol_sha256"] == protocol_sha and completed["all_input_SHA_before_after_equal"] is True and completed["primary_parsed_only_after_facts_seal"] is True, "child_complete_receipt")
        aggregate = public_aggregate(json.loads((private / "aggregate.json").read_bytes()))
        save_json(private / "execution.json", {"status": "COMPLETED_PRIVATE_CHILD", "child_PID": process.pid, "return_code": code, "elapsed_seconds": time.monotonic() - started, "monitored_peak_RSS_bytes": peak, "argv_or_environment_logged": False})
    except Exception as exc:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        save_json(private / "global-failure.json", {"status": "GLOBAL_STOP_NO_AUTOMATIC_RETRY", "exception_type": type(exc).__name__, "private_traceback": traceback.format_exc(), "retry_authorized": False, "partial_prefix_is_not_success": True})
        aggregate = public_aggregate({"status": "GLOBAL_STOP_INDEPENDENT_FULLFIELD_AUDIT", "phase": "supervisor", "errorclass": type(exc).__name__ if type(exc).__name__ in {"AuditStop", "TimeoutExpired", "OSError"} else "Exception", "automatic_retry": False, "details_are_coordinator_private": True, "can_adopt": False})
    save_json(private / "files-sha256.json", {str(p.relative_to(private)): digest(p) for p in sorted(private.rglob("*")) if p.is_file()})
    save_json(public, aggregate)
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
    args = parser.parse_args()
    if args.child_protocol is not None:
        need(args.protocol is None and args.child_private is not None and args.expected_protocol_sha is not None, "child_arguments")
        need(args.child_private.is_dir() and args.child_private.resolve().is_relative_to(ROOT / OUTPUT_PREFIX / "coordinator-private"), "child_private_scope")
        try:
            worker(args.child_protocol, args.child_private, args.expected_protocol_sha)
        except Exception as exc:
            save_json(args.child_private / "child-failure.json", {"exception_type": type(exc).__name__, "private_traceback": traceback.format_exc(), "automatic_retry": False})
            raise SystemExit(1) from None
        return
    need(args.protocol is not None and args.private_out is not None and args.public_summary is not None, "supervisor_arguments")
    result = supervise(args.protocol, args.private_out, args.public_summary)
    if result["status"] != "PASS_INDEPENDENT_FULLFIELD_RECOMPUTE_PENDING_QA":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
