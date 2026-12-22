"""Consume immutable full-field/monetary facts; no audit algorithms or model fit.

Exact protocol keys: schema_version, inputs_and_source_sha256, runtime, limits,
privacy, outputs, monitor, comparison_protocols. comparison_protocols maps the
105 explicit Bnnn batch names to their frozen monetary protocol paths.

Infrastructure-only reuse: c34e independent audit's BoundFiles, runtime, finite
streams, closure, hashing and durable writes. Its scientific functions are never
called. Saved pixel/original-PDF evidence is inherited, not rendered again.
Parquet is historical settlement truth only, not a forecast input or asof k.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[3]
SOURCE = "scripts/roi_explore/highhit_pdf_qualified_labels_20261108/labels.py"
TEST = "scripts/roi_explore/highhit_pdf_qualified_labels_20261108/test_labels.py"
PLAN = "docs/plan/highhit-pdf-qualified-labels-20261108.md"
HELPER = "scripts/roi_explore/highhit_pdf_fullfield_independent_audit_20261108/audit.py"
PREFIX = "artifacts/highhit-pdf-qualified-labels-20261108/"
AUDIT = "artifacts/highhit-pdf-fullfield-independent-audit-20261108/"
INITIALS = "artifacts/highhit-pdf-payout-image-qa-20261107/final-initial-closure/result-first.json"
MONETARY = "artifacts/highhit-pdf-monetary-comparison-20261108/all105-comparison-progress-first.json"
READER = "artifacts/highhit-pdf-payout-image-bank-20261107/full01/public/reader-manifest.json"
PIXEL = "artifacts/highhit-pdf-payout-image-bank-independent-20261107/run01/audit.json"
ANCHORS = {
    PLAN: "071076657588f7401dfd13edc24e73d5cae289cce833e2a3974c865ee84f24f4",
    HELPER: "c34e098dab13001a46dbfffe9732b5d7c5fac1860bbe691e1e60d2c91acf4937",
    AUDIT + "protocol-first.json": "5636dff1b9d1cf1f9fbef2432004457fc0a52e75389a426e686af87f73a02d49",
    AUDIT + "actual-audit-stage-checkpoint.json": "8c552716b733aa492a44dcdb519449434d3dc97a2c617e713d71c0b1dea81fbe",
    INITIALS: "2ac23b833dcc6316693a76c8bc4f4bb960e010036824431580e7fa52e36eab52",
    MONETARY: "3048f745a47cfd19366b6453fefe5d1f0dc91574bb0ba91e1ecd43755af92e27",
    READER: "7b969e3d0f62afc6647cdd8b123d849ff11053b7a90a82854037c777d1c77bb2",
    PIXEL: "d5ce71913e47088670d39b5e04402529d39693740bae5c7237007f78f859f141",
}
PREDICATES = {
    "panel_identity", "one_dimension", "dimension_identity", "entries_present",
    "entry_rows_primary_visit", "all_entry_dates", "all_entry_identities",
    "all_entry_statuses", "entry_counts", "started_numbers",
    "nonstarter_results_empty", "no_disqualified", "known_started_results",
    "strip_excludes_nonstarter", "strip_started_bijection", "finished_ranks_integer",
    "finished_ranks_unique", "finished_ranks_complete", "stopped_rank_empty_or_zero",
    "finished_prefix_stopped_tail", "no_unsupported_notes", "win_pair_membership",
    "win_payment_contract", "win_rank_target_set", "place_pair_membership",
    "place_payment_contract", "place_rank_target_set", "win_subset_place",
}
BATCHES = {"B" + str(n).zfill(3) for n in range(1, 106)}
MATCH = "AMOUNT_MATCH_PENDING_PIXEL_AUDIT_AND_FULLFIELD"
JOIN = "JOIN_CONSISTENT_PENDING_QA"
PRIVACY = {"details": "coordinator-private", "public": "aggregate-only", "all_A_B_initials_sealed": True, "model_training_eligible": False}


class QualificationStop(Exception):
    """Only fixed error codes; no identifiers in public errors."""


def need(condition, code):
    if not condition:
        raise QualificationStop(code)


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def infrastructure(bindings):
    path = ROOT / HELPER
    need(not path.is_symlink() and path.resolve().is_relative_to(ROOT) and bindings.get(HELPER) == ANCHORS[HELPER] == digest(path), "infra_source_anchor")
    spec = importlib.util.spec_from_file_location("qualified_label_io_infrastructure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def key_of(row):
    key = row["catalog_index"], row["physical_panel_slot"]
    need(all(type(v) is int for v in key), "physical_key_type")
    return key


def index_slots(rows, documents=70, slots=12):
    output = {}
    for row in rows:
        key = key_of(row)
        need(key not in output, "duplicate_physical_key")
        output[key] = row
    need(set(output) == {(d, s) for d in range(documents) for s in range(1, slots + 1)}, "complete_physical_key_closure")
    return output


def reader_index(manifest):
    ids, physical = {}, {}
    for card in manifest["cards"]:
        key = card["catalog_index"], card["page0"] * 2 + card["column"] + 1
        need(type(card["id"]) is str and card["id"] not in ids and key not in physical, "reader_id_physical_bijection")
        need(type(card["catalog_index"]) is int and type(card["page0"]) is int and type(card["column"]) is int and 0 <= card["catalog_index"] < 70 and 0 <= card["page0"] < 6 and card["column"] in (0, 1), "reader_physical_scope")
        ids[card["id"]], physical[key] = key, card
    need(len(ids) == 840 and set(physical) == {(d, s) for d in range(70) for s in range(1, 13)}, "reader_all840_slots")
    batches, covered = {}, []
    for batch in manifest["batches"]:
        name = batch["batch_id"]
        need(name in BATCHES and name not in batches and len(batch["ids"]) == 8, "reader_batch_scope")
        batches[name] = batch["ids"]
        covered.extend(batch["ids"])
    need(set(batches) == BATCHES and len(covered) == len(set(covered)) == 840 and set(covered) == set(ids), "reader_batch_complete_partition")
    return ids, physical, batches


def ordinary_qualification(panel, primary, fact, comparison, money, card):
    """Consume sealed verdicts, not reimplement their rank/geometry algorithms."""
    key = key_of(panel)
    need(all(key_of(row) == key for row in (primary, fact, comparison)), "cross_ledger_physical_key")
    need((card["catalog_index"], card["page0"] * 2 + card["column"] + 1) == key and money["id"] == card["id"], "monetary_reader_physical_key")
    need(comparison["same"] is True and comparison["different_fields"] == [] and packed(fact["expected_primary"]) == packed(primary), "immutable_primary_independent_disagreement")
    reasons = []
    if "candidate_status" in money:
        need(money["candidate_status"] == panel["status"], "monetary_candidate_status_crosskey")
    else:
        need(money["status"] == "HELD" and money.get("candidate_pairs_accessed") is False, "unreached_monetary_candidate_contract")
        reasons.append("MONETARY_CANDIDATE_NOT_ACCESSED")
    if panel["status"] != "POSITIVE_CANDIDATES_ONLY":
        reasons.append("PREDEFINED_CANDIDATE_EXCEPTION_OR_HOLD")
    if primary["status"] != JOIN:
        reasons.append("FULLFIELD_NOT_QUALIFIED")
    if money["status"] != MATCH or money["candidate_pairs_accessed"] is not True or money["reasons"]:
        reasons.append("MONETARY_NOT_ORDINARY_MATCH")
    predicates = fact["predicates"]
    if set(predicates) != PREDICATES or any(row.get("state") != "PASS" or row.get("unmet") != [] for row in predicates.values()):
        reasons.append("INDEPENDENT_PREDICATES_NOT_ALL_PASS")
    if fact["additional_findings"] or fact["all_evaluated_failures"] or fact.get("predicate_unreached", []) or fact.get("primary_unreached_predicates", []) or fact["independent_first_blocking_reason"] is not None:
        reasons.append("INDEPENDENT_FINDING_OR_UNREACHED")
    if fact["notes"] or primary.get("notes", []):
        reasons.append("NOTES_NOT_QUALIFIED")
    if not reasons:
        flags = primary["flags"]
        need(all(flags[name] is True for name in ("db_fullfield_verified", "db_rank_status_verified", "pdf_row_order_matched", "positive_pairs_complete")), "qualified_fullfield_flags")
        need(fact["pdf_stream_facts"]["ordinary_pdf_reconstructed"] is True and fact["pdf_stream_facts"]["notes"] == [], "qualified_pdf_facts")
        need(panel["race_id"] == primary["race_id"] and panel["race_date"] == primary["race_date"], "qualified_race_identity")
    return reasons


def paid_maps(panel, started):
    maps = {}
    all_started = {row["horse_number"] for row in started}
    for kind, counts in (("win", {1}), ("place", {2, 3})):
        values = panel["positive_pairs"][kind]
        need(type(values) is list and len(values) in counts, "paid_observed_count")
        paid = {}
        for value in values:
            number, amount, stake = value["horse_number"], value["payout_yen"], value["stake_yen"]
            need(type(number) is int and 1 <= number <= 18 and number not in paid and number in all_started, "paid_unique_started_horse")
            need(type(stake) is int and stake == 100 and type(amount) is int and 100 <= amount <= 2**63 - 1 and amount % 10 == 0, "official_integer_payment_unit")
            paid[number] = amount
        physical = {row["horse_number"] for row in started if row["result_status"] == "finished" and row["finish_order"] <= len(values)}
        need(set(paid) == physical, "observed_paid_rank_set")
        maps[kind] = paid
    need(set(maps["win"]) <= set(maps["place"]), "win_subset_place")
    return maps


def final_started_rows(panel, primary, fact, entries, card, provenance):
    """Final crosskey/partition/positive-set checks on already-qualified facts."""
    need(entries and len(entries) == primary["raw_all_entry_count"], "qualified_entry_coverage")
    ids, numbers, started, nonstarted = set(), set(), [], []
    for entry in entries:
        need(entry["race_id"] == panel["race_id"] and entry["race_date"] == panel["race_date"], "qualified_raw_race_date")
        horse = entry["horse_id"]
        need(type(horse) is str and horse and horse.strip() == horse and horse not in ids, "qualified_unique_horse_id")
        ids.add(horse)
        number = entry["horse_number"]
        need(number is None or type(number) is int and number >= 1 and number not in numbers, "qualified_unique_horse_number")
        if number is not None:
            numbers.add(number)
        need(type(entry["n_entries"]) is int and entry["n_entries"] == len(entries) and type(entry["n_started"]) is int and entry["n_started"] == primary["raw_started_count"], "qualified_declared_counts")
        if entry["entry_status"] == "started":
            need(type(number) is int and 1 <= number <= 18 and entry["result_status"] in {"finished", "stopped"}, "qualified_started_identity_status")
            rank = entry["finish_order"]
            need(type(rank) is int and rank > 0 if entry["result_status"] == "finished" else rank is None or type(rank) is int and rank == 0, "qualified_result_rank_type")
            started.append(entry)
        else:
            need(entry["entry_status"] in {"cancelled", "excluded"} and entry["result_status"] is None and entry["finish_order"] is None, "qualified_nonstarter_contradiction")
            nonstarted.append(entry)
    need(len(started) == primary["raw_started_count"] and fact["partition"] == {"all_entries": len(entries), "started": len(started), "nonstarted": len(nonstarted), "disjoint_and_complete": True}, "qualified_partition_counts")
    need(len(primary["pdf_field_horse_numbers"]) == len(started) and set(primary["pdf_field_horse_numbers"]) == {r["horse_number"] for r in started}, "qualified_started_strip_bijection")
    paid = paid_maps(panel, started)
    need({kind: sorted(values) for kind, values in paid.items()} == primary["observed_positive_winner_numbers"] and len(paid["place"]) == primary["observed_place_positive_count"], "qualified_paid_ledger_crosskey")
    rows = []
    for entry in sorted(started, key=lambda row: row["horse_number"]):
        number = entry["horse_number"]
        if entry["result_status"] == "stopped":
            need(all(number not in values for values in paid.values()), "stopped_not_paid")
        rows.append({"race_id": panel["race_id"], "horse_id": entry["horse_id"], "horse_number": number, "race_date": panel["race_date"], "result_status": entry["result_status"], "finish_order": entry["finish_order"], "observed_win_paid_count": len(paid["win"]), "observed_place_paid_count": len(paid["place"]), "official_win_hit": int(number in paid["win"]), "official_place_hit": int(number in paid["place"]), "win_return_yen_per100": paid["win"].get(number, 0), "place_return_yen_per100": paid["place"].get(number, 0), "settlement_fact_qualified": True, "official_amount_image_QA": True, "sale_start_headcount": None, "asof_place_k": None, "forecast_k_asof_known": False, "model_training_eligible": False, "catalog_index": panel["catalog_index"], "physical_panel_slot": panel["physical_panel_slot"], "reader_id": card["id"], "provenance_key": provenance})
    return rows, len(nonstarted)


def qualify_one(panel, primary, fact, comparison, money, entries, card, provenance):
    reasons = ordinary_qualification(panel, primary, fact, comparison, money, card)
    scanned = panel["status"] == "POSITIVE_CANDIDATES_ONLY" and bool(entries)
    result = {"catalog_index": panel["catalog_index"], "physical_panel_slot": panel["physical_panel_slot"], "reader_id": card["id"], "race_id": panel.get("race_id"), "status": "HELD" if reasons else "QUALIFIED_SETTLEMENT_STARTED_ONLY", "reasons": reasons, "source_candidate_status": panel["status"], "source_fullfield_status": primary["status"], "source_fullfield_reasons": primary.get("reasons", []), "source_monetary_status": money["status"], "source_monetary_reasons": money["reasons"], "raw_scan_status": "SCANNED_FROZEN_CANDIDATE_SCOPE" if scanned else "NOT_SCANNED", "raw_entry_count": len(entries) if scanned else None, "raw_nonstarter_count": sum(r["entry_status"] in {"cancelled", "excluded"} for r in entries) if scanned else None, "qualified_nonstarter_excluded": None, "qualified_started_label_rows": None, "provenance_key": provenance, "settlement_fact_qualified": not reasons, "official_amount_image_QA": not reasons, "model_training_eligible": False, "forecast_k_asof_known": False}
    if reasons:
        return result, []
    rows, count = final_started_rows(panel, primary, fact, entries, card, provenance)
    result.update(qualified_nonstarter_excluded=count, qualified_started_label_rows=len(rows))
    return result, rows


def load_gzip(files, name, limit):
    rows, size = [], 0
    with gzip.open(files.path(name), "rb") as source:
        while line := source.readline(16777216 + 1):
            size += len(line)
            need(len(line) <= 16777216 and size <= 536870912 and len(rows) < limit, "finite_saved_ledger_stream")
            rows.append(json.loads(line))
    return rows


def verify_saved_closure(io, files, root):
    manifest = files.json(root.rstrip("/") + "/files-sha256.json")
    io.closure(ROOT / root, manifest)
    for relative, expected in manifest.items():
        need(files.mapping.get(root.rstrip("/") + "/" + relative) == expected, "saved_output_closure_binding")
    return manifest


def monetary_output_path(batch, execution):
    """One fixed existing path per finite batch; never discover a fallback."""
    need(type(batch) is str and batch in BATCHES and type(execution) is dict, "finite_monetary_batch")
    if "batch" in execution:
        need(execution["batch"] == batch, "monetary_execution_batch_crosskey")
    output = "artifacts/highhit-pdf-monetary-comparison-20261108/coordinator-private/" + batch + "-first"
    if "out" in execution:
        need(execution["out"] == output, "monetary_optional_out_fixed_path")
    return output


def load_monetary(files, protocol, summary, manifest, candidate_root, initial_index):
    ids, _, batches = reader_index(manifest)
    executions = summary["executions"]
    need(summary["status"] == "ALL105_BATCH_COMPARISONS_RECORDED_NOT_LABEL_RELEASE" and summary["batches"] == 105 and summary["records"] == 840 and summary["comparison_reruns"] == 0 and summary["initial_combined_closure_sha256"] == ANCHORS[INITIALS], "complete_first_monetary_comparisons")
    need(set(protocol["comparison_protocols"]) == BATCHES and len(executions) == 105 and {r["batch"] for r in executions} == BATCHES, "explicit105_comparison_protocols")
    result, seen_batches = {}, set()
    for item in executions:
        batch, execution_path = item["batch"], item["path"]
        need(batch not in seen_batches and files.mapping.get(execution_path) == item["sha256"], "monetary_execution_sha_unique")
        seen_batches.add(batch)
        execution = files.json(execution_path)
        cp_path = protocol["comparison_protocols"][batch]
        cp = files.json(cp_path)
        need(execution["exit_code"] == 0 and execution["attempt"] == 1 and execution["protocol_sha256"] == files.mapping[cp_path], "first_monetary_execution_completed")
        need(cp["batch_id"] == batch and cp["reader_manifest"] == READER and cp["candidate_root"] == candidate_root, "monetary_same_reader_candidate_source")
        need(cp["reader_a"] == initial_index["a", batch] and cp["reader_b"] == initial_index["b", batch], "monetary_final_AB_initial_crosskey")
        for name, expected in cp["inputs_and_source_sha256"].items():
            if name in files.mapping or name.startswith(("scripts/", "docs/")):
                need(files.mapping.get(name) == expected, "monetary_used_source_binding")
        for name in (cp["reader_a"], cp["reader_b"]):
            need(files.mapping.get(name) == cp["inputs_and_source_sha256"].get(name), "monetary_initial_file_binding")
        output = monetary_output_path(batch, execution)
        output_manifest = files.json(output + "/files-sha256.json")
        need(set(output_manifest) == {"ledger.json"} and files.mapping.get(output + "/ledger.json") == output_manifest["ledger.json"], "monetary_exact_ledger_manifest")
        directory = ROOT / output
        paths = list(directory.iterdir())
        need(not directory.is_symlink() and all(p.is_file() and not p.is_symlink() for p in paths) and {p.name for p in paths} == {"files-sha256.json", "ledger.json"}, "monetary_output_file_closure")
        ledger = files.json(output + "/ledger.json")
        need(ledger["batch_id"] == batch and ledger["protocol_sha256"] == files.mapping[cp_path] and ledger["inputs_SHA_before_after_equal"] is True and packed(ledger["inputs_and_source_sha256_before_after"]) == packed(cp["inputs_and_source_sha256"]), "monetary_retained_recipe_and_before_after")
        need([row["id"] for row in ledger["rows"]] == batches[batch], "monetary_exact_batch_ids")
        for row in ledger["rows"]:
            need(row["id"] in ids and row["id"] not in result and row["status"] in {MATCH, "PREDEFINED_EXCEPTION_STRUCTURAL_RECORD", "HELD"}, "monetary_unique_known_record")
            result[row["id"]] = row
    need(set(result) == set(ids) and Counter(r["status"] for r in result.values()) == summary["status_counts"], "monetary840_status_closure")
    return result


def arrow_schema(arrow):
    strings = {"race_id", "horse_id", "race_date", "result_status", "reader_id", "provenance_key"}
    integers = {"horse_number": arrow.int16(), "finish_order": arrow.int16(), "observed_win_paid_count": arrow.int8(), "observed_place_paid_count": arrow.int8(), "official_win_hit": arrow.int8(), "official_place_hit": arrow.int8(), "win_return_yen_per100": arrow.int64(), "place_return_yen_per100": arrow.int64(), "sale_start_headcount": arrow.int16(), "asof_place_k": arrow.int8(), "catalog_index": arrow.int16(), "physical_panel_slot": arrow.int8()}
    order = ["race_id", "horse_id", "horse_number", "race_date", "result_status", "finish_order", "observed_win_paid_count", "observed_place_paid_count", "official_win_hit", "official_place_hit", "win_return_yen_per100", "place_return_yen_per100", "settlement_fact_qualified", "official_amount_image_QA", "sale_start_headcount", "asof_place_k", "forecast_k_asof_known", "model_training_eligible", "catalog_index", "physical_panel_slot", "reader_id", "provenance_key"]
    nullable = {"finish_order", "sale_start_headcount", "asof_place_k"}
    return arrow.schema([arrow.field(name, arrow.string() if name in strings else integers.get(name, arrow.bool_()), nullable=name in nullable) for name in order], metadata={b"meaning": b"Historical qualified official settlement facts; never forecast features or asof k", b"stake_yen": b"100", b"nonstarter_rows": b"excluded", b"model_training_eligible": b"false"})


def table_digest(rows):
    need(len({(r["race_id"], r["horse_id"]) for r in rows}) == len(rows) and len({(r["race_id"], r["horse_number"]) for r in rows}) == len(rows), "teacher_unique_keys")
    return hashlib.sha256(packed(sorted(rows, key=lambda r: (r["race_id"], r["horse_number"], r["horse_id"])))).hexdigest()


def write_parquet(io, packages, path, rows):
    need(len(rows) <= io.LIMITS["qualified_started_rows"], "qualified_teacher_row_cap")
    arrow, parquet = packages["pyarrow"], packages["pyarrow.parquet"]
    schema = arrow_schema(arrow)
    before = table_digest(rows)
    table = arrow.Table.from_pylist(rows, schema=schema)
    need(table.nbytes <= io.LIMITS["projected_uncompressed_bytes"], "teacher_uncompressed_cap")
    with path.open("xb") as target:
        parquet.write_table(table, target, compression="zstd", row_group_size=10000)
        target.flush()
        os.fsync(target.fileno())
    io.directory_sync(path.parent)
    need(path.stat().st_size <= io.LIMITS["projected_compressed_bytes"], "teacher_compressed_cap")
    stored = parquet.ParquetFile(path)
    need(stored.schema_arrow.equals(schema, check_metadata=True) and stored.metadata.num_rows == len(rows), "teacher_parquet_schema_rows")
    need(max((stored.metadata.row_group(i).num_rows for i in range(stored.metadata.num_row_groups)), default=0) <= io.LIMITS["projected_rowgroup_rows"], "teacher_rowgroup_cap")
    readback = parquet.read_table(path, use_threads=False, pre_buffer=False).to_pylist()
    need(table_digest(readback) == before, "teacher_value_key_digest_readback")
    return {"rows": len(rows), "bytes": path.stat().st_size, "sha256": digest(path), "value_and_key_sha256": before, "schema": str(schema)}


def worker(protocol_path, private, protocol_sha):
    need(digest(protocol_path) == protocol_sha, "retained_labels_protocol")
    protocol = json.loads(protocol_path.read_bytes())
    need(set(protocol) == {"schema_version", "inputs_and_source_sha256", "runtime", "limits", "privacy", "outputs", "monitor", "comparison_protocols"} and type(protocol["schema_version"]) is int and protocol["schema_version"] == 1 and packed(protocol["privacy"]) == packed(PRIVACY), "labels_protocol_schema_privacy")
    io = infrastructure(protocol["inputs_and_source_sha256"])
    need(packed(protocol["limits"]) == packed(io.LIMITS), "inherited_finite_caps")
    need(private.resolve() == (ROOT / protocol["outputs"]["private"]).resolve(), "frozen_child_private_destination")
    files = io.BoundFiles(protocol["inputs_and_source_sha256"], "artifacts/highhit-never-parse/")
    for name, expected in ANCHORS.items():
        need(files.mapping.get(name) == expected, "qualification_evidence_anchor")
    need(files.mapping.get(SOURCE) == digest(Path(__file__)) and TEST in files.mapping, "labels_executing_source_test_bound")
    packages, runtime_before = io.check_runtime(protocol["runtime"], files)
    audit_protocol = files.json(AUDIT + "protocol-first.json")
    need(packed(protocol["runtime"]) == packed(audit_protocol["runtime"]), "same_runtime2197_not_inherited_pixel591")
    for name, expected in audit_protocol["inputs_and_source_sha256"].items():
        need(files.mapping.get(name) == expected, "all_fullfield_input_lineage_retained")
    checkpoint = files.json(AUDIT + "actual-audit-stage-checkpoint.json")
    need(checkpoint["status"] == "FIRST_ACTUAL_INDEPENDENT_FULLFIELD_AUDIT_PASS_NOT_LABEL_RELEASE" and checkpoint["all_input_SHA_before_after_equal"] is True and checkpoint["primary_parsed_only_after_independent_facts_seal"] is True and checkpoint["all_A_B_initials_closure_sha256"] == ANCHORS[INITIALS] and checkpoint["all105_monetary_comparisons_sha256"] == ANCHORS[MONETARY], "completed_audit_and_monetary_chain")
    for relative, expected in checkpoint["bindings_sha256"].items():
        need(files.mapping.get(AUDIT + relative) == expected, "audit_checkpoint_binding")
    audit_root = AUDIT + "coordinator-private/run01"
    audit_manifest = verify_saved_closure(io, files, audit_root)
    primary_root = audit_protocol["primary_output_root"].rstrip("/")
    primary_manifest = verify_saved_closure(io, files, primary_root)
    completed = files.json(audit_root + "/child-completed.json")
    need(completed["protocol_sha256"] == ANCHORS[AUDIT + "protocol-first.json"] and completed["all_input_SHA_before_after_equal"] is True and completed["primary_parsed_only_after_facts_seal"] is True, "fullfield_completion_receipt")
    audit_summary = files.json(AUDIT + "public/summary-first.json")
    need(audit_summary["status"] == "PASS_INDEPENDENT_FULLFIELD_RECOMPUTE_PENDING_QA" and audit_summary["scheduled_panels"] == 840 and audit_summary["primary_mismatch_panels"] == audit_summary["additional_findings"] == 0, "fullfield_audit_pass")
    pixel = files.json(PIXEL)
    need(pixel["status"] == "PASS_INDEPENDENT_SAVED_IMAGE_BANK" and pixel["all_bound_inputs_outputs_and_runtime_before_after_equal"] is True and pixel["cards_pixel_checked"] == 840 and pixel["private_selector_exposed"] is False, "original_saved_pixel_audit_pass")
    manifest = files.json(READER)
    pixel_protocol_path = "artifacts/highhit-pdf-payout-image-bank-independent-20261107/protocol.json"
    need(files.mapping.get(pixel_protocol_path) == pixel["protocol_sha256"], "pixel_protocol_binding")
    pixel_protocol = files.json(pixel_protocol_path)
    need(pixel_protocol["primary_run"] == "artifacts/highhit-pdf-payout-image-bank-20261107/full01" and pixel_protocol["inputs_and_source_sha256"].get(READER) == files.mapping[READER], "pixel_same_reader_manifest")
    initial = files.json(INITIALS)
    need(initial["status"] == "PASS_FINAL_COMBINED_A_B_INITIAL_METADATA_CLOSURE_NOT_LABEL_RELEASE" and initial["all_A_B_initials_sealed"] is True and initial["initial_files"] == 210 and initial["batches_per_stream"] == 105 and initial["unique_ids_per_stream"] == 840, "all_AB_initials_sealed")
    initial_keys = {}
    for row in initial["initials_sha256"]:
        key = row["role"], row["batch_id"]
        need(key not in initial_keys and key[0] in {"a", "b"} and key[1] in BATCHES and row["records"] == 8 and Path(row["path"]).name == key[1] + ".json" and files.mapping.get(row["path"]) == row["sha256"], "explicit_initial_metadata_binding")
        initial_keys[key] = row["path"]
    need(set(initial_keys) == {(role, batch) for role in ("a", "b") for batch in BATCHES}, "AB210_initial_partition")
    primary_protocol = files.json(audit_protocol["primary_protocol_path"])
    candidate_root = primary_protocol["candidate_output_root"].rstrip("/")
    candidate_protocol = files.json(primary_protocol["candidate_protocol_path"])
    money = load_monetary(files, protocol, files.json(MONETARY), manifest, candidate_root, initial_keys)
    facts = index_slots(io.read_rows(files, audit_root + "/independent-facts.jsonl.gz", files.json(audit_root + "/independent-facts-sealed.json")["facts"]))
    primary_rows = index_slots(load_gzip(files, primary_root + "/race-ledger.jsonl.gz", 840))
    comparisons = index_slots(load_gzip(files, audit_root + "/primary-comparison.jsonl.gz", 840))
    panels = []
    for doc in candidate_protocol["documents"]:
        directory = candidate_root + "/" + str(doc["catalog_index"]).zfill(3)
        sm = files.json(directory + "/stream-manifest.json")
        panels.extend(io.read_rows(files, directory + "/panels.jsonl.gz", sm["panels.jsonl.gz"]))
    panels = index_slots(panels)
    raw = load_gzip(files, primary_root + "/horse-ledger.jsonl.gz", io.LIMITS["returned_raw_rows"])
    by_race = defaultdict(list)
    for entry in raw:
        need(set(entry) == set(io.RAW_COLUMNS), "frozen13_column_horse_ledger")
        by_race[entry["race_id"]].append(entry)
    candidate_ids = {p["race_id"] for p in panels.values() if p["status"] == "POSITIVE_CANDIDATES_ONLY"}
    need(set(by_race) <= candidate_ids, "raw_only_frozen_candidate_scope")
    _, cards, _ = reader_index(manifest)
    ledger, rows = [], []
    for key, panel in sorted(panels.items()):
        card = cards[key]
        item, created = qualify_one(panel, primary_rows[key], facts[key], comparisons[key], money[card["id"]], by_race.get(panel.get("race_id"), []), card, protocol_sha)
        ledger.append(item)
        rows.extend(created)
    need(len(rows) <= io.LIMITS["qualified_started_rows"], "teacher_row_cap")
    qualified = [r for r in ledger if r["status"] == "QUALIFIED_SETTLEMENT_STARTED_ONLY"]
    need(sum(r["qualified_started_label_rows"] for r in qualified) == len(rows) and len({r["race_id"] for r in rows}) == len(qualified), "qualified_started_output_partition")
    io.write_rows(private / "qualification-ledger.jsonl.gz", ledger)
    parquet_receipt = write_parquet(io, packages, private / "qualified-started.parquet", rows)
    io.save_json(private / "settlement-provenance.json", {"provenance_key": protocol_sha, "reader_manifest_sha256": files.mapping[READER], "initial_closure_sha256": files.mapping[INITIALS], "monetary_comparisons_sha256": files.mapping[MONETARY], "pixel_audit_sha256": files.mapping[PIXEL], "fullfield_audit_checkpoint_sha256": files.mapping[AUDIT + "actual-audit-stage-checkpoint.json"], "candidate_protocol_sha256": files.mapping[primary_protocol["candidate_protocol_path"]], "candidate_root": candidate_root, "fullfield_primary_race_ledger_sha256": files.mapping[primary_root + "/race-ledger.jsonl.gz"], "fullfield_facts_sha256": files.mapping[audit_root + "/independent-facts.jsonl.gz"], "saved_pixel_original_QA_is_inherited_not_new_image_decode": True, "historically_read_research_not_unseen_or_forward": True, "model_training_requires_separate_time_audit": True, "asof_k_not_inferred": True, "parquet": parquet_receipt})
    files.check()
    _, runtime_after = io.check_runtime(protocol["runtime"], files)
    io.closure(ROOT / audit_root, audit_manifest)
    io.closure(ROOT / primary_root, primary_manifest)
    need(digest(protocol_path) == protocol_sha and io.rss_bytes() <= io.LIMITS["RSS_bytes"], "post_source_runtime_rss")
    aggregate = {"status": "COMPLETED_QUALIFIED_OFFICIAL_SETTLEMENT_FACTS", "qualification_scope": "QUALIFIED_STARTED_ROWS_ONLY", "physical_panels": len(ledger), "qualified_races": len(qualified), "held_or_excluded_panels": len(ledger) - len(qualified), "qualified_started_label_rows": len(rows), "qualified_nonstarter_excluded": sum(r["qualified_nonstarter_excluded"] for r in qualified), "raw_nonstarter_count_scanned": sum(r["raw_nonstarter_count"] for r in ledger if r["raw_scan_status"] != "NOT_SCANNED"), "raw_not_scanned_panels": sum(r["raw_scan_status"] == "NOT_SCANNED" for r in ledger), "win_target_values_created": len(rows), "place_target_values_created": len(rows), "ML_fits": 0, "ROI_scores": 0, "DB_calls": 0, "HTTP_calls": 0, "PDF_engine_calls": 0, "price_columns_decoded": False, "settlement_fact_qualified": True, "official_amount_image_QA": True, "model_training_eligible": False, "forecast_k_asof_known": False, "can_adopt": False, "source_sha256": files.mapping[SOURCE], "parquet_sha256": parquet_receipt["sha256"]}
    io.save_json(private / "aggregate.json", public_aggregate(aggregate))
    io.save_json(private / "child-completed.json", {"protocol_sha256": protocol_sha, "all_input_SHA_before_after_equal": True, "runtime_before": runtime_before, "runtime_after": runtime_after, "source_IO_estimated_bytes": files.estimated_io, "runtime_hash_IO_separate": True, "peak_RSS_bytes": io.rss_bytes(), "DB_calls": 0, "HTTP_calls": 0, "PDF_engine_calls": 0, "ML_fits": 0, "ROI_scores": 0, "can_adopt": False})


def public_aggregate(value):
    counts = {"physical_panels", "qualified_races", "held_or_excluded_panels", "qualified_started_label_rows", "qualified_nonstarter_excluded", "raw_nonstarter_count_scanned", "raw_not_scanned_panels", "win_target_values_created", "place_target_values_created", "ML_fits", "ROI_scores", "DB_calls", "HTTP_calls", "PDF_engine_calls"}
    booleans = {"price_columns_decoded", "settlement_fact_qualified", "official_amount_image_QA", "model_training_eligible", "forecast_k_asof_known", "can_adopt", "automatic_retry"}
    need(type(value) is dict and set(value) <= counts | booleans | {"status", "qualification_scope", "source_sha256", "parquet_sha256", "phase", "errorclass"}, "public_allowlist")
    need(value.get("status") in {"COMPLETED_QUALIFIED_OFFICIAL_SETTLEMENT_FACTS", "GLOBAL_STOP_QUALIFIED_SETTLEMENT_FACTS"}, "public_status")
    for name, item in value.items():
        if name in counts:
            need(type(item) is int and item >= 0, "public_count")
        elif name in booleans:
            need(type(item) is bool, "public_boolean")
        elif name.endswith("sha256"):
            need(type(item) is str and re.fullmatch("[0-9a-f]{64}", item) is not None, "public_SHA")
        elif name == "qualification_scope":
            need(item == "QUALIFIED_STARTED_ROWS_ONLY", "public_qualification_scope")
        elif name in {"phase", "errorclass"}:
            need(item in {"supervisor", "child", "QualificationStop", "Exception", "TimeoutExpired", "OSError"}, "public_error_enum")
    need(all(value.get(name, 0) == 0 for name in ("ML_fits", "ROI_scores", "DB_calls", "HTTP_calls", "PDF_engine_calls")), "no_fit_ROI_external_call")
    need(all(value.get(name, False) is False for name in ("can_adopt", "model_training_eligible", "forecast_k_asof_known", "price_columns_decoded")), "no_prediction_or_adoption_promotion")
    if value.get("settlement_fact_qualified") or value.get("official_amount_image_QA"):
        need(value.get("qualification_scope") == "QUALIFIED_STARTED_ROWS_ONLY", "qualified_subset_scope_required")
    return value


def supervise(protocol_path, private, public):
    need(not private.exists() and private.resolve().is_relative_to(ROOT / PREFIX / "coordinator-private"), "exclusive_private_output")
    need(not public.exists() and public.resolve().is_relative_to(ROOT / PREFIX) and "coordinator-private" not in public.resolve().parts, "exclusive_public_output")
    protocol_sha = digest(protocol_path)
    protocol = json.loads(protocol_path.read_bytes())
    io = infrastructure(protocol["inputs_and_source_sha256"])
    need(packed(protocol["limits"]) == packed(io.LIMITS) and packed(protocol["outputs"]) == packed({"private": str(private.resolve().relative_to(ROOT)), "public": str(public.resolve().relative_to(ROOT))}), "frozen_caps_destinations")
    ps = Path(protocol["monitor"]["ps_executable"])
    need(ps == Path("/bin/ps") and digest(ps) == protocol["monitor"]["ps_sha256"], "frozen_RSS_monitor")
    private.mkdir(parents=True, mode=0o700)
    public.parent.mkdir(parents=True, exist_ok=True)
    io.save_json(private / "supervisor-started.json", {"protocol_sha256": protocol_sha, "automatic_retry": False, "argv_or_environment_logged": False})
    process, peak, started = None, 0, time.monotonic()
    try:
        with (private / "child.stdout").open("xb") as stdout, (private / "child.stderr").open("xb") as stderr:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child-protocol", str(protocol_path), "--child-private", str(private), "--expected-protocol-sha", protocol_sha], stdout=stdout, stderr=stderr)
            while process.poll() is None:
                need(time.monotonic() - started <= io.LIMITS["wall_seconds"], "child_observation_deadline")
                probe = subprocess.run([str(ps), "-p", str(process.pid), "-o", "rss="], capture_output=True, timeout=2, check=False)
                if probe.returncode != 0 or not probe.stdout.strip().isdigit():
                    need(process.poll() is not None, "child_RSS_unknown")
                    break
                peak = max(peak, int(probe.stdout.strip()) * 1024)
                need(peak <= io.LIMITS["RSS_bytes"], "child_RSS_cap")
                time.sleep(.1)
            code = process.wait(timeout=5)
            stdout.flush()
            os.fsync(stdout.fileno())
            stderr.flush()
            os.fsync(stderr.fileno())
        need(code == 0 and time.monotonic() - started <= io.LIMITS["wall_seconds"], "child_completion_deadline")
        need(digest(protocol_path) == protocol_sha and digest(ps) == protocol["monitor"]["ps_sha256"], "supervisor_post_bindings")
        completed = json.loads((private / "child-completed.json").read_bytes())
        need(completed["protocol_sha256"] == protocol_sha and completed["all_input_SHA_before_after_equal"] is True, "completion_receipt")
        aggregate = public_aggregate(json.loads((private / "aggregate.json").read_bytes()))
        io.save_json(private / "execution.json", {"status": "PASS_PRIVATE_QUALIFIED_LABEL_CHILD", "child_PID": process.pid, "return_code": code, "elapsed_seconds": time.monotonic() - started, "monitored_peak_RSS_bytes": peak, "argv_or_environment_logged": False})
    except Exception as exc:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        io.save_json(private / "global-failure.json", {"status": "GLOBAL_STOP_NO_AUTOMATIC_RETRY", "exception_type": type(exc).__name__, "private_traceback": traceback.format_exc(), "partial_prefix_is_not_success": True, "retry_authorized": False})
        aggregate = public_aggregate({"status": "GLOBAL_STOP_QUALIFIED_SETTLEMENT_FACTS", "phase": "supervisor", "errorclass": type(exc).__name__ if type(exc).__name__ in {"QualificationStop", "TimeoutExpired", "OSError"} else "Exception", "automatic_retry": False, "can_adopt": False})
    io.save_json(private / "files-sha256.json", {str(p.relative_to(private)): digest(p) for p in sorted(private.rglob("*")) if p.is_file()})
    io.save_json(public, aggregate)
    print(json.dumps(aggregate))
    return aggregate


def main():
    parser = argparse.ArgumentParser()
    for name in ("protocol", "private-out", "public-summary", "child-protocol", "child-private"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--expected-protocol-sha")
    args = parser.parse_args()
    if args.child_protocol is not None:
        need(args.protocol is None and args.child_private is not None and args.expected_protocol_sha is not None and args.child_private.is_dir() and args.child_private.resolve().is_relative_to(ROOT / PREFIX / "coordinator-private"), "child_arguments_scope")
        try:
            worker(args.child_protocol, args.child_private, args.expected_protocol_sha)
        except Exception as exc:
            # No bootstrap helper needed for a private failure receipt.
            with (args.child_private / "child-failure.json").open("x") as target:
                json.dump({"exception_type": type(exc).__name__, "private_traceback": traceback.format_exc(), "automatic_retry": False}, target)
                target.flush()
                os.fsync(target.fileno())
            raise SystemExit(1) from None
        return
    need(args.protocol is not None and args.private_out is not None and args.public_summary is not None, "supervisor_arguments")
    result = supervise(args.protocol, args.private_out, args.public_summary)
    if result["status"] != "COMPLETED_QUALIFIED_OFFICIAL_SETTLEMENT_FACTS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
