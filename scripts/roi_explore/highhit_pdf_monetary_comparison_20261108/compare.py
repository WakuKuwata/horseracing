"""One private eight-card comparison; no candidate pair access before reader agreement."""

import argparse
from collections import Counter
from datetime import date
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "scripts/roi_explore/highhit_pdf_monetary_comparison_20261108/compare.py"
TEST = "scripts/roi_explore/highhit_pdf_monetary_comparison_20261108/test_compare.py"
PLAN = "docs/plan/highhit-pdf-monetary-reading-comparison-20261108.md"
MANIFEST_SHA = "f4e919acdf025666804e90cb41e0de537485fb280c11dce41fbdda056e794966"
AUDIT_SHA = "9afce84ecda838e5009b3a672bdd085f073c0c67c6e4ced4a4bdf58b0587395a"
IDENTITY = ("year", "month", "day", "venue", "kai", "nichime", "race")
FLAGS = ("native_resolution_or_fullpage_confirmed", "marker_visible", "WIN_label_visible", "PLACE_label_visible", "next_bet_boundary_visible")
EXCEPTIONS = {"EXCLUDED_DEAD_HEAT": "tie", "CANCELLED_NO_RACE": "cancelled", "HELD": None}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def path(name):
    need(type(name) is str and not Path(name).is_absolute() and name.startswith(("artifacts/highhit-", "scripts/roi_explore/highhit_pdf_", "docs/plan/highhit-pdf-")), "input_scope")
    p = ROOT / name
    need(p.resolve().is_relative_to(ROOT) and p.is_file() and not p.is_symlink() and p.suffix.lower() != ".pdf", "input_file_scope")
    return p


def save(p, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    with p.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(p.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    need(p.read_bytes() == data, "output_readback")


class Frozen:
    def __init__(self, bindings):
        need(type(bindings) is dict and 0 < len(bindings) <= 5000, "binding_cap")
        self.bindings = bindings

    def check(self):
        for name, expected in self.bindings.items():
            need(sha(path(name)) == expected, "frozen_input_changed")

    def read(self, name):
        need(name in self.bindings and path(name).stat().st_size <= 8388608, "bound_JSON_cap")
        with path(name).open("rb") as f:
            data = f.read(8388609)
        need(len(data) <= 8388608, "JSON_growth_cap")
        return json.loads(data)


def runtime(record):
    need(record["python"] == platform.python_version(), "runtime_python")
    need(record["package_versions"] == {name: version(name) for name in record["package_versions"]}, "runtime_versions")
    mapping = record["runtime_files_sha256"]
    need(len(mapping) == 591 and str(Path(sys.executable).resolve()) in mapping, "runtime591_executable")
    for name, expected in mapping.items():
        p = Path(name)
        need(p.is_absolute() and p.is_file() and sha(p) == expected, "runtime_SHA")


def identity(value):
    need(type(value) is dict and set(value) == set(IDENTITY), "identity_fields_unknown")
    need(type(value["venue"]) is str and value["venue"] and value["venue"] not in {"unknown", "uncertain", "不明"}, "identity_venue_unknown")
    need(all(type(value[k]) is int and value[k] > 0 for k in IDENTITY if k != "venue"), "identity_integer_unknown")
    date(value["year"], value["month"], value["day"])
    return value


def image_name(value, image_root):
    p = Path(value)
    p = p if p.is_absolute() else ROOT / p if value.startswith("artifacts/") else ROOT / image_root / p
    need(p.resolve().is_relative_to(ROOT), "image_path_scope")
    return str(p.resolve().relative_to(ROOT))


def reading_image_record(item, card):
    need(card["id"] in item["ids"], "reading_item_wrong_ID")
    if "use_individual_card" in item:
        need(set(item) == {"ids", "use_individual_card"} and item["ids"] == [card["id"]], "oversize_exact_single_card")
        need(type(item["use_individual_card"]) is dict and canonical(item["use_individual_card"]) == canonical(card["image"]), "oversize_current_image_exact")
        return item["use_individual_card"]
    need(item["resized"] is False and item["source_card_SHA"][card["id"]] == card["image"]["png_sha256"], "reading_sheet_card_trace")
    return item["image"]


def validate_reader(reader, ids, batch_id, manifest_sha, assignment_sha):
    need(reader["batch_id"] == batch_id and [r["id"] for r in reader["records"]] == ids, "ordered_full_batch_no_extra")
    declared = [reader[k] for k in ("reader_manifest_sha256", "public_reader_manifest_sha256") if k in reader]
    need(declared and all(v == manifest_sha for v in declared), "reader_manifest_backlink")
    if "reader_assignment_sha256" in reader:
        need(reader["reader_assignment_sha256"] == assignment_sha, "reader_assignment_backlink")
    if "ids" in reader:
        need(reader["ids"] == ids, "optional_top_ID_order")
    if "other_reader_or_candidate_pairs_read_before_sealing" in reader:
        need(reader["other_reader_or_candidate_pairs_read_before_sealing"] is False, "first_read_blinding_declaration")
    for key in ("teacher_reads", "candidate_pair_reads", "other_reader_record_reads"):
        if key in reader:
            need(type(reader[key]) is int and reader[key] == 0, "first_read_nonaccess_declaration")


def reading(record, allowed_images, image_root=""):
    """Ignore optional top/display prose; never fill missing observed values."""
    identity(record["printed_identity"])
    need(type(record["prior_exposure_disclosed"]) is bool and type(record["extra_missing_notes"]) is str, "record_provenance_unknown")
    need(record["state"] in {"usual", "tie", "cancelled"}, "state_unknown")
    need(record["clipped_or_uncertain"] is False and record["native_resolution_or_fullpage_confirmed"] is True, "reading_uncertain_or_not_native")
    need(all(type(record[k]) is bool for k in FLAGS), "visible_flag_unknown")
    if record["state"] == "usual":
        need(all(record[k] is True for k in FLAGS), "usual_labels_not_clear")
    views = record["viewed_images_SHA"]
    need(type(views) is list and views, "image_witness_missing")
    hashes = [v["sha256"] if type(v) is dict else v for v in views]
    need(all(type(v) is str and v in allowed_images for v in hashes), "image_SHA_not_current_card")
    for view in [v for v in views if type(v) is dict] + record.get("viewed_images", []):
        need(view["sha256"] in allowed_images and image_name(view["path"], image_root) in allowed_images[view["sha256"]], "viewed_image_path_SHA_difference")
    normalized = {"printed_identity": record["printed_identity"], "state": record["state"], **{k: record[k] for k in FLAGS}}
    for kind in ("WIN", "PLACE"):
        pairs = record[kind + "_pairs"]
        count = record["observed_" + kind + "_count"]
        need(type(pairs) is list and type(count) is int and count == len(pairs), "observed_count_unknown_or_differs")
        observed = []
        for pair in pairs:
            need(type(pair) is dict and pair["clarity"] == "clear", "pair_uncertain")
            horse, yen = pair["horse_number_or_null"], pair["payout_yen_or_null"]
            need(type(horse) is int and horse > 0 and type(yen) is int and yen > 0, "pair_bool_null_or_noninteger")
            observed.append([horse, yen])
        need(len({v[0] for v in observed}) == len(observed), "duplicate_observed_horse")
        normalized[kind] = observed
    return normalized


def reader_agreement(left, right, card, allowed_shas, image_root=""):
    row = {"id": card["id"], "status": "HELD", "reasons": [], "candidate_pairs_accessed": False}
    if left.get("id") != card["id"] or right.get("id") != card["id"]:
        row["reasons"] = ["NOT_CURRENT_CARD_ID"]
        return row, None
    try:
        a, b = reading(left, allowed_shas, image_root), reading(right, allowed_shas, image_root)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        row["reasons"] = ["READING_NOT_CLEAR_OR_BOUND", type(exc).__name__]
        return row, None
    if canonical(a) != canonical(b):
        row["reasons"] = ["READER_DIFFERENCE_INCLUDING_ORDER"]
        return row, None
    return row, a


def compare_one(left, right, card, allowed_shas, candidate_loader, image_root="", prepared=None):
    row, a = reader_agreement(left, right, card, allowed_shas, image_root) if prepared is None else prepared
    if a is None:
        return row
    candidate = candidate_loader(card)
    status = candidate["status"]
    available = {key: candidate[key] for key in IDENTITY if key in candidate}
    row["candidate_status"] = status
    row["candidate_identity_fields_available"] = list(available)
    if status in EXCEPTIONS:
        row["status"] = "PREDEFINED_EXCEPTION_STRUCTURAL_RECORD"
        row["reasons"] = ["EXCEPTION_NOT_RECLASSIFIED"]
        if a["state"] != EXCEPTIONS[status]:
            row["reasons"].append("EXCEPTION_HUMAN_STATE_DIFFERENCE")
        if set(available) != set(IDENTITY):
            row["reasons"].append("EXCEPTION_IDENTITY_PARTIAL")
        elif canonical(available) != canonical(a["printed_identity"]):
            row["reasons"].append("EXCEPTION_IDENTITY_DIFFERENCE")
        return row
    if status != "POSITIVE_CANDIDATES_ONLY" or a["state"] != "usual":
        row["reasons"] = ["NORMAL_SOURCE_OR_OBSERVATION_NOT_USUAL"]
        return row
    if set(available) != set(IDENTITY) or canonical(available) != canonical(a["printed_identity"]):
        row["reasons"] = ["CANDIDATE_PRINTED_IDENTITY_DIFFERENCE"]
        return row
    pairs = candidate["positive_pairs"]  # Deliberately the only normal-pair access gate.
    row["candidate_pairs_accessed"] = True
    expected = {kind: [[p["horse_number"], p["payout_yen"]] for p in pairs[kind.lower()]] for kind in ("WIN", "PLACE")}
    if any(canonical(a[kind]) != canonical(expected[kind]) for kind in ("WIN", "PLACE")):
        row["reasons"] = ["CANDIDATE_PAIR_DIFFERENCE_INCLUDING_ORDER"]
        return row
    row["status"] = "AMOUNT_MATCH_PENDING_PIXEL_AUDIT_AND_FULLFIELD"
    return row


def run(protocol_path, out):
    need(not out.exists() and out.resolve().is_relative_to(ROOT / "artifacts/highhit-pdf-monetary-comparison-20261108"), "exclusive_coordinator_output")
    out.mkdir(parents=True, mode=0o700)
    phase = "preflight"
    try:
        need(protocol_path.resolve().is_relative_to(ROOT) and str(protocol_path.resolve().relative_to(ROOT)).startswith("artifacts/highhit-"), "protocol_scope")
        with protocol_path.open("rb") as f:
            retained = f.read(8388609)
        protocol_sha = hashlib.sha256(retained).hexdigest()
        need(len(retained) <= 8388608, "protocol_JSON_cap")
        p = json.loads(retained)
        files = Frozen(p["inputs_and_source_sha256"])
        for name in (SOURCE, TEST, PLAN, p["reader_manifest"], p["assignments"], p["reader_a"], p["reader_b"], p["candidate_manifest"], p["candidate_audit"], p["raw_manifest"]):
            need(name in files.bindings, "required_binding")
        files.check()
        runtime(p["runtime"])
        need(files.bindings[SOURCE] == sha(Path(__file__)), "executing_source_identity")
        need(files.bindings[p["candidate_manifest"]] == MANIFEST_SHA and files.bindings[p["candidate_audit"]] == AUDIT_SHA, "original_candidate_anchors")
        manifest, assignments = files.read(p["reader_manifest"]), files.read(p["assignments"])
        need(canonical(manifest["schema"]) == canonical(assignments["schema"]), "reader_schema_declaration")
        need(assignments["reader_manifest_sha256"] == files.bindings[p["reader_manifest"]], "assignment_manifest_backlink")
        batches = [v for v in manifest["batches"] if v["batch_id"] == p["batch_id"]]
        need(len(batches) == 1 and len(batches[0]["ids"]) == 8 and len(set(batches[0]["ids"])) == 8, "one_fixed_eight_ID_batch")
        batch, ids = batches[0], batches[0]["ids"]
        need(p["reader_a"].endswith("/reader-a/" + p["batch_id"] + ".json") and p["reader_b"].endswith("/reader-b/" + p["batch_id"] + ".json"), "current_batch_reader_paths")
        readers = [files.read(p[name]) for name in ("reader_a", "reader_b")]
        for reader in readers:
            validate_reader(reader, ids, p["batch_id"], files.bindings[p["reader_manifest"]], files.bindings[p["assignments"]])
        originals = files.read(p["raw_manifest"])
        original_manifest, audit = files.read(p["candidate_manifest"]), files.read(p["candidate_audit"])
        need(audit["status"] == "PASS_INDEPENDENT_SAVED70_POSITIVE_PAYOUT_CANDIDATES" and audit["files_sha256"][p["candidate_manifest"]] == MANIFEST_SHA, "inherited_candidate_audit")
        need(files.bindings[p["raw_manifest"]] == audit["files_sha256"][p["raw_manifest"]], "inherited_raw_trace_binding")
        selected = [c for c in manifest["cards"] if c["id"] in ids]
        need(len(selected) == 8 and len({c["id"] for c in selected}) == 8, "current_card_set")
        cards = {c["id"]: c for c in selected}
        image_shas = {}
        for ident in ids:
            card = cards[ident]
            need(type(card["catalog_index"]) is int and 0 <= card["catalog_index"] < 70 and type(card["page0"]) is int and 0 <= card["page0"] < 6 and type(card["column"]) is int and card["column"] in (0, 1), "current_card_scope")
            need(card["source_pdf_sha256"] == originals[card["catalog_index"]]["file"]["sha256"], "card_PDF_trace")
            need(card["fullpage_image"] in manifest["fullpages"], "fullpage_trace")
            images = [card["image"], card["fullpage_image"]]
            for reading_sheet in batch["reading"]:
                if ident in reading_sheet["ids"]:
                    images.append(reading_image_record(reading_sheet, card))
            image_shas[ident] = {}
            for image in images:
                name = image_name(image["path"], p["image_root"])
                need(files.bindings.get(name) == image["png_sha256"], "current_image_SHA_binding")
                image_shas[ident].setdefault(image["png_sha256"], set()).add(name)
        cache = {}

        def load_candidate(card):
            doc = card["catalog_index"]
            if doc not in cache:
                prefix = p["candidate_root"].rstrip("/") + f"/{doc:03d}/"
                sm_name, panel_name = prefix + "stream-manifest.json", prefix + "panels.jsonl.gz"
                for name in (sm_name, panel_name):
                    need(files.bindings.get(name) == original_manifest[name[len(p["candidate_root"].rstrip("/")) + 1:]] == audit["files_sha256"][name], "selected_document_anchor")
                metadata = files.read(sm_name)["panels.jsonl.gz"]
                need(files.bindings[panel_name] == metadata["compressed_sha256"], "panel_stream_SHA")
                need(metadata["records"] == 12, "twelve_scheduled_document_panels")
                rows, size, h = [], 0, hashlib.sha256()
                with gzip.open(path(panel_name), "rb") as f:
                    while line := f.readline(16777217):
                        size += len(line)
                        need(len(line) <= 16777216 and size <= 134217728, "panel_stream_cap")
                        h.update(line)
                        rows.append(json.loads(line))
                        need(len(rows) <= 12, "panel_record_cap")
                need([len(rows), size, h.hexdigest()] == [metadata["records"], metadata["uncompressed_bytes"], metadata["uncompressed_sha256"]], "panel_stream_full_accounting")
                cache[doc] = rows
            found = [r for r in cache[doc] if r["catalog_index"] == doc and r["page0"] == card["page0"] and r["column"] == card["column"]]
            need(len(found) == 1, "one_selected_panel")
            return found[0]

        phase = "current_batch_comparison"
        current = list(zip(ids, readers[0]["records"], readers[1]["records"], strict=True))
        prepared = [reader_agreement(a, b, cards[ident], image_shas[ident], p["image_root"]) for ident, a, b in current]
        ledger = [compare_one(a, b, cards[ident], image_shas[ident], load_candidate, p["image_root"], ready) for (ident, a, b), ready in zip(current, prepared, strict=True)]
        phase = "final_SHA_and_private_save"
        files.check()
        runtime(p["runtime"])
        need(sha(protocol_path) == protocol_sha, "retained_protocol_disk_identity")
        save(out / "ledger.json", {"batch_id": p["batch_id"], "rows": ledger, "protocol_sha256": protocol_sha, "inputs_SHA_before_after_equal": True, "inputs_and_source_sha256_before_after": files.bindings, "runtime_files_sha256_before_after": p["runtime"]["runtime_files_sha256"], "coordinator_only": True, "JSON_decode_may_include_unselected_panel_fields_but_no_pair_field_access": True, "labels_released": 0, "zero_labels_generated": 0, "ML_fits": 0, "ROI_scores": 0, "can_adopt": False})
        save(out / "files-sha256.json", {str(q.relative_to(out)): sha(q) for q in out.iterdir() if q.is_file()})
        status = "AMOUNT_MATCH_PENDING_PIXEL_AUDIT_AND_FULLFIELD" if all(r["status"] == "AMOUNT_MATCH_PENDING_PIXEL_AUDIT_AND_FULLFIELD" for r in ledger) else "BATCH_COMPARISON_RECORDED_WITH_HELD_OR_EXCEPTION"
        return {"status": status, "records": 8, "status_counts": dict(Counter(r["status"] for r in ledger)), "labels_released": 0, "zero_labels_generated": 0, "ML_fits": 0, "ROI_scores": 0}
    except Exception as exc:
        save(out / "failure.json", {"errorclass": type(exc).__name__, "phase": phase, "private_traceback": traceback.format_exc(), "retry_authorized": False})
        return {"status": "GLOBAL_STOP_NO_AUTOMATIC_RETRY", "errorclass": type(exc).__name__, "phase": phase, "labels_released": 0, "zero_labels_generated": 0, "ML_fits": 0, "ROI_scores": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol, args.out)
    print(json.dumps(result))
    if result["status"].startswith("GLOBAL_STOP"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
