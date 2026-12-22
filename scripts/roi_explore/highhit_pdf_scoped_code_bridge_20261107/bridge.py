"""Fixed saved70 conservative all-resource code bridge; no PDF engine or payouts."""

from collections import Counter, defaultdict
import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[3]
MAIN = "artifacts/highhit-pdf-bulk-inventory-20261107/run01/"
PLAN = "docs/plan/highhit-pdf-scoped-code-bridge-20261107.md"
STREAMS = (
    "fonts",
    "outlines",
    "operations",
    "characters",
    "font-parity",
    "unsupported",
    "pages",
)
LIMITS = {
    "documents": 70,
    "max_rows_per_document": 2500000,
    "max_stream_bytes": 536870912,
    "max_document_bytes": 1073741824,
    "max_output_bytes_per_document": 536870912,
    "max_line_bytes": 16777216,
    "max_scopes_per_document": 32768,
    "max_path_commands": 20000,
}
ALLOWED = (
    "scripts/roi_explore/highhit_pdf_scoped_code_bridge_20261107/",
    "artifacts/highhit-pdf-scoped-code-bridge-20261107/",
    "artifacts/highhit-pdf-scoped-code-review-20261107/",
    "artifacts/highhit-pdf-bulk-inventory-20261107/",
    "artifacts/highhit-pdf-bulk-inventory-independent-20261107/",
    "artifacts/highhit-pdf-glyph-corpus-20261107/",
    "artifacts/highhit-pdf-glyph-20261107/",
    "artifacts/highhit-pdf-payout-recovery-20261107/",
    "artifacts/highhit-place-pdf-acquisition-20261107/",
    "artifacts/highhit-place-pdf-pilot-20261107/raw/",
    PLAN,
)
FONT_KEYS = {
    "page0",
    "resource",
    "font_object",
    "subtype",
    "basefont",
    "encoding",
    "ToUnicode_present",
    "embedded",
    "ToUnicode_stream_sha256",
    "ToUnicode_object",
    "ToUnicode_mode",
    "Encoding_object",
    "alias_mode_sha256",
    "Differences_code_to_glyph",
    "classification",
}
MEANING_KEYS = {
    "cell_id",
    "signature",
    "status",
    "numeric_value",
    "kind",
    "exact_payload",
}
PARENT_ROW = {
    "cell_id",
    "sheet",
    "image_sha256",
    "visible_reading",
    "numeric_value",
    "kind",
    "confidence",
    "ambiguous",
}
INDEP_ROW = {
    "image_sha256",
    "image_path",
    "cell_id",
    "visible_reading",
    "numeric_value",
    "kind",
    "confidence",
    "ambiguous",
}
COMPARE_ROW = {
    "cell_id",
    "classification_agreement",
    "numeric_value",
    "kind",
    "numeric_candidate",
}
FOUR = ("numeric_value", "kind", "confidence", "ambiguous")
NUMERIC_KINDS = {"enclosed_integer", "plain_integer"}
NOTE_REASONS = {
    "unknown_exact_glyph_no_semantic_assignment",
    "same_font_bytes_different_Encoding_or_ToUnicode_mode",
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def exactkeys(row, keys, reason):
    need(type(row) is dict and set(row) == set(keys), reason)


def canon(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def signature(value):
    return hashlib.sha256(canon(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def safe(name, pdf_hash_only=False):
    need(
        type(name) is str and not Path(name).is_absolute() and name.startswith(ALLOWED),
        "input_path_scope",
    )
    p = ROOT / name
    need(
        p.resolve().is_relative_to(ROOT)
        and p.is_file()
        and not p.is_symlink()
        and (
            p.suffix.lower() != ".pdf"
            or (
                pdf_hash_only
                and name.startswith(
                    (
                        "artifacts/highhit-place-pdf-acquisition-20261107/raw/",
                        "artifacts/highhit-place-pdf-pilot-20261107/raw/",
                    )
                )
            )
        ),
        "input_path_or_PDF_forbidden",
    )
    return p


def syncdir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, obj):
    data = (
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    )
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    syncdir(path.parent)


def payload_bytes(payload):
    exactkeys(payload, {"fontMatrix", "advance", "path"}, "payload_schema")
    need(
        len(payload["fontMatrix"]) == 6
        and 0 < len(payload["path"]) <= LIMITS["max_path_commands"],
        "payload_geometry_shape",
    )
    nums = list(payload["fontMatrix"]) + [payload["advance"]]
    opened = False
    sizes = {"moveTo": 1, "lineTo": 1, "curveTo": 3, "closePath": 0}
    for command, points in payload["path"]:
        need(command in sizes and len(points) == sizes[command], "path_command")
        if command == "moveTo":
            need(not opened, "unclosed_contour")
            opened = True
        else:
            need(opened, "unopened_contour")
        if command == "closePath":
            opened = False
        for point in points:
            need(len(point) == 2, "point_arity")
            nums.extend(point)
    need(
        not opened and all(type(v) in (int, float) and math.isfinite(v) for v in nums),
        "nonfinite_or_open_geometry",
    )
    return canon(payload)


def mode_of(font):
    value = {
        "Encoding": font["encoding"],
        "ToUnicode_present": font["ToUnicode_present"],
        "ToUnicode_stream_sha256": font["ToUnicode_stream_sha256"],
        "ToUnicode_mode": font["ToUnicode_mode"],
    }
    need(signature(value) == font["alias_mode_sha256"], "font_mode_hash")
    return value


def parse_differences(encoding):
    if type(encoding) is not dict or type(encoding.get("/Differences")) is not list:
        return None, "not_explicit_Differences"
    result = {}
    code = None
    for item in encoding["/Differences"]:
        if type(item) is int:
            if not 0 <= item <= 255:
                return None, "Differences_code_out_of_byte_range"
            code = item
        elif (
            type(item) is str
            and item.startswith("/")
            and code is not None
            and 0 <= code <= 255
        ):
            if str(code) in result:
                return None, "duplicate_Differences_code"
            result[str(code)] = item
            code += 1
        else:
            return None, "unsupported_Differences_sequence"
    return result, None


def build_scopes(fonts, doc):
    scopes = []
    final = defaultdict(set)
    by_page = defaultdict(lambda: defaultdict(list))
    resources = defaultdict(dict)
    for row0, font in enumerate(fonts):
        exactkeys(font, FONT_KEYS, "font_record_schema")
        need(
            type(font["page0"]) is int
            and font["page0"] >= 0
            and type(font["resource"]) is str,
            "font_scope_identity",
        )
        page = font["page0"]
        resource = font["resource"]
        need(resource not in resources[page], "duplicate_page_resource")
        mode = mode_of(font)
        diff, error = parse_differences(font["encoding"])
        if diff is not None:
            need(
                diff == font["Differences_code_to_glyph"],
                "saved_Differences_map_inconsistent",
            )
        refs = []
        for embed0, embedded in enumerate(font["embedded"]):
            digest = embedded["sha256"]
            final[digest].add(font["alias_mode_sha256"])
            supported = (
                font["subtype"] == "/Type1"
                and embedded["stream_kind"] == "/FontFile3"
                and embedded["stream_subtype"] == "/Type1C"
                and font["ToUnicode_present"] is False
                and font["ToUnicode_mode"] is None
                and diff is not None
            )
            scope = {
                "scope_id": f"{doc:03d}:{page}:{resource}:{row0}:{embed0}",
                "catalog_index": doc,
                "page0": page,
                "resource": resource,
                "font_object": font["font_object"],
                "font_sha256": digest,
                "mode_sha256": font["alias_mode_sha256"],
                "complete_mode": mode,
                "embedded_metadata": embedded,
                "supported_single_byte_mode": supported,
                "mode_hold_reason": error
                or (None if supported else "unsupported_font_mode"),
                "Differences": diff,
                "early_embedded_ambiguity_flag_not_used": embedded.get(
                    "alias_mode_ambiguous_observed"
                ),
            }
            scopes.append(scope)
            by_page[page][digest].append(scope)
            refs.append(scope)
        resources[page][resource] = refs
    need(len(scopes) <= LIMITS["max_scopes_per_document"], "font_scope_cap")
    return scopes, by_page, resources, {k: sorted(v) for k, v in final.items()}


def final_alias_check(final, parity):
    records = {}
    for row in parity:
        if row.get("scope") == "whole_document_final_alias_modes":
            key = row["font_sha256"]
            need(key not in records, "duplicate_final_alias_record")
            records[key] = row
    need(set(records) == set(final), "final_alias_font_coverage")
    for key, modes in final.items():
        need(
            records[key]["mode_sha256"] == modes
            and records[key]["ambiguous"] == (len(modes) > 1),
            "whole_document_alias_inconsistent",
        )


def outline_index(rows):
    result = {}
    for row in rows:
        key = (row["font_sha256"], row["glyph_name"])
        need(key not in result, "duplicate_font_glyph")
        result[key] = row
        if row["classification"] in ("known_exact_shape", "unknown_exact_shape"):
            data = payload_bytes(row["payload"])
            need(
                hashlib.sha256(data).hexdigest() == row["signature"],
                "outline_payload_SHA",
            )
        else:
            need(
                row["classification"]
                in ("notdef_not_semantic_template", "empty_glyph_not_template"),
                "unknown_outline_class",
            )
    return result


def all_scope_geometry(candidates, code, outlines):
    resolutions = []
    reasons = []
    geometries = []
    if not candidates:
        return [], None, ["no_resource_candidates"]
    for scope in candidates:
        row = {
            "scope_id": scope["scope_id"],
            "resource": scope["resource"],
            "font_object": scope["font_object"],
            "mode_sha256": scope["mode_sha256"],
            "font_sha256": scope["font_sha256"],
        }
        reason = None
        glyph = None
        if not scope["supported_single_byte_mode"]:
            reason = scope["mode_hold_reason"]
        elif type(code) is not int or not 0 <= code <= 255:
            reason = "code_not_single_byte"
        elif str(code) not in scope["Differences"]:
            reason = "missing_explicit_Differences_code"
        else:
            glyph = scope["Differences"][str(code)].lstrip("/")
            record = outlines.get((scope["font_sha256"], glyph))
            if glyph == ".notdef":
                reason = "notdef_not_numeric"
            elif record is None:
                reason = "referenced_glyph_payload_missing"
            elif record["classification"] == "notdef_not_semantic_template":
                reason = "notdef_not_numeric"
            elif record["classification"] == "empty_glyph_not_template":
                reason = "empty_glyph_no_payload"
            else:
                data = payload_bytes(record["payload"])
                geometries.append((record["signature"], data, record["payload"]))
                row.update(
                    signature=record["signature"],
                    canonical_payload_sha256=hashlib.sha256(data).hexdigest(),
                )
        row.update(glyph_name=glyph, hold_reason=reason)
        resolutions.append(row)
        if reason:
            reasons.append(reason)
    if not reasons and len({(s, b) for s, b, _ in geometries}) != 1:
        reasons.append("all_resource_geometry_not_unanimous")
    return resolutions, (geometries[0] if not reasons else None), sorted(set(reasons))


def operation_sequences(rows, resources, target_sha, recorded_unsupported=()):
    permitted = {
        (row.get("operation_index"), row["reason"]) for row in recorded_unsupported
    }
    state = None
    stack = []
    previous = -1
    tuples = []
    perfont = defaultdict(list)
    issues = [
        row["reason"]
        for row in recorded_unsupported
        if row["reason"] not in NOTE_REASONS
    ]
    uses = []
    for row in rows:
        op = row["operator"]
        index = row["operation_index"]
        need(type(index) is int and index > previous, "operation_index_order")
        previous = index
        if op == "q":
            exactkeys(
                row,
                {
                    "page0",
                    "operation_index",
                    "operator",
                    "font_before_after",
                    "stack_depth_after",
                },
                "q_schema",
            )
            stack.append(state)
            need(
                row["font_before_after"] == state
                and row["stack_depth_after"] == len(stack),
                "q_state_mismatch",
            )
        elif op == "Q":
            exactkeys(
                row,
                {
                    "page0",
                    "operation_index",
                    "operator",
                    "font_after",
                    "stack_depth_after",
                },
                "Q_schema",
            )
            if stack:
                state = stack.pop()
            else:
                issues.append("unbalanced_graphics_font_stack")
            need(
                row["font_after"] == state and row["stack_depth_after"] == len(stack),
                "Q_state_mismatch",
            )
        elif op == "Tf":
            exactkeys(
                row,
                {
                    "page0",
                    "operation_index",
                    "operator",
                    "selected_font_resource",
                    "font_size",
                },
                "Tf_schema",
            )
            need(
                type(row["font_size"]) in (int, float)
                and math.isfinite(row["font_size"]),
                "font_size_nonfinite",
            )
            state = row["selected_font_resource"]
        elif op in ("Tj", "TJ", "'", '"'):
            expected_keys = {
                "page0",
                "operation_index",
                "operator",
                "font_resource",
                "resource_resolved",
                "chunks",
                "prefix_numeric_operands",
            }
            if (
                index,
                "invalid_textshow_arity",
            ) in permitted and "prefix_numeric_operands" not in row:
                expected_keys.remove("prefix_numeric_operands")
                need(row["chunks"] == [], "invalid_arity_record_has_unexplained_chunks")
                issues.append("invalid_textshow_arity")
            exactkeys(row, expected_keys, "textshow_schema")
            need(
                row["font_resource"] == state
                and row["resource_resolved"] == (state in resources),
                "textshow_saved_font_state_mismatch",
            )
            if op in ("'", '"'):
                issues.append("unsupported_quote_text_operator")
            refs = resources.get(state, [])
            shas = {s["font_sha256"] for s in refs}
            if not refs:
                issues.append("unresolved_font_resource")
            relevant = bool(shas & target_sha)
            if relevant and len(shas) != 1:
                issues.append("resource_embedded_SHA_not_unique")
            font = next(iter(shas)) if len(shas) == 1 else None
            last_chunk = -1
            for chunk0, chunk in enumerate(row["chunks"]):
                need(
                    type(chunk["chunk_index"]) is int
                    and chunk["chunk_index"] > last_chunk,
                    "chunk_index_order",
                )
                if chunk["chunk_index"] != chunk0:
                    need(
                        (index, "unpreserved_text_operand") in permitted,
                        "unexplained_chunk_index_gap",
                    )
                    issues.append("unpreserved_text_operand")
                last_chunk = chunk["chunk_index"]
                if "numeric_spacing" in chunk:
                    exactkeys(
                        chunk,
                        {"chunk_index", "numeric_spacing"},
                        "numeric_spacing_schema",
                    )
                    need(
                        type(chunk["numeric_spacing"]) in (int, float)
                        and math.isfinite(chunk["numeric_spacing"]),
                        "spacing_nonfinite",
                    )
                    continue
                exactkeys(
                    chunk,
                    {"chunk_index", "raw_hex", "raw_byte_length"},
                    "raw_chunk_schema",
                )
                need(
                    type(chunk["raw_hex"]) is str and len(chunk["raw_hex"]) % 2 == 0,
                    "raw_hex_shape",
                )
                data = bytes.fromhex(chunk["raw_hex"])
                need(len(data) == chunk["raw_byte_length"], "raw_byte_length_mismatch")
                if font in target_sha:
                    for offset, code in enumerate(data):
                        tuples.append((font, code))
                        perfont[font].append(code)
                        uses.append(
                            {
                                "operation_index": index,
                                "chunk_index": chunk["chunk_index"],
                                "byte_offset": offset,
                                "resource": state,
                                "font_sha256": font,
                                "code": code,
                            }
                        )
        elif op == "Do":
            exactkeys(
                row,
                {"page0", "operation_index", "operator", "resource", "xobject_subtype"},
                "Do_schema",
            )
            if row["xobject_subtype"] != "/Image":
                issues.append("Form_or_unresolved_XObject_not_traversed")
        else:
            raise ValueError("unexpected_saved_operator_schema")
    if stack:
        issues.append("unclosed_graphics_font_stack")
    return tuples, dict(perfont), uses, sorted(set(issues))


def native_backlink(row, native):
    ident = row["font_id_within_page"]
    need(
        ident is not None or row["font_sha256"] is None,
        "missing_font_id_with_nonnull_SHA",
    )
    if ident is not None:
        need(
            ident in native and native[ident]["sha256"] == row["font_sha256"],
            "character_native_font_backlink",
        )


def char_context(row):
    if row["generated_flag"] == 1:
        return "GENERATED_NOT_AUTHENTIC"
    if row["generated_flag"] != 0:
        return "UNKNOWN_GENERATED_STATUS"
    if type(row["unicode"]) is not int or not 0 <= row["unicode"] <= 255:
        return "PDFium_code_not_single_byte"
    matrix = row["text_object_matrix"]
    if (
        not isinstance(matrix, list)
        or len(matrix) != 6
        or not all(type(v) in (int, float) and math.isfinite(v) for v in matrix)
    ):
        return "missing_or_invalid_textobject_matrix"
    a, b, c, d, _, _ = matrix
    if a <= 0 or d <= 0 or b != 0 or c != 0:
        return "rotated_reflected_or_sheared_textobject"
    if (
        type(row["text_object_handle_within_page"]) is not int
        or row["text_object_handle_within_page"] <= 0
    ):
        return "missing_textobject_handle"
    return None


def sequence_proof(raw, chars, target):
    projected = [
        (row["font_sha256"], row["unicode"])
        for row in chars
        if row["font_sha256"] in target and row["generated_flag"] == 0
    ]
    fonts = set(target)
    by_raw = defaultdict(list)
    by_chars = defaultdict(list)
    for font, code in raw:
        by_raw[font].append(code)
    for font, code in projected:
        by_chars[font].append(code)
    perfont = {
        font: {
            "raw_count": len(by_raw[font]),
            "PDFium_count": len(by_chars[font]),
            "equal": by_raw[font] == by_chars[font],
        }
        for font in sorted(fonts)
    }
    return {
        "page_global_equal": raw == projected,
        "raw_target_occurrences": len(raw),
        "PDFium_target_occurrences": len(projected),
        "perfont": perfont,
        "all_perfont_equal": all(v["equal"] for v in perfont.values()),
    }


def numeric_record(geometry, meaning, reasons):
    status = "HELD"
    value = None
    kind = None
    if not reasons and geometry:
        if meaning is None:
            reasons.append("no_frozen_semantic_candidate")
        elif (
            meaning["status"] == "NUMERIC_MEANING_CANDIDATE" and meaning["use_allowed"]
        ):
            status = "NUMERIC_MEANING_CANDIDATE"
            value = meaning["numeric_value"]
            kind = meaning["kind"]
        elif meaning["status"] == "NON_NUMERIC" and meaning["use_allowed"]:
            status = "NON_NUMERIC"
            kind = "non_numeric"
        else:
            reasons.append("semantic_uncertain_or_held")
    return status, value, kind, sorted(set(reasons))


# The finite CLI/semantic provenance and per-document driver follow below.


def read(path):
    return json.loads(Path(path).read_text())


def load_semantics(protocol):
    legacy = protocol["legacy"]
    new = protocol["semantics"]
    exactkeys(
        legacy,
        {
            "outline_path",
            "parent_read_path",
            "independent_read_path",
            "contact_png_path",
        },
        "legacy_role_schema",
    )
    exactkeys(
        new,
        {
            "meaning_candidates_path",
            "parent_read_path",
            "independent_read_path",
            "comparison_path",
            "contact_summary_path",
            "contact_protocol_path",
            "meaning_bindings_protocol_path",
            "cells_path",
            "contact_run_root",
        },
        "new_semantic_role_schema",
    )
    meanings = {}
    known_payload = {}
    outline = read(safe(legacy["outline_path"]))
    parent = read(safe(legacy["parent_read_path"]))
    indep = read(safe(legacy["independent_read_path"]))
    image_sha = sha(safe(legacy["contact_png_path"]))
    need(
        outline["input_pdf_sha256"]
        == "c932eda63ab5dc32cd2edf642658505c1e0e35050fd6d248607dad53bf86b1ef"
        and parent["contact_sheet_sha256"] == image_sha
        and indep["image_sha256"] == image_sha
        and indep["parent_number_reading_received_before_this_record"] is False,
        "legacy_blind_read_provenance",
    )
    cells = outline["contact_sheet_order"]
    first = parent["glyph_semantics"]
    second = indep["cells"]
    need(len(cells) == len(first) == len(second) == 15, "legacy15_count")
    values = []
    for cell, p, i in zip(cells, first, second, strict=True):
        need(
            cell["cell"] == p["cell"] == i["cell"]
            and cell["signature"] == p["signature"]
            and type(i["read_number"]) is int
            and type(p["value"]) is int
            and p["value"] == i["read_number"]
            and i["ambiguous"] is False
            and i["confidence"] == "clear",
            "legacy_read_disagreement",
        )
        value = p["value"]
        need(
            1 <= value <= 15 and cell["signature"] not in meanings,
            "legacy_numeric_or_duplicate",
        )
        matches = [r for r in outline["records"] if r["signature"] == cell["signature"]]
        need(bool(matches), "legacy_payload_missing")
        for record in matches:
            payload = {k: record[k] for k in ("fontMatrix", "advance", "path")}
            data = payload_bytes(payload)
            need(
                hashlib.sha256(data).hexdigest() == cell["signature"],
                "legacy_payload_SHA",
            )
            if cell["signature"] in known_payload:
                need(
                    known_payload[cell["signature"]] == data, "legacy_payload_collision"
                )
            known_payload[cell["signature"]] = data
        meanings[cell["signature"]] = {
            "status": "NUMERIC_MEANING_CANDIDATE",
            "numeric_value": value,
            "kind": "legacy_pilot_numeric",
            "use_allowed": True,
            "canonical_payload": known_payload[cell["signature"]],
            "origin": "legacy_independently_verified15",
            "read_sources_sha256": {
                key: sha(safe(legacy[key]))
                for key in (
                    "outline_path",
                    "parent_read_path",
                    "independent_read_path",
                    "contact_png_path",
                )
            },
        }
        values.append(value)
    need(
        sorted(values) == list(range(1, 16)) and parent["values_by_cell"] == values,
        "legacy15_values",
    )
    candidates = read(safe(new["meaning_candidates_path"]))
    p = read(safe(new["parent_read_path"]))
    i = read(safe(new["independent_read_path"]))
    comparison = read(safe(new["comparison_path"]))
    contact_summary = read(safe(new["contact_summary_path"]))
    contact_cells = read(safe(new["cells_path"]))
    exactkeys(
        candidates,
        {
            "status",
            "records",
            "counts",
            "protocol_sha256",
            "font_code_bridge",
            "payout_support",
            "teacher_labels_released",
            "ML_fits",
            "ROI_scores",
            "can_adopt",
        },
        "meaning_candidates_top_schema",
    )
    exactkeys(
        p,
        {"reader", "status", "scope", "protocol_sha256", "summary_sha256", "records"},
        "parent_read_top_schema",
    )
    exactkeys(
        i,
        {
            "status",
            "recorded_at_utc",
            "reader",
            "protocol_sha256",
            "summary_path",
            "summary_sha256",
            "reference_scope",
            "all_nine_images_visually_read",
            "parent_or_metrics_reading_values_received_before_record",
            "cells_provenance_font_scopes_raw_payload_old_anchors_teacher_payout_roi_not_consulted",
            "caption_used_only_for_cell_identity",
            "numeric_range_correction_applied",
            "reading_is_visual_contact_only_not_original_pdf_or_code_role_certificate",
            "first_record_immutable",
            "count",
            "cells",
        },
        "independent_read_top_schema",
    )
    exactkeys(
        comparison,
        {
            "status",
            "parent_sha256",
            "independent_sha256",
            "records",
            "agreement_fields",
            "differences",
            "counts",
            "numeric_candidates",
            "unicode_transcription_equality_certified",
            "raw_code_bridge",
            "payout_labels_released",
            "rows",
            "can_adopt",
        },
        "comparison_top_schema",
    )
    need(
        candidates["status"] == "EXACT_PAYLOAD_CANDIDATES_ONLY"
        and candidates["font_code_bridge"] is False
        and candidates["payout_support"] is False
        and candidates["can_adopt"] is False
        and candidates["teacher_labels_released"]
        == candidates["ML_fits"]
        == candidates["ROI_scores"]
        == 0,
        "semantic_input_scope",
    )
    need(
        i["parent_or_metrics_reading_values_received_before_record"] is False
        and i["numeric_range_correction_applied"] is False,
        "independent_blinding",
    )
    for key in (
        "all_nine_images_visually_read",
        "cells_provenance_font_scopes_raw_payload_old_anchors_teacher_payout_roi_not_consulted",
        "caption_used_only_for_cell_identity",
        "reading_is_visual_contact_only_not_original_pdf_or_code_role_certificate",
        "first_record_immutable",
    ):
        need(i[key] is True, "independent_read_scope")
    contact_sha = sha(safe(new["contact_summary_path"]))
    proto_sha = sha(safe(new["contact_protocol_path"]))
    need(
        p["summary_sha256"] == i["summary_sha256"] == contact_sha
        and p["protocol_sha256"]
        == i["protocol_sha256"]
        == contact_summary["protocol_sha256"]
        == proto_sha
        and candidates["protocol_sha256"]
        == sha(safe(new["meaning_bindings_protocol_path"])),
        "contact_read_binding",
    )
    need(
        comparison["parent_sha256"] == sha(safe(new["parent_read_path"]))
        and comparison["independent_sha256"] == sha(safe(new["independent_read_path"]))
        and comparison["records"] == 135
        and comparison["agreement_fields"] == list(FOUR),
        "comparison_binding",
    )
    need(
        comparison["unicode_transcription_equality_certified"] is False
        and comparison["raw_code_bridge"] is False
        and comparison["can_adopt"] is False
        and comparison["payout_labels_released"] == 0,
        "comparison_scope",
    )
    need(
        len(contact_summary["sheets"]) == 9
        and len(p["records"])
        == len(i["cells"])
        == len(candidates["records"])
        == len(comparison["rows"])
        == len(contact_cells)
        == i["count"]
        == 135,
        "read135_coverage",
    )
    differences = []
    count_kinds = Counter(
        {"non_numeric": 0, "unresolved": 0, "enclosed_integer": 0, "plain_integer": 0}
    )
    statuses = Counter()
    numeric_count = 0
    for n, (left, right, cmp, binding, cell) in enumerate(
        zip(
            p["records"],
            i["cells"],
            comparison["rows"],
            candidates["records"],
            contact_cells,
            strict=True,
        ),
        1,
    ):
        exactkeys(left, PARENT_ROW, "parent_read_record_schema")
        exactkeys(right, INDEP_ROW, "independent_read_record_schema")
        exactkeys(cmp, COMPARE_ROW, "comparison_row_schema")
        exactkeys(binding, MEANING_KEYS, "meaning_record_schema")
        need(
            type(cmp["classification_agreement"]) is bool
            and type(cmp["numeric_candidate"]) is bool
            and (cmp["numeric_value"] is None or type(cmp["numeric_value"]) is int),
            "comparison_field_types",
        )
        need(
            type(left["sheet"]) is int and 1 <= left["sheet"] <= 9, "parent_sheet_type"
        )
        need(
            binding["status"] in {"NUMERIC_MEANING_CANDIDATE", "NON_NUMERIC", "HELD"}
            and (
                type(binding["numeric_value"]) is int
                if binding["status"] == "NUMERIC_MEANING_CANDIDATE"
                else binding["numeric_value"] is None
            ),
            "meaning_value_type",
        )
        identity = f"cell{n:03d}"
        need(
            left["cell_id"]
            == right["cell_id"]
            == cmp["cell_id"]
            == binding["cell_id"]
            == cell["cell_id"]
            == identity,
            "cell_order_identity",
        )
        sheet = contact_summary["sheets"][(n - 1) // 15]
        need(
            left["sheet"] == (n - 1) // 15 + 1
            and left["image_sha256"] == right["image_sha256"] == sheet["sha256"],
            "cell_image_binding",
        )
        need(
            sha(safe(new["contact_run_root"] + "/" + sheet["path"])) == sheet["sha256"],
            "contact_sheet_changed",
        )
        for row in (left, right):
            need(
                type(row["visible_reading"]) is str
                and type(row["image_sha256"]) is str,
                "reading_text_types",
            )
            need(
                row["kind"] in NUMERIC_KINDS | {"non_numeric", "ambiguous"}
                and row["confidence"] in {"clear", "uncertain"}
                and type(row["ambiguous"]) is bool,
                "reading_enum",
            )
            need(
                (type(row["numeric_value"]) is int)
                if row["kind"] in NUMERIC_KINDS
                else row["numeric_value"] is None,
                "reading_numeric_type",
            )
        disagree = {
            key: [left[key], right[key]] for key in FOUR if left[key] != right[key]
        }
        agree = not disagree
        kind = left["kind"] if agree else "unresolved"
        value = left["numeric_value"] if agree else None
        numeric = (
            agree
            and kind in NUMERIC_KINDS
            and left["confidence"] == "clear"
            and not left["ambiguous"]
        )
        expected = {
            "cell_id": identity,
            "classification_agreement": agree,
            "numeric_value": value,
            "kind": kind,
            "numeric_candidate": numeric,
        }
        need(cmp == expected, "comparison_reconstruction_disagrees")
        if disagree:
            differences.append({"cell_id": identity, "differences": disagree})
        count_kinds[kind if kind in count_kinds else "unresolved"] += 1
        numeric_count += numeric
        status = (
            "NUMERIC_MEANING_CANDIDATE"
            if numeric
            else "NON_NUMERIC"
            if kind == "non_numeric"
            else "HELD"
        )
        upstream_kind = kind if status != "HELD" else "unresolved"
        upstream_value = value if numeric else None
        need(
            binding["status"] == status
            and binding["kind"] == upstream_kind
            and binding["numeric_value"] == upstream_value
            and binding["signature"] == cell["signature"],
            "meaning_binding_disagrees",
        )
        digest = binding["signature"]
        need(digest not in meanings, "old15_new135_not_disjoint")
        data = payload_bytes(binding["exact_payload"])
        need(hashlib.sha256(data).hexdigest() == digest, "new_meaning_payload_SHA")
        allowed = (
            agree
            and left["confidence"] == "clear"
            and not left["ambiguous"]
            and status in {"NUMERIC_MEANING_CANDIDATE", "NON_NUMERIC"}
        )
        meanings[digest] = {
            "status": status,
            "numeric_value": upstream_value,
            "kind": upstream_kind,
            "use_allowed": allowed,
            "canonical_payload": data,
            "origin": "new135_blind_consensus",
            "cell_id": identity,
            "read_sources_sha256": {
                key: sha(safe(new[key]))
                for key in (
                    "meaning_candidates_path",
                    "parent_read_path",
                    "independent_read_path",
                    "comparison_path",
                )
            },
        }
        statuses[status] += 1
    need(
        comparison["differences"] == differences
        and comparison["counts"] == dict(count_kinds)
        and comparison["numeric_candidates"] == numeric_count,
        "comparison_counts_or_differences",
    )
    need(
        candidates["counts"] == dict(statuses)
        and dict(statuses)
        == {"NUMERIC_MEANING_CANDIDATE": 21, "NON_NUMERIC": 112, "HELD": 2}
        and len(meanings) == 150,
        "fixed150_semantic_partition",
    )
    return meanings, {
        "legacy": 15,
        "new_numeric": 21,
        "new_non_numeric": 112,
        "new_held": 2,
        "total_exact_signatures": 150,
        "legacy_font_sha256": sorted(
            {row["font_sha256"] for row in outline["records"]}
        ),
    }


def verify(protocol, path, initial_sha):
    need(sha(path) == initial_sha, "protocol_file_changed")
    need(protocol["limits"] == LIMITS, "limits_changed")
    runtime = protocol["runtime"]
    exactkeys(
        runtime,
        {"python", "package_versions", "runtime_files_sha256"},
        "runtime_schema",
    )
    need(
        runtime["python"] == platform.python_version()
        and runtime["package_versions"]
        == {k: version(k) for k in ("pypdf", "pypdfium2", "fonttools", "Pillow")},
        "runtime_versions_changed",
    )
    need(
        str(Path(sys.executable).resolve()) in runtime["runtime_files_sha256"],
        "runtime_executable_unbound",
    )
    for name, value in runtime["runtime_files_sha256"].items():
        need(
            Path(name).is_absolute() and Path(name).is_file() and sha(name) == value,
            "runtime_file_changed",
        )
    bindings = protocol["inputs_and_source_sha256"]
    for name, value in bindings.items():
        need(
            sha(safe(name, pdf_hash_only=name.lower().endswith(".pdf"))) == value,
            "frozen_input_changed",
        )
    required = (
        [
            protocol["raw_manifest_path"],
            protocol["inventory_audit_path"],
            PLAN,
            str(Path(__file__).relative_to(ROOT)),
            str(Path(__file__).with_name("test_bridge.py").relative_to(ROOT)),
            protocol["source_manifest_path"],
        ]
        + list(protocol["legacy"].values())
        + [v for k, v in protocol["semantics"].items() if k != "contact_run_root"]
    )
    need(all(name in bindings for name in required), "required_input_binding_missing")
    need(
        bindings[str(Path(__file__).relative_to(ROOT))] == sha(__file__),
        "executing_source_changed",
    )
    need(
        bindings[protocol["source_manifest_path"]]
        == "227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993"
        and bindings[protocol["raw_manifest_path"]]
        == "9067a49ad80281bdca1b4022e3110a02d3361d36ecbbd75f07ca628cf4e7627b"
        and bindings[protocol["inventory_audit_path"]]
        == "bbdf034a24c139650f17533dfad25c75adecd64ed4eb7930d451ec959555d679",
        "inventory_trust_anchor_changed",
    )
    audit = read(safe(protocol["inventory_audit_path"]))
    need(
        audit["status"] == "PASS_INDEPENDENT_SAVED70_INVENTORY_AUDIT"
        and audit["all_input_hashes_before_after_equal"] is True,
        "inventory_audit_not_PASS",
    )
    raw = read(safe(protocol["raw_manifest_path"]))
    need(
        len(raw) == 70
        and [r["catalog_index"] for r in raw] == list(range(70))
        and len({r["raw_path"] for r in raw}) == 70,
        "raw70_coverage",
    )
    for record in raw:
        path_raw = safe(record["raw_path"], pdf_hash_only=True)
        need(
            bindings.get(record["raw_path"]) == record["file"]["sha256"]
            and path_raw.stat().st_size == record["file"]["size_bytes"]
            and sha(path_raw) == record["file"]["sha256"],
            "raw70_size_or_SHA_changed",
        )
    need(
        bindings[protocol["semantics"]["meaning_candidates_path"]]
        == "84aaeca39cc0377db89f0faacebfd4db58ba81b74441ac75ac6f311313484c5a",
        "frozen_meaning_candidates_changed",
    )
    manifest = read(safe(protocol["source_manifest_path"]))
    need(len(manifest) == 702, "primary703_coverage")
    for relative, value in manifest.items():
        need(sha(safe(MAIN + relative)) == value, "primary_output_changed")
    docs = protocol["documents"]
    need(
        len(docs) == 70 and [row["catalog_index"] for row in docs] == list(range(70)),
        "fixed70_documents",
    )
    for doc in docs:
        exactkeys(
            doc,
            {"catalog_index", "streams", "stream_manifest_path"},
            "document_input_schema",
        )
        need(set(doc["streams"]) == set(STREAMS), "seven_stream_inputs")
        prefix = f"{MAIN}{doc['catalog_index']:03d}/"
        need(
            doc["stream_manifest_path"] == prefix + "stream-manifest.json"
            and doc["stream_manifest_path"] in bindings,
            "doc_manifest_binding",
        )
        for kind, name in doc["streams"].items():
            need(
                name == prefix + kind + ".jsonl.gz"
                and name in bindings
                and bindings[name]
                == manifest[f"{doc['catalog_index']:03d}/{kind}.jsonl.gz"],
                "doc_stream_binding",
            )
    need(sha(path) == initial_sha, "protocol_file_changed")
    return docs


def stream_rows(path, expected, budget):
    need(sha(path) == expected["compressed_sha256"], "stream_compressed_SHA")
    h = hashlib.sha256()
    size = count = 0
    with gzip.open(path, "rb") as f:
        while True:
            line = f.readline(LIMITS["max_line_bytes"] + 1)
            if not line:
                break
            need(len(line) <= LIMITS["max_line_bytes"], "stream_line_cap")
            size += len(line)
            budget[0] += len(line)
            count += 1
            need(
                size <= LIMITS["max_stream_bytes"]
                and budget[0] <= LIMITS["max_document_bytes"]
                and count <= LIMITS["max_rows_per_document"],
                "stream_size_or_row_cap",
            )
            h.update(line)
            yield json.loads(line)
    need(
        count == expected["records"]
        and size == expected["uncompressed_bytes"]
        and h.hexdigest() == expected["uncompressed_sha256"],
        "stream_content_contract",
    )


def write_stream(path, rows, budget):
    h = hashlib.sha256()
    count = size = 0
    with path.open("xb") as file:
        with gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as gz:
            for row in rows:
                data = canon(row) + b"\n"
                size += len(data)
                budget[0] += len(data)
                need(
                    budget[0] <= LIMITS["max_output_bytes_per_document"],
                    "output_size_cap",
                )
                gz.write(data)
                h.update(data)
                count += 1
        file.flush()
        os.fsync(file.fileno())
    syncdir(path.parent)
    return {
        "records": count,
        "uncompressed_bytes": size,
        "uncompressed_sha256": h.hexdigest(),
        "compressed_sha256": sha(path),
    }


def process_document(doc, meanings, semantic_proof):
    index = doc["catalog_index"]
    manifest = read(safe(doc["stream_manifest_path"]))
    budget = [0]
    data = {
        kind: list(
            stream_rows(
                safe(doc["streams"][kind]), manifest[kind + ".jsonl.gz"], budget
            )
        )
        for kind in STREAMS
    }
    scopes, by_page, resources, final = build_scopes(data["fonts"], index)
    final_alias_check(final, data["font-parity"])
    outlines = outline_index(data["outlines"])
    for row in outlines.values():
        if "signature" in row and row["signature"] in meanings:
            need(
                payload_bytes(row["payload"])
                == meanings[row["signature"]]["canonical_payload"],
                "semantic_dictionary_payload_contradiction",
            )
    summary = read(safe(f"{MAIN}{index:03d}/summary.json"))
    need(summary["parser_status"] == "INVENTORIED", "source_document_not_inventoried")
    pages = summary["pages"]
    need(type(pages) is int and 0 < pages <= 64, "page_count_schema")
    groups = {
        kind: defaultdict(list)
        for kind in ("operations", "characters", "unsupported", "font-parity")
    }
    doc_holds = []
    notes = []
    for kind in groups:
        for row in data[kind]:
            if "page0" in row:
                need(
                    type(row["page0"]) is int and 0 <= row["page0"] < pages,
                    "page_scope_outside_document",
                )
                groups[kind][row["page0"]].append(row)
            elif kind == "unsupported":
                if row["reason"] in NOTE_REASONS:
                    notes.append(row)
                else:
                    doc_holds.append(row["reason"])
            elif kind == "font-parity":
                need(
                    row.get("scope") == "whole_document_final_alias_modes",
                    "parity_scope_schema",
                )
            else:
                raise ValueError("missing_page_scope")
    need(
        sum(map(len, groups["characters"].values())) == summary["characters"],
        "source_character_coverage",
    )
    need(
        [row["page0"] for row in data["pages"]] == list(range(pages)),
        "all_pages_stream_coverage",
    )
    page_geometry = {row["page0"]: row for row in data["pages"]}
    target = {
        scope["font_sha256"]
        for scope in scopes
        if scope["embedded_metadata"]["candidate_Type1C_noToUnicode_Differences"]
    }
    code_rows = []
    char_rows = []
    page_rows = []
    all_counts = Counter()
    scope_lookup = {scope["scope_id"]: scope for scope in scopes}
    for page in range(pages):
        chars = groups["characters"][page]
        ops = groups["operations"][page]
        unsupported = groups["unsupported"][page]
        need(
            [row["index"] for row in chars] == list(range(len(chars))),
            "character_index_order",
        )
        for row in chars:
            exactkeys(
                row,
                {
                    "page0",
                    "index",
                    "unicode",
                    "generated_flag",
                    "font_id_within_page",
                    "font_sha256",
                    "text_object_matrix",
                    "text_object_handle_within_page",
                    "x",
                    "y",
                    "token",
                },
                "character_schema",
            )
            need(
                type(row["unicode"]) is int and type(row["generated_flag"]) is int,
                "character_numeric_schema",
            )
        raw, _raw_fonts, raw_uses, issues = operation_sequences(
            ops, resources[page], target, recorded_unsupported=unsupported
        )
        issues += doc_holds
        page_source = page_geometry[page]
        need(page_source["character_count"] == len(chars), "page_character_coverage")
        for field in ("MediaBox", "CropBox"):
            need(
                isinstance(page_source[field], list)
                and len(page_source[field]) == 4
                and all(
                    type(v) in (int, float) and math.isfinite(v)
                    for v in page_source[field]
                ),
                "page_box_schema",
            )
        if page_source["rotation"] != 0 or page_source["pypdf_rotation"] != 0:
            issues.append("unsupported_page_rotation")
        if page_source["UserUnit"] != 1:
            issues.append("unsupported_page_UserUnit")
        if page_source["actual_nested_Form_coverage_complete"] is not True:
            issues.append("incomplete_nested_Form_coverage")
        for record in unsupported:
            if record["reason"] not in NOTE_REASONS:
                issues.append(record["reason"])
            else:
                notes.append(record)
        proof = sequence_proof(
            raw,
            chars,
            target & set(by_page[page])
            | {r["font_sha256"] for r in chars if r["font_sha256"] in target},
        )
        if not proof["page_global_equal"]:
            issues.append("page_global_font_code_order_mismatch")
        if not proof["all_perfont_equal"]:
            issues.append("perfont_raw_PDFium_sequence_mismatch")
        native = {}
        old_comparisons = {}
        for row in groups["font-parity"][page]:
            if (
                row.get("comparison")
                == "candidate_noToUnicode_rawbytes_vs_PDFium_unicode"
            ):
                font = row["font_sha256"]
                need(font not in old_comparisons, "duplicate_saved_perfont_comparison")
                old_comparisons[font] = row
            elif "font_id" in row:
                need(row["font_id"] not in native, "duplicate_native_font_id")
                native[row["font_id"]] = row
            else:
                raise ValueError("unknown_saved_parity_schema")
        for font, row in old_comparisons.items():
            observed = proof["perfont"].get(
                font, {"raw_count": 0, "PDFium_count": 0, "equal": True}
            )
            known = (
                font in semantic_proof["legacy_font_sha256"] and len(final[font]) == 1
            )
            need(
                row["raw_count"] == observed["raw_count"]
                and row["PDFium_count"] == observed["PDFium_count"]
                and row["exact_sequence_observed"] == observed["equal"]
                and row["known_pilot_mode"] == known
                and row["applicable_nonempty"]
                == (known and bool(observed["raw_count"] or observed["PDFium_count"])),
                "saved_perfont_parity_self_contradiction",
            )
        page_candidates = {
            font
            for font, refs in by_page[page].items()
            if any(
                s["embedded_metadata"]["candidate_Type1C_noToUnicode_Differences"]
                for s in refs
            )
        }
        need(set(old_comparisons) == page_candidates, "saved_candidate_parity_coverage")
        native_counts = Counter(row["font_id_within_page"] for row in chars)
        for ident, row in native.items():
            need(
                row["character_uses"] == native_counts[ident],
                "native_handle_use_count_inconsistent",
            )
        for row in chars:
            native_backlink(row, native)
        uses = defaultdict(list)
        for use in raw_uses:
            uses[(use["font_sha256"], use["code"])].append(use)
        nongenerated = [
            row
            for row in chars
            if row["font_sha256"] in target and row["generated_flag"] == 0
        ]
        keys = set(uses) | {(r["font_sha256"], r["unicode"]) for r in nongenerated}
        code_by_key = {}
        for font, code in sorted(keys):
            resolutions, geometry, reasons = all_scope_geometry(
                by_page[page].get(font, []), code, outlines
            )
            reasons += issues
            semantic = meanings.get(geometry[0]) if geometry else None
            if semantic and geometry:
                need(
                    geometry[1] == semantic["canonical_payload"],
                    "semantic_dictionary_geometry_conflict",
                )
            status, value, kind, reasons = numeric_record(geometry, semantic, reasons)
            item = {
                "catalog_index": index,
                "page0": page,
                "font_sha256": font,
                "code": code,
                "all_candidate_resource_count": len(resolutions),
                "all_candidate_scopes": resolutions,
                "all_candidate_scope_ids": [r["scope_id"] for r in resolutions],
                "whole_document_alias_mode_sha256": final.get(font, []),
                "all_scope_geometry_unanimous": geometry is not None,
                "signature": geometry[0] if geometry else None,
                "classification": status,
                "numeric_value": value,
                "kind": kind,
                "hold_reasons": reasons,
                "raw_occurrences": uses.get((font, code), []),
                "PDFium_nongenerated_indices": [
                    r["index"]
                    for r in nongenerated
                    if r["font_sha256"] == font and r["unicode"] == code
                ],
                "page_sequence_proof_pass": proof["page_global_equal"]
                and proof["all_perfont_equal"]
                and not issues,
                "semantic_source": None
                if semantic is None
                else {k: v for k, v in semantic.items() if k != "canonical_payload"},
                "resource_assignment_to_PDFium_object_not_inferred": True,
                "payout_role_or_race_certified": False,
            }
            code_rows.append(item)
            code_by_key[(font, code)] = item
            all_counts["code_" + status] += 1
        for row in chars:
            if row["font_sha256"] not in target:
                all_counts["non_target_characters_not_semantically_attempted"] += 1
                continue
            context = char_context(row)
            base = code_by_key.get((row["font_sha256"], row["unicode"]))
            reasons = list(issues)
            if context:
                reasons.append(context)
            if base is None:
                reasons.append("no_nongenerated_code_consensus")
            elif base["classification"] == "HELD":
                reasons += base["hold_reasons"]
            classification = (
                base["classification"] if base is not None and not reasons else "HELD"
            )
            item = {
                "catalog_index": index,
                "page0": page,
                "character_index": row["index"],
                "font_sha256": row["font_sha256"],
                "code": row["unicode"],
                "generated_flag": row["generated_flag"],
                "native_font_id": row["font_id_within_page"],
                "textobject_handle_within_page": row["text_object_handle_within_page"],
                "text_object_matrix": row["text_object_matrix"],
                "origin": [row["x"], row["y"]],
                "code_consensus_classification": base["classification"]
                if base
                else None,
                "character_admission": classification,
                "numeric_value": base["numeric_value"]
                if classification == "NUMERIC_MEANING_CANDIDATE"
                else None,
                "signature": base["signature"] if base else None,
                "all_candidate_scope_ids": base["all_candidate_scope_ids"]
                if base
                else [],
                "context_hold_reasons": sorted(set(reasons)),
                "resource_assignment_to_native_object": None,
                "payout_role_or_race_certified": False,
            }
            char_rows.append(item)
            all_counts["character_" + classification] += 1
        page_rows.append(
            {
                "catalog_index": index,
                "page0": page,
                "sequence_proof": proof,
                "page_geometry_and_coverage": {
                    key: page_source[key]
                    for key in (
                        "width",
                        "height",
                        "MediaBox",
                        "CropBox",
                        "rotation",
                        "pypdf_rotation",
                        "UserUnit",
                        "actual_nested_Form_coverage_complete",
                    )
                },
                "raw_tuple_SHA256": signature(raw),
                "PDFium_tuple_SHA256": signature(
                    [(r["font_sha256"], r["unicode"]) for r in nongenerated]
                ),
                "page_hold_reasons": sorted(set(issues)),
                "source_unsupported_records": unsupported,
                "tracked_operation_records": len(ops),
                "all_character_records": len(chars),
                "target_nongenerated_characters": len(nongenerated),
                "operations_are_not_complete_PDF_operator_log": True,
            }
        )
    need(
        all(
            scope in scope_lookup
            for row in code_rows
            for scope in row["all_candidate_scope_ids"]
        ),
        "candidate_scope_backlinks",
    )
    return {
        "font_scopes": scopes,
        "code_consensus": code_rows,
        "character_admission": char_rows,
        "page_proofs": page_rows,
        "unsupported_original": data["unsupported"],
        "counts": dict(all_counts),
        "metadata": {
            "catalog_index": index,
            "pages": pages,
            "source_character_count": summary["characters"],
            "font_scope_count": len(scopes),
            "target_candidate_font_SHA_count": len(target),
            "whole_document_final_alias_modes": final,
            "prior_unknown_glyph_or_alias_notes_retained": len(notes),
            "stream_input_decompressed_bytes": budget[0],
        },
    }


def run(protocol_path, out):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    protocol_bytes = Path(protocol_path).read_bytes()
    initial = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = json.loads(protocol_bytes)
    docs = verify(protocol, protocol_path, initial)
    need(not out.exists(), "new_exclusive_output_required")
    out.mkdir(parents=True)
    save(
        out / "verification-before-data.json",
        {
            "status": "PASS_FROZEN70_BEFORE_SEMANTIC_AND_STREAM_PARSE",
            "protocol_sha256": initial,
            "limits": LIMITS,
        },
    )
    meanings, semantic_proof = load_semantics(protocol)
    ledger = []
    for doc in docs:
        need(sha(protocol_path) == initial, "protocol_file_changed")
        directory = out / f"{doc['catalog_index']:03d}"
        directory.mkdir()
        result = process_document(doc, meanings, semantic_proof)
        budget = [0]
        streams = {}
        for kind in (
            "font_scopes",
            "code_consensus",
            "character_admission",
            "page_proofs",
            "unsupported_original",
        ):
            streams[kind + ".jsonl.gz"] = write_stream(
                directory / (kind + ".jsonl.gz"), result[kind], budget
            )
        summary = {
            **result["metadata"],
            "classification_counts": result["counts"],
            "protocol_sha256": initial,
            "code_numeric_meaning_is_not_char_context_admission": True,
            "payout_roles_certified": 0,
            "new_teacher_labels": 0,
            "can_adopt": False,
            "limitations": [
                "The original operations stream tracks q/Q/Tf/textshow/Do, not every PDF operator. No claim all unknown operators were excluded.",
                "All-resource code unanimity does not uniquely identify a raw-resource/native-textobject pair; no positional resource transfer.",
                "No payout role/race completeness or original-image numeric audit performed.",
            ],
        }
        save(directory / "summary.json", summary)
        save(directory / "stream-manifest.json", streams)
        ledger.append(summary)
    verify(protocol, protocol_path, initial)
    totals = Counter()
    for row in ledger:
        totals.update(row["classification_counts"])
    summary = {
        "status": "COMPLETED70_CONSERVATIVE_SAVED_CODE_SCOPE_REVIEW",
        "documents": 70,
        "ledger": ledger,
        "semantic_provenance": semantic_proof,
        "classification_counts": dict(totals),
        "all_bound_inputs_before_after_equal": True,
        "new_numeric_code_candidates_are_not_payout_or_labels": True,
        "char_instance_admission_required_separately": True,
        "PDF_engine_calls": 0,
        "PDF_content_decodes": 0,
        "HTTP_calls": 0,
        "DB_calls": 0,
        "payout_pairs_generated": 0,
        "new_teacher_labels": 0,
        "ML_fits": 0,
        "ROI_scores": 0,
        "can_adopt": False,
    }
    need(sha(protocol_path) == initial, "protocol_file_changed")
    save(out / "summary.json", summary)
    save(
        out / "files-sha256.json",
        {
            str(p.relative_to(out)): sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    existed = args.out.exists()
    try:
        result = run(args.protocol, args.out)
    except Exception as exc:
        if (
            not existed
            and args.out.is_dir()
            and not (out := args.out / "global-failure.json").exists()
        ):
            save(
                out,
                {
                    "status": "GLOBAL_STOP_NO_RETRY",
                    "exception_type": type(exc).__name__,
                    "partial70_prefix_not_success": True,
                    "retry_authorized": False,
                },
            )
        raise
    print(
        json.dumps(
            {
                "status": result["status"],
                "documents": 70,
                "payout_pairs_generated": 0,
                "labels_released": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
