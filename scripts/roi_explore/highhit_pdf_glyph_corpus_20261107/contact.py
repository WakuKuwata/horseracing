"""Anonymous contact sheets from frozen CFF payloads; no font meanings or PDFs."""

from collections import defaultdict
import argparse
import gzip
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
MAIN = "artifacts/highhit-pdf-bulk-inventory-20261107/run01/"
AUDIT_SHA = "bbdf034a24c139650f17533dfad25c75adecd64ed4eb7930d451ec959555d679"
MAIN_MANIFEST_SHA = "227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993"
RAW_MANIFEST_SHA = "9067a49ad80281bdca1b4022e3110a02d3361d36ecbbd75f07ca628cf4e7627b"
PLAN = "docs/plan/highhit-pdf-glyph-corpus-20261107.md"
ALLOWED = (
    "scripts/roi_explore/highhit_pdf_glyph_corpus_20261107/",
    "artifacts/highhit-pdf-glyph-corpus-20261107/",
    "artifacts/highhit-pdf-bulk-inventory-20261107/",
    "artifacts/highhit-pdf-bulk-inventory-independent-20261107/",
    "artifacts/highhit-pdf-glyph-20261107/",
    "artifacts/highhit-place-pdf-acquisition-20261107/",
    "artifacts/highhit-place-pdf-pilot-20261107/raw/",
    PLAN,
)
LIMITS = {
    "documents": 70,
    "all_signatures": 150,
    "known_signatures": 15,
    "unknown_signatures": 135,
    "sheets": 9,
    "cells_per_sheet": 15,
    "columns": 5,
    "rows": 3,
    "cell_width": 180,
    "cell_height": 190,
    "glyph_box": 145,
    "cubic_segments": 24,
    "max_font_rows": 50000,
    "max_outline_rows": 100000,
    "max_ownership_occurrences": 500000,
    "max_path_commands": 20000,
    "max_stream_uncompressed_bytes": 536870912,
    "max_total_uncompressed_bytes": 1073741824,
    "max_json_line_bytes": 16777216,
    "max_output_json_bytes": 536870912,
}


def require(ok, code):
    if not ok:
        raise ValueError(code)


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def syncdir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    data = (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode()
        + b"\n"
    )
    require(len(data) <= LIMITS["max_output_json_bytes"], "output_JSON_cap")
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    syncdir(path.parent)


def safe(name, root=ROOT, pdf_hash_only=False):
    require(
        type(name) is str and not Path(name).is_absolute() and name.startswith(ALLOWED),
        "input_path_scope",
    )
    p = root / name
    require(
        (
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
        )
        and p.resolve().is_relative_to(root.resolve())
        and p.is_file()
        and not p.is_symlink(),
        "input_path_or_PDF_forbidden",
    )
    return p


def loaded_origins():
    paths = {
        str(Path(sys.executable).resolve()),
        str(Path(Image.core.__file__).resolve()),
    }
    for name in (
        "PIL",
        "PIL.Image",
        "PIL.ImageDraw",
        "PIL.ImageFont",
        "PIL.PngImagePlugin",
    ):
        paths.add(str(Path(import_module(name).__file__).resolve()))
    if getattr(ImageFont, "core", None) is not None and getattr(
        ImageFont.core, "__file__", None
    ):
        paths.add(str(Path(ImageFont.core.__file__).resolve()))
    return paths


def verify(protocol, path, initial_sha):
    require(sha(path) == initial_sha, "protocol_file_changed")
    require(protocol.get("limits") == LIMITS, "fixed_limits_changed")
    runtime = protocol["runtime"]
    require(
        set(runtime) == {"python", "package_versions", "runtime_files_sha256"},
        "runtime_schema",
    )
    require(runtime["python"] == platform.python_version(), "runtime_Python_changed")
    require(
        runtime["package_versions"]
        == {
            name: version(name)
            for name in ("pypdf", "pypdfium2", "fonttools", "Pillow")
        },
        "runtime_versions_changed",
    )
    files = runtime["runtime_files_sha256"]
    require(
        type(files) is dict and loaded_origins().issubset(files),
        "loaded_PIL_runtime_not_bound",
    )
    for name, value in files.items():
        require(
            Path(name).is_absolute() and Path(name).is_file() and sha(name) == value,
            "runtime_file_changed",
        )
    bindings = protocol["inputs_and_source_sha256"]
    required = [
        str(Path(__file__).relative_to(ROOT)),
        str(Path(__file__).with_name("test_contact.py").relative_to(ROOT)),
        PLAN,
        protocol["audit_path"],
        protocol["source_manifest_path"],
        protocol["known_outline_path"],
        protocol["raw_manifest_path"],
    ]
    require(all(name in bindings for name in required), "required_binding_missing")
    for name, value in bindings.items():
        require(
            sha(safe(name, pdf_hash_only=name.lower().endswith(".pdf"))) == value,
            "frozen_input_changed",
        )
    require(
        bindings[str(Path(__file__).relative_to(ROOT))] == sha(__file__),
        "executing_source_changed",
    )
    require(
        bindings[protocol["audit_path"]] == AUDIT_SHA
        and bindings[protocol["source_manifest_path"]] == MAIN_MANIFEST_SHA,
        "audited_source_binding_changed",
    )
    require(
        bindings[protocol["raw_manifest_path"]] == RAW_MANIFEST_SHA,
        "raw_manifest_changed",
    )
    raw_manifest = json.loads(safe(protocol["raw_manifest_path"]).read_text())
    require(
        len(raw_manifest) == 70
        and [row["catalog_index"] for row in raw_manifest] == list(range(70)),
        "raw70_index_coverage",
    )
    require(len({row["raw_path"] for row in raw_manifest}) == 70, "raw70_duplicate")
    for row in raw_manifest:
        raw_path = safe(row["raw_path"], pdf_hash_only=True)
        require(
            bindings.get(row["raw_path"]) == row["file"]["sha256"],
            "raw70_required_binding",
        )
        require(
            raw_path.stat().st_size == row["file"]["size_bytes"]
            and sha(raw_path) == row["file"]["sha256"],
            "raw70_size_or_hash_changed",
        )
    audit = json.loads(safe(protocol["audit_path"]).read_text())
    require(
        audit["status"] == "PASS_INDEPENDENT_SAVED70_INVENTORY_AUDIT"
        and audit["documents"] == 70
        and audit["all_input_hashes_before_after_equal"] is True,
        "audit_not_PASS70",
    )
    manifest = json.loads(safe(protocol["source_manifest_path"]).read_text())
    require(len(manifest) == 702, "primary_manifest_coverage")
    for relative, value in manifest.items():
        require(sha(safe(MAIN + relative)) == value, "audited_primary_output_changed")
    entries = protocol["outline_font_inputs"]
    require(
        len(entries) == 70 and [e["catalog_index"] for e in entries] == list(range(70)),
        "all70_input_order",
    )
    for e in entries:
        for key, name in (
            ("outlines_path", "outlines.jsonl.gz"),
            ("fonts_path", "fonts.jsonl.gz"),
            ("stream_manifest_path", "stream-manifest.json"),
        ):
            expected = f"{MAIN}{e['catalog_index']:03d}/{name}"
            require(
                e[key] == expected and expected in bindings,
                "doc_stream_binding_missing",
            )
            require(
                bindings[expected] == manifest[f"{e['catalog_index']:03d}/{name}"],
                "doc_stream_manifest_disagrees",
            )
    require(sha(path) == initial_sha, "protocol_file_changed")
    return entries


def validate_payload(payload):
    require(
        type(payload) is dict and set(payload) == {"fontMatrix", "advance", "path"},
        "payload_schema",
    )
    matrix = payload["fontMatrix"]
    require(isinstance(matrix, list) and len(matrix) == 6, "FontMatrix_arity")
    require(type(payload["advance"]) in (int, float), "advance_type")
    values = list(matrix) + [payload["advance"]]
    commands = payload["path"]
    require(
        isinstance(commands, list) and 0 < len(commands) <= LIMITS["max_path_commands"],
        "path_cap_or_empty",
    )
    opened = False
    arity = {"moveTo": 1, "lineTo": 1, "curveTo": 3, "closePath": 0}
    for item in commands:
        require(isinstance(item, list) and len(item) == 2, "path_command_record")
        cmd, args = item
        require(
            cmd in arity and isinstance(args, list) and len(args) == arity[cmd],
            "unsupported_path_command",
        )
        if cmd == "moveTo":
            require(not opened, "unclosed_contour")
            opened = True
        else:
            require(opened, "contour_without_move")
        if cmd == "closePath":
            opened = False
        for point in args:
            require(isinstance(point, list) and len(point) == 2, "point_arity")
            values.extend(point)
    require(not opened, "unclosed_contour")
    require(
        all(type(v) in (int, float) and math.isfinite(v) for v in values),
        "nonfinite_or_nonnumeric_geometry",
    )
    require(matrix[0] * matrix[3] - matrix[1] * matrix[2] != 0, "singular_FontMatrix")
    return payload


def transformed_commands(payload):
    validate_payload(payload)
    a, b, c, d, e, f = payload["fontMatrix"]
    commands = []
    for command, points in payload["path"]:
        transformed = [[a * x + c * y + e, b * x + d * y + f] for x, y in points]
        require(
            all(math.isfinite(v) for point in transformed for v in point),
            "affine_overflow",
        )
        commands.append((command, transformed))
    return commands


def display_lines(payload):
    commands = transformed_commands(payload)
    points = [point for _, args in commands for point in args]
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    require(xmax > xmin and ymax > ymin, "degenerate_bbox")
    scale = min(
        LIMITS["glyph_box"] / (xmax - xmin), LIMITS["glyph_box"] / (ymax - ymin)
    )
    require(math.isfinite(scale) and scale > 0, "invalid_bbox_scale")

    def pixel(point):
        return [17 + (point[0] - xmin) * scale, 10 + (ymax - point[1]) * scale]

    lines = []
    current = start = None
    for command, args in commands:
        if command == "moveTo":
            current = start = args[0]
        elif command == "lineTo":
            lines.append([pixel(current), pixel(args[0])])
            current = args[0]
        elif command == "curveTo":
            p0 = current
            p1, p2, p3 = args
            curve = []
            for step in range(25):
                t = step / 24
                u = 1 - t
                point = [
                    u**3 * p0[i]
                    + 3 * u * u * t * p1[i]
                    + 3 * u * t * t * p2[i]
                    + t**3 * p3[i]
                    for i in (0, 1)
                ]
                curve.append(pixel(point))
            lines.append(curve)
            current = p3
        elif command == "closePath":
            lines.append([pixel(current), pixel(start)])
            current = start
    require(
        all(
            17 - 1e-9 <= p[0] <= 162 + 1e-9 and 10 - 1e-9 <= p[1] <= 155 + 1e-9
            for line in lines
            for p in line
        ),
        "display_box_escape",
    )
    return lines, {
        "affine_bbox": [xmin, ymin, xmax, ymax],
        "display_scale": scale,
        "pixel_bbox": [17, 10, 162, 155],
    }


def jsonl(path, expected, total_budget):
    h = hashlib.sha256()
    rows = 0
    size = 0
    require(sha(path) == expected["compressed_sha256"], "compressed_input_changed")
    with gzip.open(path, "rb") as f:
        while True:
            line = f.readline(LIMITS["max_json_line_bytes"] + 1)
            if not line:
                break
            require(len(line) <= LIMITS["max_json_line_bytes"], "JSON_line_cap")
            size += len(line)
            total_budget[0] += len(line)
            require(
                size <= LIMITS["max_stream_uncompressed_bytes"]
                and total_budget[0] <= LIMITS["max_total_uncompressed_bytes"],
                "decompressed_input_cap",
            )
            h.update(line)
            rows += 1
            yield json.loads(line)
    require(
        rows == expected["records"]
        and size == expected["uncompressed_bytes"]
        and h.hexdigest() == expected["uncompressed_sha256"],
        "decompressed_stream_contract",
    )
    require(sha(path) == expected["compressed_sha256"], "compressed_input_changed")


def payload_insert(registry, signature, payload):
    require(
        type(signature) is str and re.fullmatch(r"[0-9a-f]{64}", signature) is not None,
        "signature_SHA_format",
    )
    validate_payload(payload)
    value = canonical(payload)
    require(digest(value) == signature, "signature_payload_mismatch")
    if signature in registry:
        require(
            canonical(registry[signature]) == value, "same_signature_different_payload"
        )
    else:
        registry[signature] = payload


def cell_order(registry, known):
    require(known.issubset(registry), "known_shape_missing")
    return sorted(set(registry) - known)


def collect(protocol, entries):
    known_data = json.loads(safe(protocol["known_outline_path"]).read_text())
    known_payloads = {}
    for row in known_data["records"]:
        payload = {k: row[k] for k in ("fontMatrix", "advance", "path")}
        payload_insert(known_payloads, row["signature"], payload)
    require(len(known_payloads) == 15, "known15_coverage")
    registry = {}
    owners = defaultdict(list)
    sources = defaultdict(list)
    scopes = []
    budget = [0]
    font_rows = outline_rows = 0
    ownership_count = 0
    seen_glyphs = set()
    for entry in entries:
        index = entry["catalog_index"]
        manifest = json.loads(safe(entry["stream_manifest_path"]).read_text())
        by_font = defaultdict(list)
        for rowindex, row in enumerate(
            jsonl(safe(entry["fonts_path"]), manifest["fonts.jsonl.gz"], budget)
        ):
            font_rows += 1
            require(font_rows <= LIMITS["max_font_rows"], "font_row_cap")
            require(
                type(row["page0"]) is int
                and row["page0"] >= 0
                and type(row["resource"]) is str,
                "font_scope_identity",
            )
            for embedded_index, embedded in enumerate(row["embedded"]):
                scope = {
                    "scope_id": f"doc{index:03d}-fontrow{rowindex:05d}-embed{embedded_index:02d}",
                    "catalog_index": index,
                    "page0": row["page0"],
                    "resource": row["resource"],
                    "font_object": row["font_object"],
                    "font_sha256": embedded["sha256"],
                    "alias_mode_sha256": row["alias_mode_sha256"],
                    "Encoding_mode_sha256": digest(canonical(row["encoding"])),
                    "ToUnicode_mode_sha256": digest(canonical(row["ToUnicode_mode"])),
                    "ToUnicode_stream_sha256": row["ToUnicode_stream_sha256"],
                    "ToUnicode_object": row["ToUnicode_object"],
                    "Encoding_object": row["Encoding_object"],
                    "source_fonts_path": entry["fonts_path"],
                    "source_font_row0": rowindex,
                    "source_font_record_sha256": digest(canonical(row)),
                    "candidate_mode": embedded[
                        "candidate_Type1C_noToUnicode_Differences"
                    ],
                    "Differences_code_to_glyph": row["Differences_code_to_glyph"],
                }
                scopes.append(scope)
                by_font[embedded["sha256"]].append(scope)
        for rowindex, row in enumerate(
            jsonl(safe(entry["outlines_path"]), manifest["outlines.jsonl.gz"], budget)
        ):
            outline_rows += 1
            require(outline_rows <= LIMITS["max_outline_rows"], "outline_row_cap")
            if row["classification"] in (
                "notdef_not_semantic_template",
                "empty_glyph_not_template",
            ):
                continue
            require(
                row["classification"] in ("known_exact_shape", "unknown_exact_shape"),
                "outline_class_unknown",
            )
            signature = row["signature"]
            payload_insert(registry, signature, row["payload"])
            if signature in known_payloads:
                require(
                    canonical(registry[signature])
                    == canonical(known_payloads[signature]),
                    "known_signature_different_payload",
                )
            require(
                (row["classification"] == "known_exact_shape")
                == (signature in known_payloads),
                "known_classification_disagrees",
            )
            font = row["font_sha256"]
            glyph = row["glyph_name"]
            glyphkey = (index, font, glyph)
            require(glyphkey not in seen_glyphs, "duplicate_source_font_glyph_row")
            seen_glyphs.add(glyphkey)
            require(bool(by_font[font]), "outline_without_font_resource_scope")
            source = {
                "catalog_index": index,
                "source_outlines_path": entry["outlines_path"],
                "source_outline_row0": rowindex,
                "font_sha256": font,
                "glyph_name": glyph,
            }
            sources[signature].append(source)
            for scope in by_font[font]:
                ownership_count += 1
                require(
                    ownership_count <= LIMITS["max_ownership_occurrences"],
                    "ownership_occurrence_cap",
                )
                owners[signature].append(
                    {
                        **source,
                        "page0": scope["page0"],
                        "resource": scope["resource"],
                        "scope_id": scope["scope_id"],
                        "alias_mode_sha256": scope["alias_mode_sha256"],
                        "Encoding_codes_declaring_glyph": [
                            code
                            for code, name in scope["Differences_code_to_glyph"].items()
                            if name.lstrip("/") == glyph
                        ],
                    }
                )
    require(font_rows == 4855 and outline_rows == 28393, "frozen_corpus_row_coverage")
    order = cell_order(registry, set(known_payloads))
    require(len(registry) == 150 and len(order) == 135, "all150_minus_known15_not135")
    provenance = []
    for signature in order:
        occurrences = sorted(
            owners[signature],
            key=lambda r: (
                r["catalog_index"],
                r["page0"],
                r["resource"],
                r["glyph_name"],
                r["font_sha256"],
                r["scope_id"],
            ),
        )
        require(bool(occurrences), "shape_without_provenance")
        provenance.append(
            {
                "signature": signature,
                "payload": registry[signature],
                "source_outline_rows": sources[signature],
                "font_resource_ownership_occurrences": occurrences,
                "representative": occurrences[0],
            }
        )
    return (
        order,
        provenance,
        scopes,
        {
            "font_rows": font_rows,
            "outline_rows": outline_rows,
            "all_signatures": 150,
            "excluded_known_signatures": 15,
            "anonymous_unknown_cells": 135,
            "expanded_ownership_occurrences_all_shapes": ownership_count,
            "decompressed_input_bytes": budget[0],
            "documents": 70,
        },
    )


def render_sheets(order, provenance, out):
    require(
        len(order) == LIMITS["unknown_signatures"] and order == sorted(set(order)),
        "cell_order_or_coverage",
    )
    payloads = {row["signature"]: row["payload"] for row in provenance}
    require(set(order) == set(payloads), "contact_payload_coverage")
    cells = []
    sheets = []
    for sheet0 in range(9):
        image = Image.new("RGB", (900, 570), "white")
        try:
            draw = ImageDraw.Draw(image)
            for local in range(15):
                ordinal = sheet0 * 15 + local + 1
                signature = order[ordinal - 1]
                col, row = local % 5, local // 5
                ox, oy = col * 180, row * 190
                lines, display = display_lines(payloads[signature])
                for line in lines:
                    draw.line(
                        [(ox + x, oy + y) for x, y in line], fill="black", width=1
                    )
                cell = f"cell{ordinal:03d}"
                draw.text((ox + 5, oy + 173), cell, fill="black")
                cells.append(
                    {
                        "cell_id": cell,
                        "signature": signature,
                        "sheet1": sheet0 + 1,
                        "row0": row,
                        "column0": col,
                        "display": display,
                    }
                )
            name = f"contact-{sheet0 + 1:02d}.png"
            with (out / name).open("xb") as f:
                image.save(f, format="PNG")
                f.flush()
                os.fsync(f.fileno())
            syncdir(out)
            sheets.append(
                {
                    "path": name,
                    "sha256": sha(out / name),
                    "dimensions": list(image.size),
                    "cells": 15,
                }
            )
        finally:
            image.close()
    require(len(cells) == 135 and len(sheets) == 9, "render_coverage")
    return cells, sheets


def run(protocol_path, out):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    initial_sha = sha(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    entries = verify(protocol, protocol_path, initial_sha)
    require(not out.exists(), "new_exclusive_output_required")
    out.mkdir(parents=True)
    save(
        out / "verification-before-payload-read.json",
        {
            "status": "PASS_FROZEN70_RAW_AND70_STREAM_INPUTS_AND703_PRIMARY_OUTPUTS_BEFORE_PARSE",
            "protocol_sha256": initial_sha,
            "fixed_limits": LIMITS,
            "PDF_engine_calls": 0,
        },
    )
    order, provenance, scopes, counts = collect(protocol, entries)
    verify(protocol, protocol_path, initial_sha)
    cells, sheets = render_sheets(order, provenance, out)
    save(out / "cells.json", cells)
    save(
        out / "provenance.json",
        {
            "scope": "Font-resource glyph ownership, not actual character-use count, payout use or semantic meaning",
            "shapes": provenance,
        },
    )
    save(out / "font-scopes.json", scopes)
    verify(protocol, protocol_path, initial_sha)
    require(
        all(sha(out / s["path"]) == s["sha256"] for s in sheets), "saved_sheet_changed"
    )
    summary = {
        "status": "ANONYMOUS135_CONTACT_READY_FOR_TWO_INDEPENDENT_READERS",
        "counts": counts,
        "sheets": sheets,
        "input_order_used_for_cell_order": False,
        "cell_order": "signatureSHA_lexicographic",
        "image_labels": "cell ID only",
        "glyph_meanings_assigned": 0,
        "payout_pairs_generated": 0,
        "teacher_reads": 0,
        "new_labels_released": 0,
        "ML_fits": 0,
        "ROI_scores": 0,
        "PDF_engine_calls": 0,
        "PDF_authoring": 0,
        "HTTP_calls": 0,
        "DB_calls": 0,
        "all_frozen_inputs_before_after_equal": True,
        "protocol_sha256": initial_sha,
        "can_adopt": False,
        "not_a_font_code_bridge_or_payout_support_certificate": True,
    }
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
            and not (args.out / "global-failure.json").exists()
        ):
            save(
                args.out / "global-failure.json",
                {
                    "status": "GLOBAL_STOP_NO_RETRY",
                    "exception_type": type(exc).__name__,
                    "partial_contact_is_not_complete135": True,
                    "retry_authorized": False,
                },
            )
        raise
    print(
        json.dumps(
            {
                "status": result["status"],
                "cells": 135,
                "sheets": 9,
                "glyph_meanings_assigned": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
