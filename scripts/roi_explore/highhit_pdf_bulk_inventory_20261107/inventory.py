"""Sealed-corpus PDF inventory. No payout decoding, teachers, training or rendering."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import ctypes
from datetime import date
import gzip
import hashlib
from importlib import import_module
from importlib.metadata import version
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import re
import sys

from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen
from pypdf import PdfReader
from pypdf.generic import ByteStringObject, ContentStream, TextStringObject
import pypdfium2 as pdfium
import pypdfium2.raw as raw

ROOT = Path(__file__).resolve().parents[3]
LIMITS = {
    "documents": 70,
    "pages_per_document": 64,
    "font_resources_per_page": 512,
    "font_bytes": 33554432,
    "candidate_glyphs_per_font": 4096,
    "path_commands_per_glyph": 20000,
    "operations_per_page": 500000,
    "characters_per_page": 250000,
    "uncompressed_jsonl_bytes_per_document": 536870912,
}
VENUES = {
    "福島": "03",
    "新潟": "04",
    "東京": "05",
    "中山": "06",
    "中京": "07",
    "京都": "08",
}
HEADER = re.compile(
    r"(?P<month>\d{1,2})月(?P<day>\d{1,2})日.*?[（(](?P<year>20\d{2})年(?P<kai>\d{1,2})(?P<venue>福島|新潟|東京|中山|中京|京都)[）)].*?第(?P<nichime>\d{1,2})日第(?P<race>\d{1,2})競走"
)
PILOT_SHA = "c932eda63ab5dc32cd2edf642658505c1e0e35050fd6d248607dad53bf86b1ef"
ALLOWED = (
    "artifacts/highhit-place-pdf-acquisition-20261107/",
    "artifacts/highhit-place-pdf-pilot-20261107/",
    "artifacts/highhit-pdf-glyph-20261107/",
    "artifacts/highhit-pdf-bulk-inventory-20261107/",
    "scripts/roi_explore/highhit_pdf_bulk_inventory_20261107/",
    "docs/plan/highhit-pdf-bulk-inventory-20261107.md",
)


class Held(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Held(reason)


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def syncdir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    syncdir(path.parent)


class JsonLines:
    def __init__(self, path, budget):
        self.file = path.open("xb")
        self.gz = gzip.GzipFile(fileobj=self.file, mode="wb", mtime=0)
        self.budget = budget
        self.rows = 0
        self.content_hash = hashlib.sha256()
        self.content_bytes = 0

    def add(self, value):
        data = canonical(value) + b"\n"
        require(
            self.budget[0] + len(data)
            <= LIMITS["uncompressed_jsonl_bytes_per_document"],
            "document_output_limit",
        )
        self.gz.write(data)
        self.content_hash.update(data)
        self.content_bytes += len(data)
        self.budget[0] += len(data)
        self.rows += 1

    def close(self):
        self.gz.close()
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()


@contextmanager
def streams(directory):
    budget = [0]
    names = (
        "fonts",
        "outlines",
        "operations",
        "characters",
        "pages",
        "font-parity",
        "unsupported",
    )
    result = {
        name: JsonLines(directory / (name + ".jsonl.gz"), budget) for name in names
    }
    try:
        yield result
    finally:
        for writer in result.values():
            writer.close()
        syncdir(directory)


def runtime():
    return {
        "python": platform.python_version(),
        "package_versions": {
            name: version(name)
            for name in ("fonttools", "pypdf", "pypdfium2", "Pillow")
        },
    }


def loaded_runtime_paths():
    names = (
        "fontTools.cffLib",
        "fontTools.pens.recordingPen",
        "pypdf",
        "pypdf.generic",
        "pypdfium2",
        "pypdfium2.raw",
        "pypdfium2_raw.bindings",
    )
    paths = {str(Path(sys.executable).resolve())}
    for name in names:
        paths.add(str(Path(import_module(name).__file__).resolve()))
    native = import_module("pypdfium2_raw.bindings")._libs["pdfium"]._name
    paths.add(str(Path(native).resolve()))
    return sorted(paths)


def safe_path(root, name):
    require(
        type(name) is str and not Path(name).is_absolute() and name.startswith(ALLOWED),
        "forbidden_input_path",
    )
    path = root / name
    require(
        path.resolve().is_relative_to(root.resolve())
        and path.is_file()
        and not path.is_symlink(),
        "missing_or_escaped_input",
    )
    return path


def verify_inputs(protocol, root=ROOT):
    require(protocol.get("limits") == LIMITS, "limits_not_fixed")
    expected_runtime = protocol.get("runtime", {})
    require(
        set(expected_runtime) == {"python", "package_versions", "runtime_files_sha256"},
        "runtime_schema",
    )
    require(
        {k: expected_runtime[k] for k in ("python", "package_versions")} == runtime(),
        "runtime_changed",
    )
    for name, value in expected_runtime["runtime_files_sha256"].items():
        require(Path(name).is_absolute() and Path(name).is_file(), "runtime_file_path")
        require(sha(name) == value, "runtime_file_changed")
    require(bool(expected_runtime["runtime_files_sha256"]), "empty_runtime_files")
    require(
        all(
            name in expected_runtime["runtime_files_sha256"]
            for name in loaded_runtime_paths()
        ),
        "loaded_runtime_origin_not_bound",
    )
    bindings = protocol.get("inputs_and_source_sha256")
    require(type(bindings) is dict, "missing_bindings")
    for name, value in bindings.items():
        require(
            type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            "invalid_input_sha",
        )
        require(sha(safe_path(root, name)) == value, "frozen_input_changed")
    required = [
        protocol[k]
        for k in (
            "seal_audit_path",
            "manifest_path",
            "catalog_path",
            "known_outline_path",
        )
    ]
    required += [
        str(Path(__file__).relative_to(ROOT)),
        str(Path(__file__).with_name("test_inventory.py").relative_to(ROOT)),
        "docs/plan/highhit-pdf-bulk-inventory-20261107.md",
    ]
    require(all(name in bindings for name in required), "missing_required_binding")
    require(
        bindings[str(Path(__file__).relative_to(ROOT))] == sha(Path(__file__)),
        "executing_source_changed",
    )
    require(
        str(Path(sys.executable).resolve()) in expected_runtime["runtime_files_sha256"],
        "executable_runtime_binding_missing",
    )
    audit = json.loads(safe_path(root, protocol["seal_audit_path"]).read_text())
    manifest = json.loads(safe_path(root, protocol["manifest_path"]).read_text())
    catalog = json.loads(safe_path(root, protocol["catalog_path"]).read_text())["links"]
    verify_manifest(manifest, catalog, audit, bindings, root)
    outline = json.loads(safe_path(root, protocol["known_outline_path"]).read_text())
    known_shapes = {r["signature"] for r in outline["records"]}
    known_fonts = {r["font_sha256"] for r in outline["records"]}
    require(
        len(known_shapes) == 15 and len(known_fonts) == 12,
        "pilot_shape_metadata_changed",
    )
    return manifest, catalog, known_shapes, known_fonts


def verify_manifest(manifest, catalog, audit, bindings, root):
    require(
        audit.get("status") == "PASS_RAW_ONLY_ACQUISITION_SEAL"
        and audit.get("all_frozen_input_hashes_before_after_unchanged") is True,
        "seal_not_pass",
    )
    require(
        len(manifest) == len(catalog) == 70 and audit.get("raw_manifest") == manifest,
        "manifest_seal_coverage",
    )
    require(
        [r.get("catalog_index") for r in manifest] == list(range(70)), "manifest_index"
    )
    require(
        len({r["href"] for r in manifest})
        == len({r["raw_path"] for r in manifest})
        == len({r["file"]["sha256"] for r in manifest})
        == 70,
        "manifest_duplicates",
    )
    for index, record in enumerate(manifest):
        path = safe_path(root, record["raw_path"])
        require(
            record["href"] == catalog[index]["candidate_pdf_url"],
            "catalog_href_mismatch",
        )
        require(
            bindings.get(record["raw_path"]) == record["file"]["sha256"],
            "raw_missing_binding",
        )
        require(
            path.stat().st_size == record["file"]["size_bytes"]
            and sha(path) == record["file"]["sha256"],
            "raw_sha_or_size_changed",
        )
    require(manifest[49]["file"]["sha256"] == PILOT_SHA, "pilot_changed")


def glyph_payload(matrix, advance, commands):
    require(len(matrix) == 6 and bool(commands), "empty_glyph_or_matrix")
    require(len(commands) <= LIMITS["path_commands_per_glyph"], "glyph_path_limit")
    payload = {
        "fontMatrix": [float(v) for v in matrix],
        "advance": float(advance),
        "path": [],
    }
    opened = False
    arities = {"moveTo": 1, "lineTo": 1, "curveTo": 3, "closePath": 0}
    for command, args in commands:
        require(
            command in arities and len(args) == arities[command],
            "unsupported_glyph_command",
        )
        if command == "moveTo":
            require(not opened, "unclosed_glyph_contour")
            opened = True
        else:
            require(opened, "glyph_command_without_move")
        if command == "closePath":
            opened = False
        payload["path"].append([command, [[float(x), float(y)] for x, y in args]])
    require(not opened, "unclosed_glyph_contour")
    values = (
        payload["fontMatrix"]
        + [payload["advance"]]
        + [v for _, args in payload["path"] for point in args for v in point]
    )
    require(all(math.isfinite(v) for v in values), "nonfinite_glyph")
    return payload


def encoding_value(obj, depth=0):
    require(depth <= 8, "encoding_depth_limit")
    if hasattr(obj, "get_object"):
        obj = obj.get_object()
    if isinstance(obj, dict):
        value = {str(k): encoding_value(v, depth + 1) for k, v in obj.items()}
        if hasattr(obj, "get_data"):
            return {"stream_dict": value, "stream_sha256": digest(obj.get_data())}
        return value
    if isinstance(obj, (list, tuple)):
        return [encoding_value(v, depth + 1) for v in obj]
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    return str(obj)


def font_resource(
    reference,
    page0,
    resource,
    sinks,
    known_shapes,
    known_fonts,
    seen_outlines,
    alias_modes,
):
    font = reference.get_object()
    encoding = font.get("/Encoding")
    enc = encoding_value(encoding)
    output = {
        "page0": page0,
        "resource": resource,
        "font_object": getattr(reference, "idnum", None),
        "subtype": str(font.get("/Subtype")),
        "basefont": str(font.get("/BaseFont")),
        "encoding": enc,
        "ToUnicode_present": "/ToUnicode" in font,
        "embedded": [],
    }
    uni = font.get("/ToUnicode")
    output["ToUnicode_stream_sha256"] = (
        digest(uni.get_object().get_data())
        if uni is not None and hasattr(uni.get_object(), "get_data")
        else None
    )
    output["ToUnicode_object"] = getattr(uni, "idnum", None)
    output["ToUnicode_mode"] = encoding_value(uni)
    output["Encoding_object"] = getattr(encoding, "idnum", None)
    mode_digest = digest(
        canonical(
            {
                "Encoding": enc,
                "ToUnicode_present": output["ToUnicode_present"],
                "ToUnicode_stream_sha256": output["ToUnicode_stream_sha256"],
                "ToUnicode_mode": output["ToUnicode_mode"],
            }
        )
    )
    output["alias_mode_sha256"] = mode_digest
    differences = enc.get("/Differences") if isinstance(enc, dict) else None
    diffmap = {}
    if isinstance(differences, list):
        code = None
        for item in differences:
            if type(item) is int:
                if not 0 <= item <= 255:
                    sinks["unsupported"].add(
                        {
                            "stage": "Encoding",
                            "page0": page0,
                            "resource": resource,
                            "reason": "Differences_code_out_of_byte_range",
                        }
                    )
                    code = None
                else:
                    code = item
            elif isinstance(item, str) and code is not None and 0 <= code <= 255:
                if str(code) in diffmap:
                    sinks["unsupported"].add(
                        {
                            "stage": "Encoding",
                            "page0": page0,
                            "resource": resource,
                            "reason": "duplicate_Differences_code",
                            "code": code,
                        }
                    )
                else:
                    diffmap[str(code)] = item
                code += 1
            else:
                sinks["unsupported"].add(
                    {
                        "stage": "Encoding",
                        "page0": page0,
                        "resource": resource,
                        "reason": "unsupported_Differences_sequence",
                    }
                )
    output["Differences_code_to_glyph"] = diffmap
    descendants = font.get("/DescendantFonts", [])
    descendants = (
        descendants.get_object() if hasattr(descendants, "get_object") else descendants
    )
    leaves = [font] + [x.get_object() for x in descendants]
    for leaf_index, leaf in enumerate(leaves):
        descriptor = leaf.get("/FontDescriptor")
        if descriptor is None:
            continue
        descriptor = descriptor.get_object()
        for key in ("/FontFile", "/FontFile2", "/FontFile3"):
            if key not in descriptor:
                continue
            stream = descriptor[key].get_object()
            data = stream.get_data()
            require(len(data) <= LIMITS["font_bytes"], "font_byte_limit")
            value = {
                "leaf_index": leaf_index,
                "stream_kind": key,
                "stream_subtype": str(stream.get("/Subtype")),
                "sha256": digest(data),
                "size_bytes": len(data),
            }
            candidate = (
                key == "/FontFile3"
                and stream.get("/Subtype") == "/Type1C"
                and font.get("/Subtype") == "/Type1"
                and not output["ToUnicode_present"]
                and isinstance(enc, dict)
                and "/Differences" in enc
            )
            value.update(
                candidate_Type1C_noToUnicode_Differences=candidate,
                pilot_font_bytes_exact=value["sha256"] in known_fonts,
            )
            previous_modes = alias_modes.setdefault(value["sha256"], set())
            previous_modes.add(mode_digest)
            value["alias_mode_ambiguous_observed"] = len(previous_modes) > 1
            if len(previous_modes) > 1:
                sinks["unsupported"].add(
                    {
                        "stage": "font_alias",
                        "page0": page0,
                        "resource": resource,
                        "font_sha256": value["sha256"],
                        "reason": "same_font_bytes_different_Encoding_or_ToUnicode_mode",
                        "mode_sha256": sorted(previous_modes),
                    }
                )
            output["embedded"].append(value)
            if not candidate:
                continue
            if value["sha256"] in seen_outlines:
                names = seen_outlines[value["sha256"]]
                if names is None:
                    sinks["unsupported"].add(
                        {
                            "stage": "CFF",
                            "page0": page0,
                            "resource": resource,
                            "font_sha256": value["sha256"],
                            "reason": "prior_CFF_failure_not_retried",
                        }
                    )
                else:
                    for code, name in diffmap.items():
                        if name.lstrip("/") not in names:
                            sinks["unsupported"].add(
                                {
                                    "stage": "Encoding",
                                    "page0": page0,
                                    "resource": resource,
                                    "font_sha256": value["sha256"],
                                    "code": code,
                                    "glyph_name": name,
                                    "reason": "Differences_glyph_not_in_CFF",
                                }
                            )
                continue
            seen_outlines[value["sha256"]] = None
            try:
                cff = CFFFontSet()
                cff.decompile(BytesIO(data), None)
                require(len(cff.fontNames) == 1, "multiple_CFF_faces")
                top = cff[0]
                seen_outlines[value["sha256"]] = set(top.CharStrings.charStrings)
                for code, name in diffmap.items():
                    if name.lstrip("/") not in top.CharStrings.charStrings:
                        sinks["unsupported"].add(
                            {
                                "stage": "Encoding",
                                "page0": page0,
                                "resource": resource,
                                "font_sha256": value["sha256"],
                                "code": code,
                                "glyph_name": name,
                                "reason": "Differences_glyph_not_in_CFF",
                            }
                        )
                require(
                    len(top.CharStrings.charStrings)
                    <= LIMITS["candidate_glyphs_per_font"],
                    "glyph_count_limit",
                )
                for name in top.CharStrings.charStrings:
                    row = {"font_sha256": value["sha256"], "glyph_name": name}
                    if name == ".notdef":
                        row.update(classification="notdef_not_semantic_template")
                    else:
                        pen = RecordingPen()
                        char = top.CharStrings[name]
                        char.draw(pen)
                        if not pen.value:
                            row.update(classification="empty_glyph_not_template")
                        else:
                            payload = glyph_payload(
                                top.FontMatrix, char.width, pen.value
                            )
                            signature = digest(canonical(payload))
                            row.update(
                                classification="known_exact_shape"
                                if signature in known_shapes
                                else "unknown_exact_shape",
                                signature=signature,
                                payload=payload,
                            )
                            if signature not in known_shapes:
                                sinks["unsupported"].add(
                                    {
                                        "stage": "glyph",
                                        "font_sha256": value["sha256"],
                                        "glyph_name": name,
                                        "signature": signature,
                                        "reason": "unknown_exact_glyph_no_semantic_assignment",
                                    }
                                )
                    sinks["outlines"].add(row)
            except OSError:
                raise
            except Exception as exc:
                sinks["unsupported"].add(
                    {
                        "stage": "CFF",
                        "page0": page0,
                        "resource": resource,
                        "font_sha256": value["sha256"],
                        "reason": str(exc)
                        if isinstance(exc, Held)
                        else "CFF_decode_exception",
                        "exception_type": type(exc).__name__,
                    }
                )
    if not output["embedded"]:
        output["classification"] = "nonembedded_or_unavailable"
    elif output["subtype"] == "/Type0":
        output["classification"] = "CID_or_composite_not_rawbyte_mode"
    elif any(x["candidate_Type1C_noToUnicode_Differences"] for x in output["embedded"]):
        output["classification"] = "candidate_exact_outline_inventory"
    else:
        output["classification"] = "other_font_mode_not_rawbyte_parity"
    sinks["fonts"].add(output)
    return output


def original_bytes(value):
    if isinstance(value, (bytes, ByteStringObject)):
        return bytes(value)
    if isinstance(value, TextStringObject):
        return value.original_bytes
    raise Held("unpreserved_text_operand")


def operation_inventory(operations, resources, page0, xobjects):
    font = None
    stack = []
    rows = []
    issues = []
    for index, (operands, operator) in enumerate(operations):
        require(index < LIMITS["operations_per_page"], "page_operation_limit")
        op = operator.decode("ascii", errors="backslashreplace")
        if operator == b"q":
            stack.append(font)
            rows.append(
                {
                    "page0": page0,
                    "operation_index": index,
                    "operator": "q",
                    "font_before_after": font,
                    "stack_depth_after": len(stack),
                }
            )
        elif operator == b"Q":
            if stack:
                font = stack.pop()
            else:
                issues.append(
                    {
                        "operation_index": index,
                        "reason": "unbalanced_graphics_font_stack",
                    }
                )
            rows.append(
                {
                    "page0": page0,
                    "operation_index": index,
                    "operator": "Q",
                    "font_after": font,
                    "stack_depth_after": len(stack),
                }
            )
        elif operator == b"Tf":
            if len(operands) == 2:
                font = str(operands[0])
                rows.append(
                    {
                        "page0": page0,
                        "operation_index": index,
                        "operator": "Tf",
                        "selected_font_resource": font,
                        "font_size": float(operands[1]),
                    }
                )
            else:
                issues.append({"operation_index": index, "reason": "invalid_Tf_arity"})
        elif operator in (b"Tj", b"TJ", b"'", b'"'):
            row = {
                "page0": page0,
                "operation_index": index,
                "operator": op,
                "font_resource": font,
                "resource_resolved": font in resources,
                "chunks": [],
            }
            if operator in (b"'", b'"'):
                issues.append(
                    {
                        "operation_index": index,
                        "reason": "unsupported_quote_text_operator",
                        "operator": op,
                    }
                )
            if font not in resources:
                issues.append(
                    {"operation_index": index, "reason": "unresolved_font_resource"}
                )
            expected = 3 if operator == b'"' else 1
            if len(operands) != expected:
                issues.append(
                    {"operation_index": index, "reason": "invalid_textshow_arity"}
                )
            else:
                chunks = operands[0] if operator == b"TJ" else [operands[-1]]
                row["prefix_numeric_operands"] = (
                    [float(v) for v in operands[:-1]] if operator == b'"' else []
                )
                for chunk_index, chunk in enumerate(chunks):
                    if isinstance(chunk, (int, float)):
                        row["chunks"].append(
                            {
                                "chunk_index": chunk_index,
                                "numeric_spacing": float(chunk),
                            }
                        )
                    else:
                        try:
                            data = original_bytes(chunk)
                            row["chunks"].append(
                                {
                                    "chunk_index": chunk_index,
                                    "raw_hex": data.hex(),
                                    "raw_byte_length": len(data),
                                }
                            )
                        except Held:
                            issues.append(
                                {
                                    "operation_index": index,
                                    "reason": "unpreserved_text_operand",
                                }
                            )
            rows.append(row)
        elif operator == b"Do":
            name = str(operands[0]) if len(operands) == 1 else None
            kind = xobjects.get(name)
            rows.append(
                {
                    "page0": page0,
                    "operation_index": index,
                    "operator": "Do",
                    "resource": name,
                    "xobject_subtype": kind,
                }
            )
            if kind != "/Image":
                issues.append(
                    {
                        "operation_index": index,
                        "reason": "Form_or_unresolved_XObject_not_traversed",
                        "xobject_subtype": kind,
                    }
                )
    if stack:
        issues.append({"reason": "unclosed_graphics_font_stack"})
    return rows, issues


def grouped_lines(records, tolerance):
    groups = []
    for row in sorted(records, key=lambda r: (-r["y"], r["x"], r["index"])):
        if not groups or groups[-1]["top"] - row["y"] > tolerance:
            groups.append({"top": row["y"], "rows": []})
        groups[-1]["rows"].append(row)
    return [
        {
            "baseline": group["top"],
            "span": group["top"] - min(r["y"] for r in group["rows"]),
            "indices": [
                r["index"]
                for r in sorted(group["rows"], key=lambda r: (r["x"], r["index"]))
            ],
            "text": "".join(
                r["token"]
                for r in sorted(group["rows"], key=lambda r: (r["x"], r["index"]))
            ),
        }
        for group in groups
    ]


def header_observation(text, catalog):
    match = HEADER.search(re.sub(r"\s+", "", text))
    if not match:
        return None
    values = match.groupdict()
    result = {k: int(v) if k != "venue" else v for k, v in values.items()}
    try:
        observed = date(result["year"], result["month"], result["day"]).isoformat()
    except ValueError:
        return {"status": "invalid_calendar_header", "observed": result}
    expected = {
        "venue": catalog["venue_japanese"],
        "kai": catalog["kai"],
        "nichime": catalog["nichime"],
    }
    matches = (
        all(result[k] == v for k, v in expected.items())
        and observed == catalog["date_from_local_race_metadata"]
        and 1 <= result["race"] <= 12
    )
    return {
        "status": "matches_saved_catalog_metadata"
        if matches
        else "header_catalog_mismatch",
        "observed": result,
        "observed_date": observed,
        "explicit_venue_code": VENUES[result["venue"]],
        "race_id_constructed": False,
    }


def font_bytes(font):
    size = ctypes.c_ulong()
    if (
        not raw.FPDFFont_GetFontData(font, None, 0, ctypes.byref(size))
        or not size.value
    ):
        return None
    require(size.value <= LIMITS["font_bytes"], "PDFium_font_byte_limit")
    buf = (ctypes.c_ubyte * size.value)()
    written = ctypes.c_ulong()
    require(
        raw.FPDFFont_GetFontData(font, buf, size.value, ctypes.byref(written))
        and written.value == size.value,
        "PDFium_font_data_failed",
    )
    return bytes(buf)


def matrix(obj):
    value = raw.FS_MATRIX()
    require(
        raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(value)), "object_matrix_missing"
    )
    return [float(getattr(value, key)) for key in ("a", "b", "c", "d", "e", "f")]


def path_inventory(page):
    result = []
    issues = []
    kinds = {
        raw.FPDF_SEGMENT_MOVETO: "move",
        raw.FPDF_SEGMENT_LINETO: "line",
        raw.FPDF_SEGMENT_BEZIERTO: "bezier",
    }
    for index in range(raw.FPDFPage_CountObjects(page.raw)):
        obj = raw.FPDFPage_GetObject(page.raw, index)
        kind = raw.FPDFPageObj_GetType(obj)
        if kind == raw.FPDF_PAGEOBJ_FORM:
            issues.append(
                {"object_index": index, "reason": "PDFium_Form_not_traversed"}
            )
        if kind != raw.FPDF_PAGEOBJ_PATH:
            continue
        m = matrix(obj)
        a, b, c, d, e, f = m
        current = start = None
        segments = []
        lines = []
        for j in range(raw.FPDFPath_CountSegments(obj)):
            item = raw.FPDFPath_GetPathSegment(obj, j)
            x, y = ctypes.c_float(), ctypes.c_float()
            require(
                raw.FPDFPathSegment_GetPoint(item, ctypes.byref(x), ctypes.byref(y)),
                "vector_point_missing",
            )
            segment_kind = kinds.get(raw.FPDFPathSegment_GetType(item), "unknown")
            pt = [a * x.value + c * y.value + e, b * x.value + d * y.value + f]
            closed = bool(raw.FPDFPathSegment_GetClose(item))
            segments.append(
                {
                    "segment_index": j,
                    "kind": segment_kind,
                    "local_point": [x.value, y.value],
                    "transformed_point": pt,
                    "closed": closed,
                }
            )
            if segment_kind == "move":
                current = start = pt
            elif segment_kind == "line":
                if current is not None:
                    lines.append(
                        {
                            "start": current,
                            "end": pt,
                            "closure": False,
                            "horizontal_001pt": abs(current[1] - pt[1]) <= 0.01,
                        }
                    )
                current = pt
            elif segment_kind == "bezier":
                current = pt
            else:
                issues.append(
                    {"object_index": index, "reason": "unknown_vector_segment"}
                )
            if closed and current is not None and start is not None:
                lines.append(
                    {
                        "start": current,
                        "end": start,
                        "closure": True,
                        "horizontal_001pt": abs(current[1] - start[1]) <= 0.01,
                    }
                )
                current = start
        result.append(
            {
                "object_index": index,
                "object_matrix": m,
                "segments": segments,
                "line_segments": lines,
            }
        )
    return result, issues


def known_rawbyte_mode(resources, font_sha):
    scopes = [
        x
        for resource in resources.values()
        for x in resource["embedded"]
        if x["sha256"] == font_sha
    ]
    return (
        bool(scopes)
        and any(x["pilot_font_bytes_exact"] for x in scopes)
        and not any(x["alias_mode_ambiguous_observed"] for x in scopes)
    )


def pdfium_page(page, page0, sinks, resources, raw_rows, catalog):
    text = page.get_textpage()
    chars = []
    fonts = {}
    counts = Counter()
    candidate_codes = defaultdict(list)
    candidate_raw = defaultdict(list)
    candidate_sha = {
        x["sha256"]
        for r in resources.values()
        for x in r["embedded"]
        if x["candidate_Type1C_noToUnicode_Differences"]
    }
    embedded_sha = {x["sha256"] for r in resources.values() for x in r["embedded"]}
    try:
        count = raw.FPDFText_CountChars(text.raw)
        require(0 <= count <= LIMITS["characters_per_page"], "page_character_limit")
        for index in range(count):
            unicode = int(raw.FPDFText_GetUnicode(text.raw, index))
            generated = int(raw.FPDFText_IsGenerated(text.raw, index))
            obj = raw.FPDFText_GetTextObject(text.raw, index)
            digest_font = None
            font_id = None
            if obj:
                font = raw.FPDFTextObj_GetFont(obj)
                if font:
                    address = ctypes.cast(font, ctypes.c_void_p).value
                    if address not in fonts:
                        data = font_bytes(font)
                        fonts[address] = {
                            "font_id": len(fonts),
                            "sha256": digest(data) if data is not None else None,
                            "bytes": len(data) if data is not None else None,
                        }
                    digest_font = fonts[address]["sha256"]
                    font_id = fonts[address]["font_id"]
            x, y = ctypes.c_double(), ctypes.c_double()
            require(
                raw.FPDFText_GetCharOrigin(
                    text.raw, index, ctypes.byref(x), ctypes.byref(y)
                ),
                "character_origin_missing",
            )
            token = (
                chr(unicode)
                if 32 <= unicode <= 0x10FFFF and not 0xD800 <= unicode <= 0xDFFF
                else f"[u{unicode:04x}]"
            )
            row = {
                "page0": page0,
                "index": index,
                "unicode": unicode,
                "generated_flag": generated,
                "font_id_within_page": font_id,
                "font_sha256": digest_font,
                "text_object_matrix": matrix(obj) if obj else None,
                "text_object_handle_within_page": ctypes.cast(
                    obj, ctypes.c_void_p
                ).value
                if obj
                else None,
                "x": x.value,
                "y": y.value,
                "token": token,
            }
            sinks["characters"].add(row)
            chars.append(row)
            counts[font_id] += 1
            if digest_font in candidate_sha and generated == 0:
                candidate_codes[digest_font].append(unicode)
            if generated not in (0, 1):
                sinks["unsupported"].add(
                    {
                        "stage": "PDFium_char",
                        "page0": page0,
                        "index": index,
                        "reason": "unknown_generated_status",
                    }
                )
        for record in raw_rows:
            if (
                "font_resource" not in record
                or record["font_resource"] not in resources
            ):
                continue
            res = resources[record["font_resource"]]
            for item in res["embedded"]:
                if item["sha256"] in candidate_sha:
                    for chunk in record["chunks"]:
                        if "raw_hex" in chunk:
                            candidate_raw[item["sha256"]].extend(
                                bytes.fromhex(chunk["raw_hex"])
                            )
        parity = []
        for value in fonts.values():
            classification = (
                "embedded_candidate_exact_bytes"
                if value["sha256"] in candidate_sha
                else "embedded_other_mode_exact_bytes"
                if value["sha256"] in embedded_sha
                else "font_data_unavailable"
                if value["sha256"] is None
                else "nonembedded_or_transformed_unmatched_font_bytes"
            )
            row = {
                "page0": page0,
                **value,
                "classification": classification,
                "character_uses": counts[value["font_id"]],
            }
            sinks["font-parity"].add(row)
            parity.append(row)
        for font_sha in sorted(candidate_sha):
            left, right = candidate_raw[font_sha], candidate_codes[font_sha]
            sinks["font-parity"].add(
                {
                    "page0": page0,
                    "font_sha256": font_sha,
                    "comparison": "candidate_noToUnicode_rawbytes_vs_PDFium_unicode",
                    "raw_count": len(left),
                    "PDFium_count": len(right),
                    "exact_sequence_observed": left == right,
                    "known_pilot_mode": known_rawbyte_mode(resources, font_sha),
                    "applicable_nonempty": bool(left or right)
                    and known_rawbyte_mode(resources, font_sha),
                }
            )
            if left != right:
                sinks["unsupported"].add(
                    {
                        "stage": "candidate_code_parity",
                        "page0": page0,
                        "font_sha256": font_sha,
                        "reason": "rawbyte_Unicode_sequence_mismatch",
                    }
                )
        columns = []
        for column in (0, 1):
            selected = [
                r
                for r in chars
                if r["generated_flag"] == 0
                and (r["x"] < page.get_width() / 2) == (column == 0)
            ]
            heads = []
            for line in grouped_lines(selected, 3.0):
                observed = header_observation(line["text"], catalog)
                if observed is not None:
                    heads.append({**line, **observed})
            body = grouped_lines(selected, 1.0)
            columns.append(
                {
                    "column": column,
                    "header_candidates": heads,
                    "body_line_geometry": [
                        {k: v for k, v in line.items() if k != "text"} for line in body
                    ],
                    "printed_headcounts": [
                        {"baseline": line["baseline"], "text": line["text"]}
                        for line in body
                        if re.fullmatch(
                            r"[（(]\d{1,2}頭[）)]", re.sub(r"\s+", "", line["text"])
                        )
                    ],
                    "payout_marker_line_count": sum(
                        "払戻金" in line["text"] for line in body
                    ),
                }
            )
        paths, issues = path_inventory(page)
        for issue in issues:
            sinks["unsupported"].add({"stage": "PDFium_path", "page0": page0, **issue})
        return {
            "page0": page0,
            "width": float(page.get_width()),
            "height": float(page.get_height()),
            "rotation": page.get_rotation(),
            "character_count": count,
            "font_count": len(fonts),
            "columns": columns,
            "paths": paths,
            "PDFium_Form_coverage_complete": not any(
                issue.get("reason") == "PDFium_Form_not_traversed" for issue in issues
            ),
        }, len(chars)
    finally:
        text.close()


def inventory_document(path, directory, catalog, known_shapes, known_fonts):
    result = {
        "parser_status": "NOT_OPENED",
        "font_status": "NOT_OBSERVED",
        "layout_status": "OBSERVATION_ONLY",
        "raw_code_status": "OBSERVATION_ONLY",
        "extract_ready": False,
        "payout_pairs_generated": 0,
        "labels_generated": 0,
        "renders": 0,
    }
    before = sha(path)
    try:
        with streams(directory) as sinks:
            reader = PdfReader(str(path))
            require(not reader.is_encrypted, "encrypted_document")
            require(
                0 < len(reader.pages) <= LIMITS["pages_per_document"],
                "page_count_limit",
            )
            result["pages"] = len(reader.pages)
            seen_outlines = {}
            alias_modes = {}
            total_chars = 0
            total_headers = 0
            page_resources = []
            for page0, pdfpage in enumerate(reader.pages):
                resources = pdfpage["/Resources"].get_object()
                fonts = (
                    resources.get("/Font", {}).get_object()
                    if hasattr(resources.get("/Font", {}), "get_object")
                    else resources.get("/Font", {})
                )
                require(
                    len(fonts) <= LIMITS["font_resources_per_page"],
                    "font_resource_limit",
                )
                mapped = {
                    str(name): font_resource(
                        ref,
                        page0,
                        str(name),
                        sinks,
                        known_shapes,
                        known_fonts,
                        seen_outlines,
                        alias_modes,
                    )
                    for name, ref in fonts.items()
                }
                page_resources.append(mapped)
            for mapped in page_resources:
                for resource in mapped.values():
                    for embedded in resource["embedded"]:
                        embedded["alias_mode_ambiguous_observed"] = (
                            len(alias_modes[embedded["sha256"]]) > 1
                        )
            for font_sha, modes in alias_modes.items():
                sinks["font-parity"].add(
                    {
                        "font_sha256": font_sha,
                        "scope": "whole_document_final_alias_modes",
                        "mode_sha256": sorted(modes),
                        "ambiguous": len(modes) > 1,
                    }
                )
            with pdfium.PdfDocument(str(path)) as document:
                require(
                    len(document) == len(reader.pages), "parser_page_count_mismatch"
                )
                for page0, pdfpage in enumerate(reader.pages):
                    resources = pdfpage["/Resources"].get_object()
                    mapped = page_resources[page0]
                    objects = resources.get("/XObject", {})
                    objects = (
                        objects.get_object()
                        if hasattr(objects, "get_object")
                        else objects
                    )
                    types = {
                        str(name): str(ref.get_object().get("/Subtype"))
                        for name, ref in objects.items()
                    }
                    operations = ContentStream(
                        pdfpage.get_contents(), reader
                    ).operations
                    rows, issues = operation_inventory(operations, mapped, page0, types)
                    usage = Counter(
                        row.get("font_resource")
                        for row in rows
                        if "font_resource" in row
                    )
                    for row in rows:
                        sinks["operations"].add(row)
                    for issue in issues:
                        sinks["unsupported"].add(
                            {"stage": "raw_operations", "page0": page0, **issue}
                        )
                    page = document[page0]
                    try:
                        observed, count = pdfium_page(
                            page, page0, sinks, mapped, rows, catalog
                        )
                    finally:
                        page.close()
                    raw_usage = defaultdict(Counter)
                    for raw_row in rows:
                        for chunk in raw_row.get("chunks", []):
                            if "raw_hex" in chunk:
                                raw_usage[raw_row["font_resource"]].update(
                                    bytes.fromhex(chunk["raw_hex"])
                                )
                    for name, counts in raw_usage.items():
                        if name in mapped and any(
                            x["candidate_Type1C_noToUnicode_Differences"]
                            for x in mapped[name]["embedded"]
                        ):
                            missing = [
                                code
                                for code in counts
                                if str(code)
                                not in mapped[name]["Differences_code_to_glyph"]
                            ]
                            if missing:
                                sinks["unsupported"].add(
                                    {
                                        "stage": "candidate_Encoding_usage",
                                        "page0": page0,
                                        "resource": name,
                                        "reason": "raw_code_not_explicit_in_Differences",
                                        "raw_codes": sorted(missing),
                                    }
                                )
                    observed.update(
                        pypdf_rotation=int(pdfpage.get("/Rotate", 0)),
                        MediaBox=[float(v) for v in pdfpage.mediabox],
                        CropBox=[float(v) for v in pdfpage.cropbox],
                        UserUnit=float(pdfpage.get("/UserUnit", 1)),
                        resource_font_uses=dict(usage),
                        resource_raw_byte_counts={
                            name: dict(counts) for name, counts in raw_usage.items()
                        },
                        xobjects=types,
                        actual_nested_Form_coverage_complete="/Form"
                        not in types.values()
                        and observed["PDFium_Form_coverage_complete"]
                        and not any(
                            issue.get("reason")
                            == "Form_or_unresolved_XObject_not_traversed"
                            for issue in issues
                        ),
                    )
                    sinks["pages"].add(observed)
                    total_chars += count
                    total_headers += sum(
                        len(c["header_candidates"]) for c in observed["columns"]
                    )
            result.update(
                parser_status="INVENTORIED",
                font_status="ALL_TOP_LEVEL_RESOURCE_FONTS_RECORDED",
                pages=len(reader.pages),
                characters=total_chars,
                header_candidates=total_headers,
                output_row_counts={k: w.rows for k, w in sinks.items()},
                unsupported_records=sinks["unsupported"].rows,
            )
    except OSError:
        raise
    except Exception as exc:
        result.update(
            parser_status="HELD_NO_RETRY",
            reason=str(exc)
            if isinstance(exc, Held)
            else "parser_or_local_IO_exception",
            exception_type=type(exc).__name__,
        )
        save(
            directory / "failure.json",
            {**result, "no_retry_before_independent_diagnosis": True},
        )
    outputs = {}
    for name, writer in sinks.items():
        output_path = directory / (name + ".jsonl.gz")
        outputs[output_path.name] = {
            "compressed_sha256": sha(output_path),
            "uncompressed_sha256": writer.content_hash.hexdigest(),
            "uncompressed_bytes": writer.content_bytes,
            "records": writer.rows,
        }
    save(directory / "stream-manifest.json", outputs)
    result["inventory_complete"] = result["parser_status"] == "INVENTORIED"
    result["future_extraction_support"] = False
    result["font_alias_modes_ambiguous"] = (
        {key: sorted(values) for key, values in alias_modes.items() if len(values) > 1}
        if "alias_modes" in locals()
        else {}
    )
    result["input_sha256_before"] = before
    result["input_sha256_after"] = sha(path)
    require(before == result["input_sha256_after"], "document_changed_during_inventory")
    save(directory / "summary.json", result)
    return result


def run(protocol_path, out):
    for thread_variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[thread_variable] = "1"
    protocol_sha256 = sha(protocol_path)
    protocol = json.loads(Path(protocol_path).read_text())
    require(sha(protocol_path) == protocol_sha256, "protocol_file_changed")
    manifest, catalog, known_shapes, known_fonts = verify_inputs(protocol)
    require(sha(protocol_path) == protocol_sha256, "protocol_file_changed")
    require(not out.exists(), "exclusive_new_output_required")
    out.mkdir(parents=True)
    save(
        out / "verification-before-content.json",
        {
            "status": "PASS_ALL70_FROZEN_BEFORE_PARSER_OPEN",
            "protocol_sha256": protocol_sha256,
            "raw_files": 70,
            "runtime": runtime(),
            "limits": LIMITS,
        },
    )
    ledger = []
    for record in manifest:
        require(sha(protocol_path) == protocol_sha256, "protocol_file_changed")
        index = record["catalog_index"]
        directory = out / f"{index:03d}"
        directory.mkdir()
        path = ROOT / record["raw_path"]
        require(
            sha(path) == record["file"]["sha256"], "raw_changed_before_document_open"
        )
        row = inventory_document(
            path, directory, catalog[index], known_shapes, known_fonts
        )
        require(
            row["input_sha256_after"] == record["file"]["sha256"],
            "raw_changed_during_document",
        )
        row.update(
            catalog_index=index, href=record["href"], raw_path=record["raw_path"]
        )
        save(out / f"ledger-{index:03d}.json", row)
        ledger.append(row)
    # Frozen input change invalidates the whole completed inventory, never a subset.
    verify_inputs(protocol)
    require(sha(protocol_path) == protocol_sha256, "protocol_file_changed")
    summary = {
        "status": "COMPLETE70_INVENTORY_WITH_EXPLICIT_HOLDS",
        "documents": 70,
        "ledger": ledger,
        "inherited_denominators": {
            "original_races": 839,
            "wholefield": 821,
            "price_healthy": 819,
        },
        "parser_status_counts": dict(Counter(r["parser_status"] for r in ledger)),
        "all_frozen_inputs_before_after_equal": True,
        "renders": 0,
        "PDF_body_read": True,
        "payout_pairs_generated": 0,
        "new_labels_released": 0,
        "teacher_or_prediction_reads": 0,
        "ML_fits": 0,
        "ROI_scores": 0,
        "DB_calls": 0,
        "HTTP_calls": 0,
        "can_adopt": False,
        "not_a_complete_payout_extraction": True,
    }
    save(out / "summary.json", summary)
    files = {
        str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()
    }
    save(out / "files-sha256.json", files)
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(sys.executable is not None, "runtime_executable_missing")
    preexisting = args.out.exists()
    try:
        summary = run(args.protocol, args.out)
    except Exception as exc:
        if (
            not preexisting
            and args.out.is_dir()
            and not (args.out / "global-failure.json").exists()
        ):
            save(
                args.out / "global-failure.json",
                {
                    "status": "GLOBAL_STOP_NO_RETRY",
                    "reason": str(exc)
                    if isinstance(exc, Held)
                    else "global_IO_or_runtime_failure",
                    "exception_type": type(exc).__name__,
                    "successful_prefix_is_not_complete70": True,
                    "new_labels_released": 0,
                },
            )
        raise
    print(
        json.dumps(
            {
                "status": summary["status"],
                "documents": summary["documents"],
                "payout_pairs_generated": 0,
                "labels_released": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
