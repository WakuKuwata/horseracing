"""One frozen Kyoto PDF: exact CFF paths -> numbered tokens -> complete payout rows."""

from __future__ import annotations

import argparse
import ctypes
from collections import defaultdict
from io import BytesIO
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import sys

from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen
from pypdf import PdfReader
from pypdf.generic import (
    ByteStringObject,
    ContentStream,
    TextStringObject,
    IndirectObject,
)
import pypdfium2 as pdfium
import pypdfium2.raw as raw

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "artifacts/highhit-place-pdf-pilot-20261107/raw/2024-5kyoto5.pdf"
PDF_SHA = "c932eda63ab5dc32cd2edf642658505c1e0e35050fd6d248607dad53bf86b1ef"
PROBE = ROOT / "artifacts/highhit-pdf-glyph-20261107"
OUTLINES = PROBE / "exact-outline-probe.json"
PARENT_READ = PROBE / "glyph-visual-parent.json"
INDEPENDENT_READ = PROBE / "glyph-visual-independent.json"
CONTACT = PROBE / "payout-glyph-contact.png"
IDENTITY_PROBE = PROBE / "pdfium-font-identity-probe.json"
PLAN = ROOT / "docs/plan/highhit-pdf-payout-recovery-header-20261107.md"
TEST = ROOT / "scripts/tests/test_highhit_pdf_payout_recovery_20261107.py"
TARGET_DATE = "2024-10-19"
LINE_TOL = 1.0
HEADER_LINE_TOL = 3.0
NUMBER_LINE_TOL = 0.1
HEADER_RE = re.compile(
    r"(?P<month>\d{1,2})月(?P<day>\d{1,2})日.*?[（(](?P<year>20\d{2})年(?P<kai>\d{1,2})(?P<venue>京都)[）)].*?第(?P<nichime>\d{1,2})日第(?P<race>\d{1,2})競走"
)
PAIR_RE = re.compile(
    r"\[h([1-9]|1[0-8])\]((?:[1-9]\d{0,2}(?:[,，]\d{3})+)|(?:[1-9]\d*))円"
)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=True, indent=2, allow_nan=False)
        handle.write("\n")


def glyph_payload(matrix, advance, path, glyph_name):
    if glyph_name == ".notdef" or not path:
        raise ValueError("Empty or notdef glyph cannot be a numbered template")
    if len(matrix) != 6:
        raise ValueError("Expected six-element fontMatrix")
    payload = {
        "fontMatrix": [float(v) for v in matrix],
        "advance": float(advance),
        "path": [],
    }
    opened = False
    for command, args in path:
        if command not in {"moveTo", "lineTo", "curveTo", "closePath"}:
            raise ValueError("Unknown glyph path command")
        expected = {"moveTo": 1, "lineTo": 1, "curveTo": 3, "closePath": 0}[command]
        if len(args) != expected:
            raise ValueError("Unexpected glyph path arity")
        if command == "moveTo":
            if opened:
                raise ValueError("Previous glyph contour is not closed")
            opened = True
        elif not opened:
            raise ValueError("Glyph contour command without moveTo")
        if command == "closePath":
            opened = False
        payload["path"].append([command, [[float(x), float(y)] for x, y in args]])
    if opened:
        raise ValueError("Unclosed glyph contour")
    values = (
        payload["fontMatrix"]
        + [payload["advance"]]
        + [v for _, args in payload["path"] for point in args for v in point]
    )
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite glyph geometry")
    return payload


def semantic_templates(outline, parent, independent, contact_sha):
    if (
        outline["input_pdf_sha256"] != PDF_SHA
        or parent["contact_sheet_sha256"] != contact_sha
        or independent["image_sha256"] != contact_sha
        or independent["parent_number_reading_received_before_this_record"]
    ):
        raise ValueError("Blind visual provenance does not match frozen contact/PDF")
    cells = outline["contact_sheet_order"]
    reads = independent["cells"]
    named = parent["glyph_semantics"]
    if len(cells) != 15 or len(reads) != 15 or len(named) != 15:
        raise ValueError("Exactly fifteen blind-read templates required")
    templates = {}
    numbers = []
    for cell, first, second in zip(cells, named, reads, strict=True):
        if (
            cell["cell"] != first["cell"]
            or first["cell"] != second["cell"]
            or cell["signature"] != first["signature"]
            or type(second["read_number"]) is not int
            or first["value"] != second["read_number"]
            or second["ambiguous"]
            or second["confidence"] != "clear"
        ):
            raise ValueError("Ambiguous or disagreeing visual template")
        number = first["value"]
        if (
            type(number) is not int
            or not 1 <= number <= 15
            or cell["signature"] in templates
        ):
            raise ValueError("Duplicate or invalid template meaning")
        records = [r for r in outline["records"] if r["signature"] == cell["signature"]]
        if not records:
            raise ValueError("Visual signature absent from exact metadata")
        values = []
        for record in records:
            payload = glyph_payload(
                record["fontMatrix"], record["advance"], record["path"], record["glyph"]
            )
            if sha_bytes(canonical(payload)) != record["signature"]:
                raise ValueError("Exact recorded payload signature differs")
            values.append(canonical(payload))
        if len(set(values)) != 1:
            raise ValueError("Ambiguous exact payload for one signature")
        templates[cell["signature"]] = {
            "number": number,
            "payload": json.loads(values[0]),
            "canonical_payload": values[0],
        }
        numbers.append(number)
    if sorted(numbers) != list(range(1, 16)) or parent["values_by_cell"] != numbers:
        raise ValueError("Fifteen distinct visual numbers required")
    return templates


def decode_differences(values):
    result = {}
    code = None
    for value in values:
        if isinstance(value, int):
            code = int(value)
            if not 0 <= code <= 255:
                raise ValueError("Differences code outside single byte")
        else:
            if code is None or not str(value).startswith("/") or code > 255:
                raise ValueError("Invalid Differences sequence")
            if code in result:
                raise ValueError("Duplicate Differences code")
            result[code] = str(value)[1:]
            code += 1
    return result


def register_font(font_sha, differences, glyphs, templates):
    mapping = {}
    for code, name in decode_differences(differences).items():
        if name not in glyphs:
            raise ValueError("Encoding points to unknown glyph")
        payload = glyphs[name]
        signature = sha_bytes(canonical(payload))
        template = templates.get(signature)
        if template is None or canonical(payload) != template["canonical_payload"]:
            raise ValueError("Unknown exact glyph signature/payload")
        mapping[code] = {
            "glyph": name,
            "signature": signature,
            "number": template["number"],
            "font_sha256": font_sha,
        }
    if not mapping:
        raise ValueError("Empty numbered font Encoding")
    return mapping


def encoding_mode(value):
    if isinstance(value, IndirectObject):
        return encoding_mode(value.get_object())
    if isinstance(value, dict):
        return {str(k): encoding_mode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encoding_mode(v) for v in value]
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (int, float)):
        return value
    raise ValueError("Unsupported Encoding mode value")


def require_alias_mode(modes, digest, mode):
    if digest in modes and canonical(modes[digest]) != canonical(mode):
        raise ValueError(
            "Same font bytes with conflicting complete Encoding/ToUnicode mode"
        )
    modes[digest] = mode


def font_registry(reader, outline, templates):
    expected = {r["font_sha256"] for r in outline["records"]}
    by_sha = {}
    page_resources = []
    seen = []
    modes = {}
    for page0, page in enumerate(reader.pages):
        resources = {}
        for resource, reference in page["/Resources"]["/Font"].items():
            font = reference.get_object()
            descriptor = font.get("/FontDescriptor")
            if descriptor is None:
                continue
            descriptor = descriptor.get_object()
            if "/FontFile3" not in descriptor:
                continue
            stream = descriptor["/FontFile3"].get_object()
            data = stream.get_data()
            digest = sha_bytes(data)
            if digest not in expected:
                continue
            if (
                str(font["/Subtype"]) != "/Type1"
                or str(stream["/Subtype"]) != "/Type1C"
                or "/ToUnicode" in font
            ):
                raise ValueError(
                    "Numbered font is outside this Type1C/no-ToUnicode mode"
                )
            encoding = font["/Encoding"].get_object()
            if "/Differences" not in encoding:
                raise ValueError("Numbered font lacks Differences")
            cff = CFFFontSet()
            cff.decompile(BytesIO(data), None)
            if len(cff.fontNames) != 1:
                raise ValueError("Expected one embedded CFF face")
            top = cff[0]
            glyphs = {}
            for name in top.CharStrings.charStrings:
                if name == ".notdef":
                    continue
                pen = RecordingPen()
                char = top.CharStrings[name]
                char.draw(pen)
                glyphs[name] = glyph_payload(
                    top.FontMatrix, char.width, pen.value, name
                )
            mapping = register_font(digest, encoding["/Differences"], glyphs, templates)
            mode = {
                "Encoding": encoding_mode(encoding),
                "ToUnicode_present": "/ToUnicode" in font,
            }
            require_alias_mode(modes, digest, mode)
            if digest in by_sha and by_sha[digest] != mapping:
                raise ValueError("Same CFF bytes with conflicting Encoding Differences")
            by_sha[digest] = mapping
            resources[str(resource)] = digest
            seen.append(
                {
                    "page0": page0,
                    "resource": str(resource),
                    "object": reference.idnum,
                    "font_sha256": digest,
                    "font_bytes": len(data),
                    "codes": mapping,
                    "encoding_mode": mode,
                }
            )
        page_resources.append(resources)
    if set(by_sha) != expected or len(expected) != 12:
        raise ValueError("This document must contain all twelve exact numbered fonts")
    return by_sha, page_resources, seen


def original_bytes(value):
    if isinstance(value, (bytes, ByteStringObject)):
        return bytes(value)
    if isinstance(value, TextStringObject):
        return value.original_bytes
    raise ValueError("Raw Tj/TJ string is not a preserved original byte string")


def raw_codes_from_operations(operations, resources, page0, xobject_types=None):
    font = None
    stack = []
    records = []
    for opindex, (operands, operator) in enumerate(operations):
        if operator == b"q":
            stack.append(font)
        elif operator == b"Q":
            if not stack:
                raise ValueError("Unbalanced graphics font stack")
            font = stack.pop()
        elif operator == b"Tf":
            if len(operands) != 2:
                raise ValueError("Invalid Tf operands")
            font = str(operands[0])
        elif operator in (b"Tj", b"TJ") and font in resources:
            if len(operands) != 1:
                raise ValueError("Invalid target Tj/TJ operands")
            chunks = [operands[0]] if operator == b"Tj" else operands[0]
            for chunkindex, value in enumerate(chunks):
                if isinstance(value, (int, float)):
                    continue
                data = original_bytes(value)
                for offset, code in enumerate(data):
                    records.append(
                        {
                            "page0": page0,
                            "font_sha256": resources[font],
                            "resource": font,
                            "operation_index": opindex,
                            "operator": operator.decode(),
                            "chunk_index": chunkindex,
                            "byte_offset": offset,
                            "raw_code": code,
                        }
                    )
        elif operator == b"Do":
            if (
                len(operands) != 1
                or (xobject_types or {}).get(str(operands[0])) != "/Image"
            ):
                raise ValueError(
                    "Form or unresolved XObject is outside this document mode"
                )
        elif operator in (b"'", b'"') and font in resources:
            raise ValueError("Unsupported numbered-font text operator")
    if stack:
        raise ValueError("Unclosed graphics font stack")
    return records


def extract_raw_codes(reader, page_resources):
    records = []
    for page0, page in enumerate(reader.pages):
        content = ContentStream(page.get_contents(), reader)
        xobjects = page["/Resources"].get("/XObject", {})
        if isinstance(xobjects, IndirectObject):
            xobjects = xobjects.get_object()
        xobject_types = {
            str(name): str(reference.get_object().get("/Subtype"))
            for name, reference in xobjects.items()
        }
        records.extend(
            raw_codes_from_operations(
                content.operations, page_resources[page0], page0, xobject_types
            )
        )
    return records


def font_bytes(font):
    size = ctypes.c_ulong()
    if (
        not raw.FPDFFont_GetFontData(font, None, 0, ctypes.byref(size))
        or not size.value
    ):
        return None
    buf = (ctypes.c_ubyte * size.value)()
    written = ctypes.c_ulong()
    if (
        not raw.FPDFFont_GetFontData(font, buf, size.value, ctypes.byref(written))
        or written.value != size.value
    ):
        raise ValueError("PDFium font byte retrieval changed size")
    return bytes(buf)


def mapped_token(font_sha, code, registry):
    if font_sha not in registry:
        return None
    if code not in registry[font_sha]:
        raise ValueError("Unknown raw code within numbered font")
    return "[h" + str(registry[font_sha][code]["number"]) + "]"


def object_matrix(obj):
    value = raw.FS_MATRIX()
    if not raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(value)):
        raise ValueError("Missing page-object affine matrix")
    return [float(getattr(value, field)) for field in ("a", "b", "c", "d", "e", "f")]


def path_line_segments(segments, matrix):
    a, b, c, d, e, f = matrix

    def transform(point):
        x, y = point
        return [a * x + c * y + e, b * x + d * y + f]

    lines = []
    current = start = None
    controls = 0
    for index, segment in enumerate(segments):
        point = transform(segment["point"])
        kind = segment["kind"]
        if kind == "move":
            if controls:
                raise ValueError("Incomplete vector cubic")
            current = start = point
        elif kind == "line":
            if current is None or controls:
                raise ValueError("Vector line lacks current point")
            lines.append(
                {
                    "start": current,
                    "end": point,
                    "segment_index": index,
                    "closure": False,
                }
            )
            current = point
        elif kind == "bezier":
            if current is None:
                raise ValueError("Vector curve lacks current point")
            controls += 1
            if controls == 3:
                current = point
                controls = 0
        else:
            raise ValueError("Unknown vector segment")
        if segment["closed"]:
            if controls or current is None or start is None:
                raise ValueError("Malformed vector close")
            lines.append(
                {
                    "start": current,
                    "end": start,
                    "segment_index": index,
                    "closure": True,
                }
            )
            current = start
    if controls:
        raise ValueError("Incomplete vector cubic")
    return lines


def page_line_segments(page):
    output = []
    kinds = {
        raw.FPDF_SEGMENT_MOVETO: "move",
        raw.FPDF_SEGMENT_LINETO: "line",
        raw.FPDF_SEGMENT_BEZIERTO: "bezier",
    }
    for index in range(raw.FPDFPage_CountObjects(page.raw)):
        obj = raw.FPDFPage_GetObject(page.raw, index)
        kind = raw.FPDFPageObj_GetType(obj)
        if kind == raw.FPDF_PAGEOBJ_FORM:
            raise ValueError("Form objects are outside this fixed page layout")
        if kind != raw.FPDF_PAGEOBJ_PATH:
            continue
        segments = []
        for i in range(raw.FPDFPath_CountSegments(obj)):
            item = raw.FPDFPath_GetPathSegment(obj, i)
            x, y = ctypes.c_float(), ctypes.c_float()
            if not raw.FPDFPathSegment_GetPoint(item, ctypes.byref(x), ctypes.byref(y)):
                raise ValueError("Missing vector point")
            kind = kinds.get(raw.FPDFPathSegment_GetType(item))
            if kind is None:
                raise ValueError("Unknown PDFium vector type")
            segments.append(
                {
                    "kind": kind,
                    "point": [x.value, y.value],
                    "closed": bool(raw.FPDFPathSegment_GetClose(item)),
                }
            )
        matrix = object_matrix(obj)
        for segment in path_line_segments(segments, matrix):
            output.append({"object_index": index, "object_matrix": matrix, **segment})
    return output


def table_upper_border(segments, base, header_y, n_y, width, column):
    candidates = []
    for segment in segments:
        first, second = segment["start"], segment["end"]
        left, right = sorted((first[0], second[0]))
        y = (first[1] + second[1]) / 2
        inside = (
            0 <= left <= right < width / 2
            if column == 0
            else width / 2 <= left <= right <= width
        )
        if (
            abs(first[1] - second[1]) <= 0.01
            and right - left >= 350
            and abs(left - base) <= 2
            and inside
            and n_y < y < header_y - 10
        ):
            candidates.append(
                {**segment, "left": left, "right": right, "actual_segment_y": y}
            )
    if not candidates:
        raise ValueError("No fixed-role actual horizontal table border")
    return max(x["actual_segment_y"] for x in candidates), candidates


def extract_characters(registry):
    pages = []
    fonts = {}
    unmapped = []
    with pdfium.PdfDocument(str(PDF)) as document:
        if len(document) != 7:
            raise ValueError("Expected original seven pages")
        for page0 in range(len(document)):
            page = document[page0]
            text = page.get_textpage()
            records = []
            try:
                for index in range(raw.FPDFText_CountChars(text.raw)):
                    unicode = int(raw.FPDFText_GetUnicode(text.raw, index))
                    generated_value = int(raw.FPDFText_IsGenerated(text.raw, index))
                    if generated_value not in (0, 1):
                        raise ValueError(
                            "PDFium generated-character status unavailable"
                        )
                    generated = bool(generated_value)
                    obj = raw.FPDFText_GetTextObject(text.raw, index)
                    digest = None
                    text_matrix = None
                    if obj:
                        font = raw.FPDFTextObj_GetFont(obj)
                        if font:
                            address = ctypes.cast(font, ctypes.c_void_p).value
                            key = (page0, address)
                            if key not in fonts:
                                data = font_bytes(font)
                                fonts[key] = {
                                    "page0": page0,
                                    "font_handle_within_page": address,
                                    "sha256": sha_bytes(data)
                                    if data is not None
                                    else None,
                                    "bytes": len(data) if data is not None else None,
                                }
                            digest = fonts[key]["sha256"]
                    x, y = ctypes.c_double(), ctypes.c_double()
                    if not raw.FPDFText_GetCharOrigin(
                        text.raw, index, ctypes.byref(x), ctypes.byref(y)
                    ):
                        raise ValueError("Missing PDFium character origin")
                    if obj:
                        text_matrix = object_matrix(obj)
                    target = digest in registry and not generated
                    if target and (
                        text_matrix is None
                        or text_matrix[0] <= 0
                        or text_matrix[3] <= 0
                        or text_matrix[1] != 0
                        or text_matrix[2] != 0
                    ):
                        raise ValueError("Rotated/reflected numbered text transform")
                    if target:
                        try:
                            token = mapped_token(digest, unicode, registry)
                        except ValueError:
                            token = "[unmapped-number-code]"
                            unmapped.append(
                                {
                                    "page0": page0,
                                    "index": index,
                                    "font_sha256": digest,
                                    "unicode": unicode,
                                }
                            )
                    elif generated and unicode in (9, 10, 13, 32):
                        token = chr(unicode)
                    elif 32 <= unicode <= 0x10FFFF and not 0xD800 <= unicode <= 0xDFFF:
                        token = chr(unicode)
                    else:
                        token = f"[u{unicode:04x}]"
                    records.append(
                        {
                            "page0": page0,
                            "index": index,
                            "font_sha256": digest,
                            "unicode": unicode,
                            "generated": generated,
                            "text_object_matrix": text_matrix,
                            "numbered_font_character": target,
                            "token": token,
                            "x": x.value,
                            "y": y.value,
                        }
                    )
                pages.append(
                    {
                        "page0": page0,
                        "width": float(page.get_width()),
                        "height": float(page.get_height()),
                        "characters": records,
                        "vector_lines": page_line_segments(page),
                    }
                )
            finally:
                text.close()
                page.close()
    return pages, list(fonts.values()), unmapped


def reconcile_codes(raw_records, pages):
    left = defaultdict(list)
    right = defaultdict(list)
    for row in raw_records:
        left[(row["page0"], row["font_sha256"])].append(row["raw_code"])
    for page in pages:
        for row in page["characters"]:
            if row["numbered_font_character"]:
                right[(row["page0"], row["font_sha256"])].append(row["unicode"])
    for key in sorted(set(left) | set(right)):
        if left[key] != right[key]:
            raise ValueError(f"Raw/PDFium numbered codes differ at page/font:{key}")
    return [
        {
            "page0": page0,
            "font_sha256": font,
            "count": len(left[(page0, font)]),
            "exact_rawcode_match": True,
        }
        for page0, font in sorted(left)
    ]


def grouped_lines(records, tolerance):
    lines = []
    for record in sorted(records, key=lambda r: (-r["y"], r["x"], r["index"])):
        group = next(
            (g for g in lines if abs(g["baseline"] - record["y"]) <= tolerance), None
        )
        if group is None:
            group = {"baseline": record["y"], "records": []}
            lines.append(group)
        group["records"].append(record)
    for line in lines:
        line["records"].sort(key=lambda r: (r["x"], r["index"]))
        line["text"] = "".join(r["token"] for r in line["records"])
    return lines


def compact(text):
    return re.sub(r"\s+", "", text)


def parse_header(text):
    match = HEADER_RE.search(compact(text))
    if not match:
        return None
    data = match.groupdict()
    data = {k: int(v) if k != "venue" else v for k, v in data.items()}
    date = f"{data['year']:04d}-{data['month']:02d}-{data['day']:02d}"
    if (
        date != TARGET_DATE
        or data["kai"] != 5
        or data["nichime"] != 5
        or not 1 <= data["race"] <= 12
    ):
        raise ValueError("Header outside this single frozen document")
    data.update(
        {
            "race_date": date,
            "venue_code": "08",
            "race_id": f"{data['year']:04d}08{data['kai']:02d}{data['nichime']:02d}{data['race']:02d}",
            "printed_header": text,
        }
    )
    return data


def field_numbers(records, base, table_upper_y, n_baseline, n):
    selected = [
        r
        for r in records
        if base + 8 <= r["x"] <= base + 18
        and n_baseline + 1 < r["y"] < table_upper_y - 1
        and r["token"] in "0123456789"
        and len(r["token"]) == 1
    ]
    lines = grouped_lines(selected, NUMBER_LINE_TOL)
    numbers = []
    for line in lines:
        value = line["text"]
        if not re.fullmatch(r"[1-9]|1[0-8]", value):
            raise ValueError("Invalid whole horse-number strip row")
        numbers.append(int(value))
    if len(numbers) != n or len(set(numbers)) != n:
        raise ValueError("Incomplete or duplicated horse-number field strip")
    return numbers, selected


def payout_pairs(text, n, field):
    value = compact(text)
    marker = "払戻金・給付金"
    if value.count(marker) != 1:
        raise ValueError("Expected one payout section")
    rest = value.split(marker, 1)[1]
    if not rest.startswith("単勝") or "枠連" not in rest:
        raise ValueError("Unsupported first payout-row grammar")
    prefix = rest.split("枠連", 1)[0]
    if prefix.count("単勝") != 1 or prefix.count("複勝") != 1:
        raise ValueError("Repeated or missing WIN/PLACE label")
    win, place = prefix[len("単勝") :].split("複勝", 1)

    def parse(part, count):
        matches = list(PAIR_RE.finditer(part))
        if len(matches) != count or "".join(m.group(0) for m in matches) != part:
            raise ValueError("Incomplete exact horse/yen payout pairs")
        pairs = []
        for match in matches:
            horse = int(match.group(1))
            money = int(match.group(2).replace(",", "").replace("，", ""))
            if horse not in field or money < 100 or money % 10:
                raise ValueError("Invalid field member or integer-yen payout")
            pairs.append({"horse_number": horse, "payout_yen": money})
        if len({p["horse_number"] for p in pairs}) != count:
            raise ValueError("Duplicated payout horse")
        return pairs

    if n < 5:
        raise ValueError("No supported PLACE field below five")
    return {
        "win": parse(win, 1),
        "place": parse(place, 2 if n <= 7 else 3),
        "first_row_text": prefix,
    }


def extract_layout(pages):
    races = []
    traces = []
    for page in pages:
        for column in (0, 1):
            records = [
                r
                for r in page["characters"]
                if not r["generated"] and (r["x"] < page["width"] / 2) == (column == 0)
            ]
            lines = grouped_lines(records, LINE_TOL)
            header_lines = grouped_lines(records, HEADER_LINE_TOL)
            headers = [(line, parse_header(line["text"])) for line in header_lines]
            headers = [(line, head) for line, head in headers if head is not None]
            if not headers:
                if any("払戻金" in line["text"] for line in lines) or any(
                    r["numbered_font_character"] for r in records
                ):
                    raise ValueError("Payout column without supported header")
                continue
            if len(headers) != 1:
                raise ValueError("Only one race per column supported")
            line, header = headers[0]
            base = min(r["x"] for r in line["records"])
            n_lines = []
            for item in lines:
                match = re.fullmatch(r"[（(](\d{1,2})頭[）)]", compact(item["text"]))
                if match:
                    n_lines.append((item, int(match.group(1))))
            if len(n_lines) != 1 or not 5 <= n_lines[0][1] <= 18:
                raise ValueError("One printed valid field count required")
            n_line, n = n_lines[0]
            upper_y, border_candidates = table_upper_border(
                page["vector_lines"],
                base,
                line["baseline"],
                n_line["baseline"],
                page["width"],
                column,
            )
            numbers, strip = field_numbers(
                records, base, upper_y, n_line["baseline"], n
            )
            text = "".join(
                r["token"] for r in sorted(records, key=lambda r: r["index"])
            )
            program = re.findall(r"番組第(\d{1,2})競走を順序変更", compact(text))
            if len(program) > 1:
                raise ValueError("Ambiguous program race annotation")
            pay = payout_pairs(text, n, set(numbers))
            races.append(
                {
                    **header,
                    "page0": page["page0"],
                    "column": column,
                    "n": n,
                    "field_horse_numbers": numbers,
                    "program_race_number_annotation": int(program[0])
                    if program
                    else None,
                    "program_annotation_remapped": False,
                    **pay,
                }
            )
            traces.append(
                {
                    "race_id": header["race_id"],
                    "page0": page["page0"],
                    "column": column,
                    "header_baseline": line["baseline"],
                    "header_base_x": base,
                    "n_baseline": n_line["baseline"],
                    "number_strip_x": [base + 8, base + 18],
                    "number_strip_y_exclusive": [
                        n_line["baseline"] + 1,
                        upper_y - 1,
                    ],
                    "table_upper_actual_segment_y": upper_y,
                    "table_border_candidates": border_candidates,
                    "number_characters": strip,
                    "column_text": text,
                }
            )
    page_counts = {page0: sum(r["page0"] == page0 for r in races) for page0 in range(7)}
    if page_counts != {0: 2, 1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 0}:
        raise ValueError(
            "Only six two-column race pages plus one auxiliary page supported"
        )
    if (
        len(races) != 12
        or sorted(r["race"] for r in races) != list(range(1, 13))
        or len({r["race_id"] for r in races}) != 12
    ):
        raise ValueError("Expected twelve distinct printed race headers")
    return races, traces


def runtime_info():
    return {
        "python": platform.python_version(),
        "executable": str(Path(sys.executable).resolve()),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("fonttools", "pypdf", "pypdfium2", "Pillow")
        },
    }


def verify_protocol(protocol):
    required = [
        PDF,
        OUTLINES,
        PARENT_READ,
        INDEPENDENT_READ,
        CONTACT,
        IDENTITY_PROBE,
        PLAN,
        Path(__file__),
        TEST,
        PROBE / "exact-outline-probe.py",
        PROBE / "table-border-metadata.json",
    ]
    bound = set()
    for name, digest in protocol["inputs_and_source_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if sha(path) != digest:
            raise ValueError(f"Frozen binding changed:{name}")
        bound.add(path.resolve())
    if (
        not all(p.resolve() in bound for p in required)
        or sha(PDF) != PDF_SHA
        or PDF.stat().st_size != 632644
    ):
        raise ValueError(
            "Required exact PDF/source/template/visual/plan bindings differ"
        )
    if (
        protocol.get("runtime") != runtime_info()
        or runtime_info()["packages"]["fonttools"] != "4.68.0"
    ):
        raise ValueError("Frozen isolated runtime differs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("New immutable extraction output required")
    protocol = json.loads(args.protocol.read_text())
    verify_protocol(protocol)
    args.out.mkdir(parents=True, exist_ok=False)
    stage = "semantic_templates"
    try:
        outline = json.loads(OUTLINES.read_text())
        parent = json.loads(PARENT_READ.read_text())
        independent = json.loads(INDEPENDENT_READ.read_text())
        templates = semantic_templates(outline, parent, independent, sha(CONTACT))
        write_json(
            args.out / "semantic-templates.json",
            {
                sig: {k: v for k, v in value.items() if k != "canonical_payload"}
                for sig, value in templates.items()
            },
        )
        stage = "source_fonts"
        reader = PdfReader(PDF)
        registry, resources, font_records = font_registry(reader, outline, templates)
        write_json(args.out / "source-fonts.json", font_records)
        stage = "raw_content_codes"
        raw_records = extract_raw_codes(reader, resources)
        write_json(args.out / "raw-content-codes.json", raw_records)
        stage = "pdfium_characters"
        pages, fontdata, unknown = extract_characters(registry)
        write_json(args.out / "characters.json", pages)
        write_json(args.out / "pdfium-font-data.json", fontdata)
        write_json(args.out / "unmapped-characters.json", unknown)
        with (args.out / "restored-text.txt").open("x", encoding="utf-8") as handle:
            for page in pages:
                handle.write(
                    f"\n--- page0={page['page0']} ---\n"
                    + "".join(r["token"] for r in page["characters"])
                )
        stage = "raw_pdfium_code_parity"
        parity = reconcile_codes(raw_records, pages)
        write_json(args.out / "raw-code-parity.json", parity)
        if unknown:
            raise ValueError("Unknown numbered glyphs retained; document held")
        stage = "fixed_layout"
        races, traces = extract_layout(pages)
        write_json(args.out / "races.json", races)
        write_json(args.out / "layout-trace.json", traces)
        verify_protocol(protocol)
        write_json(
            args.out / "summary.json",
            {
                "status": "EXTRACTED_PENDING_INDEPENDENT_VISUAL_AND_WHOLEFIELD_JOIN",
                "races": len(races),
                "pages": len(pages),
                "template_signatures": len(templates),
                "numbered_fonts": len(registry),
                "source_protocol_sha256": sha(args.protocol),
                "input_pdf_sha256": PDF_SHA,
                "runtime": runtime_info(),
                "formal_training_rows_promoted": 0,
                "ML_fits": 0,
                "ROI_scoring": 0,
                "network_calls": 0,
                "database_calls": 0,
                "printed_race_numbers_not_remapped": True,
                "all15_original_PDF_visual_check_pending": True,
                "wholefield_join_pending": True,
            },
        )
    except Exception as exc:
        write_json(
            args.out / "failure.json",
            {
                "status": "HELD_NO_RETRY",
                "stage": stage,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "input_pdf_sha256_after": sha(PDF),
                "formal_training_rows_promoted": 0,
                "ML_fits": 0,
                "ROI_scoring": 0,
                "network_calls": 0,
                "database_calls": 0,
            },
        )
        raise
    finally:
        write_json(
            args.out / "files-sha256.json",
            {
                str(p.relative_to(args.out)): sha(p)
                for p in sorted(args.out.rglob("*"))
                if p.is_file()
            },
        )
    print(
        json.dumps(
            {
                "status": "EXTRACTED_PENDING_INDEPENDENT_VALIDATION",
                "races": 12,
                "formal_training_rows_promoted": 0,
                "ML_fits": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
