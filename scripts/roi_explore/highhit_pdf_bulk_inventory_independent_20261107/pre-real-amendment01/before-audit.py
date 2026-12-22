"""Independent audit of saved inventory records; never opens a PDF with an engine."""

from __future__ import annotations
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
import argparse
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "artifacts/highhit-pdf-bulk-inventory-20261107"
RUN = BASE / "run01"
OUT = ROOT / "artifacts/highhit-pdf-bulk-inventory-independent-20261107"
EXPECTED_PROTOCOL = "36ef7f3b69aca361274a80b51b21cfa8f7b0d02a9927bfaad208fb986fb5d5df"
NAMES = (
    "fonts",
    "outlines",
    "operations",
    "characters",
    "pages",
    "font-parity",
    "unsupported",
)
HEADER = re.compile(
    r"(?P<month>\d{1,2})月(?P<day>\d{1,2})日.*?[（(](?P<year>20\d{2})年(?P<kai>\d{1,2})(?P<venue>福島|新潟|東京|中山|中京|京都)[）)].*?第(?P<nichime>\d{1,2})日第(?P<race>\d{1,2})競走"
)
VENUES = {
    "福島": "03",
    "新潟": "04",
    "東京": "05",
    "中山": "06",
    "中京": "07",
    "京都": "08",
}


def need(v, why):
    if not v:
        raise ValueError(why)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(v):
    return json.dumps(
        v, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    with p.open("x") as f:
        json.dump(v, f, indent=2, allow_nan=False)
        f.write("\n")


def verify(repo, runtime):
    for name, digest in repo.items():
        p = ROOT / name
        need(
            not Path(name).is_absolute()
            and p.resolve().is_relative_to(ROOT)
            and p.is_file()
            and not p.is_symlink(),
            "repo_path",
        )
        need(sha(p) == digest, "repo_SHA_changed:" + name)
    for name, digest in runtime.items():
        need(
            name.startswith(
                (
                    "/Users/kuwatawaku/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/",
                    "/private/tmp/highhit-pdf-glyph-20261107-venv/",
                )
            ),
            "runtime_path",
        )
        need(sha(Path(name)) == digest, "runtime_SHA_changed")


def decode_stream(path, expected):
    need(sha(path) == expected["compressed_sha256"], "compressed_SHA")
    h = hashlib.sha256()
    length = 0
    rows = []
    with gzip.open(path, "rb") as f:
        for line in f:
            need(line.endswith(b"\n"), "JSONL_newline")
            h.update(line)
            length += len(line)
            rows.append(json.loads(line))
    need(
        h.hexdigest() == expected["uncompressed_sha256"]
        and length == expected["uncompressed_bytes"]
        and len(rows) == expected["records"],
        "JSONL_SHA_bytes_count",
    )
    return rows


def payload_signature(payload):
    need(
        set(payload) == {"fontMatrix", "advance", "path"}
        and len(payload["fontMatrix"]) == 6,
        "glyph_schema",
    )
    nums = list(payload["fontMatrix"]) + [payload["advance"]]
    opened = False
    arity = {"moveTo": 1, "lineTo": 1, "curveTo": 3, "closePath": 0}
    need(bool(payload["path"]), "empty_template")
    for command, points in payload["path"]:
        need(command in arity and len(points) == arity[command], "glyph_arity")
        if command == "moveTo":
            need(not opened, "glyph_unclosed_contour")
            opened = True
        else:
            need(opened, "glyph_missing_move")
        if command == "closePath":
            opened = False
        for pt in points:
            need(len(pt) == 2, "glyph_point")
            nums.extend(pt)
    need(
        not opened and all(type(v) in (int, float) and math.isfinite(v) for v in nums),
        "glyph_nonfinite_or_open",
    )
    return hashlib.sha256(canonical(payload)).hexdigest()


def grouped(rows, tol):
    ordered = sorted(rows, key=lambda r: (-r["y"], r["x"], r["index"]))
    result = []
    start = 0
    while start < len(ordered):
        top = ordered[start]["y"]
        stop = start + 1
        while stop < len(ordered) and top - ordered[stop]["y"] <= tol:
            stop += 1
        chunk = sorted(ordered[start:stop], key=lambda r: (r["x"], r["index"]))
        result.append(
            {
                "baseline": top,
                "span": top - min(r["y"] for r in chunk),
                "indices": [r["index"] for r in chunk],
                "text": "".join(r["token"] for r in chunk),
            }
        )
        start = stop
    return result


def header(text, catalog):
    m = HEADER.search(re.sub(r"\s+", "", text))
    if not m:
        return None
    obs = {k: int(v) if k != "venue" else v for k, v in m.groupdict().items()}
    try:
        d = date(obs["year"], obs["month"], obs["day"]).isoformat()
    except ValueError:
        return {"status": "invalid_calendar_header", "observed": obs}
    ok = (
        all(
            obs[k] == catalog[z]
            for k, z in [
                ("venue", "venue_japanese"),
                ("kai", "kai"),
                ("nichime", "nichime"),
            ]
        )
        and d == catalog["date_from_local_race_metadata"]
        and 1 <= obs["race"] <= 12
    )
    return {
        "status": "matches_saved_catalog_metadata" if ok else "header_catalog_mismatch",
        "observed": obs,
        "observed_date": d,
        "explicit_venue_code": VENUES[obs["venue"]],
        "race_id_constructed": False,
    }


def jsonkeys(v):
    return json.loads(json.dumps(v))


def vector_check(path):
    a, b, c, d, e, f = path["object_matrix"]
    need(all(math.isfinite(v) for v in [a, b, c, d, e, f]), "vector_matrix")
    current = start = None
    lines = []
    for seg in path["segments"]:
        x, y = seg["local_point"]
        pt = [a * x + c * y + e, b * x + d * y + f]
        need(pt == seg["transformed_point"], "vector_transform")
        if seg["kind"] == "move":
            current = start = pt
        elif seg["kind"] == "line":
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
        elif seg["kind"] == "bezier":
            current = pt
        if seg["closed"] and current is not None and start is not None:
            lines.append(
                {
                    "start": current,
                    "end": start,
                    "closure": True,
                    "horizontal_001pt": abs(current[1] - start[1]) <= 0.01,
                }
            )
            current = start
    need(lines == path["line_segments"], "actual_line_closure_geometry")


def audit_document(index, manifest, catalog, top, known_shapes, known_fonts, limits):
    directory = RUN / f"{index:03d}"
    summary = read(directory / "summary.json")
    ledger = read(RUN / f"ledger-{index:03d}.json")
    need(
        summary
        == {
            k: v
            for k, v in ledger.items()
            if k not in ["catalog_index", "href", "raw_path"]
        },
        "summary_ledger_exact",
    )
    need(
        top == ledger
        and ledger["catalog_index"] == index
        and ledger["href"] == manifest["href"]
        and ledger["raw_path"] == manifest["raw_path"],
        "top_ledger_identity",
    )
    need(
        ledger["input_sha256_before"]
        == ledger["input_sha256_after"]
        == manifest["file"]["sha256"],
        "document_input_before_after",
    )
    need(
        ledger["extract_ready"] is False
        and ledger["future_extraction_support"] is False
        and ledger["payout_pairs_generated"]
        == ledger["labels_generated"]
        == ledger["renders"]
        == 0,
        "no_extraction_promotion",
    )
    sm = read(directory / "stream-manifest.json")
    need(set(sm) == {n + ".jsonl.gz" for n in NAMES}, "seven_streams")
    data = {
        n: decode_stream(directory / (n + ".jsonl.gz"), sm[n + ".jsonl.gz"])
        for n in NAMES
    }
    counts = {n: len(v) for n, v in data.items()}
    need(
        sum(x["uncompressed_bytes"] for x in sm.values())
        <= limits["uncompressed_jsonl_bytes_per_document"],
        "doc_output_limit",
    )
    if ledger["inventory_complete"]:
        need(
            ledger["output_row_counts"] == counts
            and ledger["unsupported_records"] == counts["unsupported"],
            "summary_stream_counts",
        )
    else:
        need(
            ledger["parser_status"] == "HELD_NO_RETRY"
            and (directory / "failure.json").is_file(),
            "held_failure_preserved",
        )
    aliases = defaultdict(set)
    fonts = {}
    candidate = defaultdict(set)
    embedded = defaultdict(set)
    fontclasses = Counter()
    for f in data["fonts"]:
        key = (f["page0"], f["resource"])
        need(key not in fonts, "font_scope_unique")
        fonts[key] = f
        fontclasses[f["classification"]] += 1
        expected_class = (
            "nonembedded_or_unavailable"
            if not f["embedded"]
            else "CID_or_composite_not_rawbyte_mode"
            if f["subtype"] == "/Type0"
            else "candidate_exact_outline_inventory"
            if any(x["candidate_Type1C_noToUnicode_Differences"] for x in f["embedded"])
            else "other_font_mode_not_rawbyte_parity"
        )
        need(f["classification"] == expected_class, "font_class_rule")
        mode = hashlib.sha256(
            canonical(
                {
                    "Encoding": f["encoding"],
                    "ToUnicode_present": f["ToUnicode_present"],
                    "ToUnicode_stream_sha256": f["ToUnicode_stream_sha256"],
                }
            )
        ).hexdigest()
        need(mode == f["alias_mode_sha256"], "font_mode_hash")
        for emb in f["embedded"]:
            aliases[emb["sha256"]].add(mode)
            embedded[f["page0"]].add(emb["sha256"])
            expected = (
                emb["stream_kind"] == "/FontFile3"
                and emb["stream_subtype"] == "/Type1C"
                and f["subtype"] == "/Type1"
                and not f["ToUnicode_present"]
                and isinstance(f["encoding"], dict)
                and "/Differences" in f["encoding"]
            )
            need(
                emb["candidate_Type1C_noToUnicode_Differences"] == expected
                and emb["pilot_font_bytes_exact"] == (emb["sha256"] in known_fonts),
                "font_candidate_no_whitelist",
            )
            if expected:
                candidate[f["page0"]].add(emb["sha256"])
    if ledger["inventory_complete"]:
        need(
            ledger["font_alias_modes_ambiguous"]
            == {s: sorted(m) for s, m in aliases.items() if len(m) > 1},
            "final_alias_modes",
        )
    shapes = Counter()
    seen = set()
    unique_shapes = set()
    for row in data["outlines"]:
        key = (row["font_sha256"], row["glyph_name"])
        need(key not in seen, "CFF_glyph_unique")
        seen.add(key)
        shapes[row["classification"]] += 1
        if "payload" in row:
            sig = payload_signature(row["payload"])
            need(
                sig == row["signature"]
                and row["classification"]
                == (
                    "known_exact_shape"
                    if sig in known_shapes
                    else "unknown_exact_shape"
                ),
                "CFF_exact_signature_class",
            )
            need(
                any(row["font_sha256"] in ss for ss in candidate.values()),
                "outline_has_candidate_font",
            )
            unique_shapes.add(sig)
        else:
            need(
                row["classification"]
                in ["notdef_not_semantic_template", "empty_glyph_not_template"],
                "nonsemantic_glyph_kind",
            )
    issues = data["unsupported"]
    issue_counts = Counter((x.get("stage", ""), x.get("reason", "")) for x in issues)
    need(
        sum(x["classification"] == "unknown_exact_shape" for x in data["outlines"])
        == sum(
            x.get("stage") == "glyph"
            and x.get("reason") == "unknown_exact_glyph_no_semantic_assignment"
            for x in issues
        ),
        "unknown_shapes_explicit",
    )
    if not ledger["inventory_complete"]:
        return {
            "catalog_index": index,
            "parser_status": ledger["parser_status"],
            "stream_counts": counts,
            "unsupported": counts["unsupported"],
            "fontclasses": dict(fontclasses),
            "shapes": dict(shapes),
            "headers": 0,
            "matching_headers": 0,
            "pages": counts["pages"],
            "characters": counts["characters"],
            "candidate_parity_applicable": 0,
            "candidate_parity_mismatches": 0,
            "applicable_bridge_mismatches": 0,
            "alias_ambiguous_fonts": len(ledger["font_alias_modes_ambiguous"]),
            "issue_counts": {"|".join(k): v for k, v in issue_counts.items()},
            "_shape_set": unique_shapes,
        }
    chars = defaultdict(list)
    charseq = defaultdict(list)
    idcounts = Counter()
    idsha = {}
    for r in data["characters"]:
        chars[r["page0"]].append(r)
        need(math.isfinite(r["x"]) and math.isfinite(r["y"]), "char_finite")
        u = r["unicode"]
        expected = (
            chr(u)
            if 32 <= u <= 0x10FFFF and not 0xD800 <= u <= 0xDFFF
            else f"[u{u:04x}]"
        )
        need(r["token"] == expected, "raw_Unicode_token")
        if r["font_id_within_page"] is not None:
            key = (r["page0"], r["font_id_within_page"])
            idcounts[key] += 1
            if key in idsha:
                need(idsha[key] == r["font_sha256"], "font_id_SHA_consistent")
            idsha[key] = r["font_sha256"]
        if r["font_sha256"] in candidate[r["page0"]] and r["generated_flag"] == 0:
            charseq[(r["page0"], r["font_sha256"])].append(u)
    rawseq = defaultdict(list)
    rawusage = defaultdict(lambda: defaultdict(Counter))
    usage = defaultdict(Counter)
    for r in data["operations"]:
        need(
            r["operator"] in ["Tj", "TJ", "'", '"', "Do"]
            and 0 <= r["operation_index"] < limits["operations_per_page"],
            "raw_operator_scope",
        )
        if "font_resource" not in r:
            continue
        p = r["page0"]
        name = r["font_resource"]
        usage[p][name] += 1
        for chunk in r["chunks"]:
            if "raw_hex" not in chunk:
                continue
            raw = bytes.fromhex(chunk["raw_hex"])
            need(len(raw) == chunk["raw_byte_length"], "raw_chunk_length")
            rawusage[p][name].update(raw)
            if (p, name) in fonts:
                for emb in fonts[(p, name)]["embedded"]:
                    if emb["sha256"] in candidate[p]:
                        rawseq[(p, emb["sha256"])].extend(raw)
    final_alias_rows = {
        r["font_sha256"]: r
        for r in data["font-parity"]
        if r.get("scope") == "whole_document_final_alias_modes"
    }
    need(set(final_alias_rows) == set(aliases), "all_final_alias_rows")
    for s, m in aliases.items():
        need(
            final_alias_rows[s]["mode_sha256"] == sorted(m)
            and final_alias_rows[s]["ambiguous"] == (len(m) > 1),
            "alias_record_exact",
        )
    applicable = mismatches = applicable_mismatches = 0
    paritypairs = set()
    fontids = set()
    for r in data["font-parity"]:
        if "font_id" in r:
            key = (r["page0"], r["font_id"])
            need(
                key not in fontids
                and idcounts[key] == r["character_uses"]
                and idsha[key] == r["sha256"],
                "per_handle_font_counts",
            )
            fontids.add(key)
            s = r["sha256"]
            p = r["page0"]
            cl = (
                "embedded_candidate_exact_bytes"
                if s in candidate[p]
                else "embedded_other_mode_exact_bytes"
                if s in embedded[p]
                else "font_data_unavailable"
                if s is None
                else "nonembedded_or_transformed_unmatched_font_bytes"
            )
            need(r["classification"] == cl, "PDFium_font_class")
        elif "comparison" in r:
            p = r["page0"]
            s = r["font_sha256"]
            left = rawseq[(p, s)]
            right = charseq[(p, s)]
            known = s in known_fonts and len(aliases[s]) <= 1
            need((p, s) not in paritypairs, "unique_parity_pair")
            paritypairs.add((p, s))
            need(
                r["raw_count"] == len(left)
                and r["PDFium_count"] == len(right)
                and r["exact_sequence_observed"] == (left == right)
                and r["known_pilot_mode"] == known
                and r["applicable_nonempty"] == (bool(left or right) and known),
                "raw_PDFium_parity",
            )
            applicable += r["applicable_nonempty"]
            mismatches += left != right
            applicable_mismatches += r["applicable_nonempty"] and left != right
    need(fontids == set(idcounts), "all_observed_font_ids")
    need(
        paritypairs == {(p, s) for p, ss in candidate.items() for s in ss},
        "all_candidate_font_parity",
    )
    pages = data["pages"]
    need(
        [p["page0"] for p in pages] == list(range(ledger["pages"]))
        and len(pages) <= limits["pages_per_document"],
        "page_coverage",
    )
    headers = matches = 0
    for p in pages:
        n = p["page0"]
        c = chars[n]
        need(
            [r["index"] for r in c] == list(range(p["character_count"]))
            and len(c) <= limits["characters_per_page"],
            "all_char_indices",
        )
        need(
            p["font_count"] == len([k for k in fontids if k[0] == n]), "page_font_count"
        )
        need(
            p["resource_font_uses"] == jsonkeys(dict(usage[n]))
            and p["resource_raw_byte_counts"]
            == jsonkeys({k: dict(v) for k, v in rawusage[n].items()}),
            "raw_resource_usage",
        )
        for key in ["MediaBox", "CropBox"]:
            need(len(p[key]) == 4 and all(math.isfinite(v) for v in p[key]), "page_box")
        need(
            type(p["pypdf_rotation"]) is int and math.isfinite(p["UserUnit"]),
            "page_rotate_unit",
        )
        form = any(
            x.get("stage") == "PDFium_path"
            and x.get("page0") == n
            and x.get("reason") == "PDFium_Form_not_traversed"
            for x in issues
        )
        rawform = any(
            x.get("stage") == "raw_operations"
            and x.get("page0") == n
            and x.get("reason") == "Form_or_unresolved_XObject_not_traversed"
            for x in issues
        )
        need(
            p["PDFium_Form_coverage_complete"] == (not form)
            and p["actual_nested_Form_coverage_complete"]
            == ("/Form" not in p["xobjects"].values() and not form and not rawform),
            "nested_coverage_not_silent",
        )
        for path in p["paths"]:
            vector_check(path)
        for col in p["columns"]:
            selected = [
                r
                for r in c
                if r["generated_flag"] == 0
                and (r["x"] < p["width"] / 2) == (col["column"] == 0)
            ]
            h = []
            for line in grouped(selected, 3):
                obs = header(line["text"], catalog)
                if obs is not None:
                    h.append({**line, **obs})
            need(h == col["header_candidates"], "independent_header_full_records")
            body = grouped(selected, 1)
            need(
                col["body_line_geometry"]
                == [{k: v for k, v in line.items() if k != "text"} for line in body],
                "body1pt_geometry",
            )
            headcounts = [
                {"baseline": line["baseline"], "text": line["text"]}
                for line in body
                if re.fullmatch(
                    r"[（(]\d{1,2}頭[）)]", re.sub(r"\s+", "", line["text"])
                )
            ]
            need(
                headcounts == col["printed_headcounts"]
                and col["payout_marker_line_count"]
                == sum("払戻金" in line["text"] for line in body),
                "structural_marker_counts",
            )
            headers += len(h)
            matches += sum(x["status"] == "matches_saved_catalog_metadata" for x in h)
    need(
        sum(len(v) for v in chars.values()) == ledger["characters"]
        and headers == ledger["header_candidates"],
        "document_char_header_counts",
    )
    return {
        "catalog_index": index,
        "parser_status": ledger["parser_status"],
        "stream_counts": counts,
        "unsupported": counts["unsupported"],
        "fontclasses": dict(fontclasses),
        "shapes": dict(shapes),
        "headers": headers,
        "matching_headers": matches,
        "pages": len(pages),
        "characters": len(data["characters"]),
        "candidate_parity_applicable": applicable,
        "candidate_parity_mismatches": mismatches,
        "applicable_bridge_mismatches": applicable_mismatches,
        "alias_ambiguous_fonts": sum(len(m) > 1 for m in aliases.values()),
        "issue_counts": {"|".join(k): v for k, v in issue_counts.items()},
        "_shape_set": unique_shapes,
    }


def capture():
    protocol = read(BASE / "protocol.json")
    need(sha(BASE / "protocol.json") == EXPECTED_PROTOCOL, "expected_main_protocol")
    paths = {
        BASE / "protocol.json",
        BASE / "pre-run-protocol-review.json",
        Path(__file__).resolve(),
        Path(__file__).with_name("test_audit.py"),
        Path(__file__).with_name("audit-design.json"),
        Path(__file__).with_name("test-validation.json"),
    }
    paths.update(ROOT / p for p in protocol["inputs_and_source_sha256"])
    paths.update(p for p in RUN.rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}, protocol[
        "runtime"
    ]["runtime_files_sha256"]


def audit():
    freeze = read(OUT / "protocol.json")
    verify(freeze["repo_bindings"], freeze["runtime_bindings"])
    need(capture()[0] == freeze["repo_bindings"], "input_set_changed")
    protocol = read(BASE / "protocol.json")
    summary = read(RUN / "summary.json")
    manifest = read(ROOT / protocol["manifest_path"])
    catalog = read(ROOT / protocol["catalog_path"])["links"]
    outlines = read(ROOT / protocol["known_outline_path"])
    known_shapes = {r["signature"] for r in outlines["records"]}
    known_fonts = {r["font_sha256"] for r in outlines["records"]}
    need(
        len(manifest) == len(summary["ledger"]) == summary["documents"] == 70,
        "full70_ledger",
    )
    need(not (RUN / "global-failure.json").exists(), "global_failure")
    need(
        summary["status"] == "COMPLETE70_INVENTORY_WITH_EXPLICIT_HOLDS"
        and summary["all_frozen_inputs_before_after_equal"] is True
        and summary["PDF_body_read"] is True
        and summary["can_adopt"] is False
        and summary["not_a_complete_payout_extraction"] is True,
        "scope_status",
    )
    for k in [
        "renders",
        "payout_pairs_generated",
        "new_labels_released",
        "teacher_or_prediction_reads",
        "ML_fits",
        "ROI_scores",
        "DB_calls",
        "HTTP_calls",
    ]:
        need(summary[k] == 0, "scope_zero:" + k)
    files = read(RUN / "files-sha256.json")
    actual = {
        str(p.relative_to(RUN))
        for p in RUN.rglob("*")
        if p.is_file() and p.name != "files-sha256.json"
    }
    need(set(files) == actual, "whole_output_manifest_closure")
    for n, s in files.items():
        need(sha(RUN / n) == s, "primary_output_file_SHA")
    before = read(RUN / "verification-before-content.json")
    need(
        before["status"] == "PASS_ALL70_FROZEN_BEFORE_PARSER_OPEN"
        and before["protocol_sha256"] == EXPECTED_PROTOCOL
        and before["raw_files"] == 70
        and before["limits"] == protocol["limits"],
        "preopen_receipt",
    )
    need(
        before["runtime"]
        == {k: protocol["runtime"][k] for k in ["python", "package_versions"]},
        "preopen_runtime",
    )
    need(
        {p.name for p in RUN.iterdir() if p.is_dir()}
        == {f"{i:03d}" for i in range(70)},
        "full70_doc_directories",
    )
    docs = []
    totals = Counter()
    classes = Counter()
    shapes = Counter()
    issues = Counter()
    unique = set()
    for i in range(70):
        d = audit_document(
            i,
            manifest[i],
            catalog[i],
            summary["ledger"][i],
            known_shapes,
            known_fonts,
            protocol["limits"],
        )
        unique.update(d.pop("_shape_set"))
        docs.append(d)
        for key in [
            "pages",
            "characters",
            "headers",
            "matching_headers",
            "unsupported",
            "candidate_parity_applicable",
            "candidate_parity_mismatches",
            "applicable_bridge_mismatches",
            "alias_ambiguous_fonts",
        ]:
            totals[key] += d[key]
        classes.update(d["fontclasses"])
        shapes.update(d["shapes"])
        issues.update(d["issue_counts"])
    need(
        summary["parser_status_counts"]
        == dict(Counter(d["parser_status"] for d in docs)),
        "global_parser_counts",
    )
    verify(freeze["repo_bindings"], freeze["runtime_bindings"])
    need(capture()[0] == freeze["repo_bindings"], "final_input_set_or_SHA_changed")
    return {
        "status": "PASS_INDEPENDENT_SAVED70_INVENTORY_AUDIT",
        "main_protocol_sha256": EXPECTED_PROTOCOL,
        "independent_protocol_sha256": sha(OUT / "protocol.json"),
        "source_sha256": sha(Path(__file__)),
        "input_bindings": len(freeze["repo_bindings"]),
        "runtime_files": len(freeze["runtime_bindings"]),
        "all_input_hashes_before_after_equal": True,
        "documents": 70,
        "parser_status_counts": summary["parser_status_counts"],
        "totals": dict(totals),
        "font_class_counts": dict(classes),
        "outline_class_counts": dict(shapes),
        "unique_emitted_geometry_signatures": len(unique),
        "unsupported_reason_counts": dict(issues),
        "documents_ledger": docs,
        "all70_future_extraction_support_false": True,
        "all70_payout_pairs_labels_renders_zero": True,
        "scope": "Saved compressed records and frozen source/protocol only; no primary code imports or new PDF-engine reads. Font/raw-byte sequences, exact CFF payloads, per-handle counts, header/body/vector geometry and all output manifests recomputed independently.",
        "limits": [
            "Underlying PDF font bytes/textstate were captured by frozen primary implementation; this audit does not perform a second PDF decode or render.",
            "Counts concern emitted observations including explicit unsupported modes, not complete semantic payout support. candidate_parity_mismatches is a diagnostic across all candidates; applicable_bridge_mismatches is restricted to nonempty known-pilot unambiguous mode. Empty or new-mode exact flags never count as certified bridges.",
            "No new monetary pairing, teacher join, labels, model fit, ROI or adoption; future extraction support remains false.",
        ],
        "PDF_engine_calls_by_auditor": 0,
        "new_renders": 0,
        "payout_pairs_generated": 0,
        "new_labels_released": 0,
        "new_model_fits": 0,
        "new_ROI_scores": 0,
        "DB_HTTP_calls": 0,
        "settings_credentials_or_rawprocessargs_reads": 0,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prepare", "run"], required=True)
    args = ap.parse_args()
    if args.phase == "prepare":
        need(not OUT.exists(), "new_independent_output")
        repo, runtime = capture()
        verify(repo, runtime)
        OUT.mkdir(parents=True)
        write(
            OUT / "protocol.json",
            {
                "status": "FROZEN_BEFORE_FIRST_INDEPENDENT_OUTPUT_AUDIT",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "repo_bindings": repo,
                "runtime_bindings": runtime,
            },
        )
        print(
            json.dumps(
                {
                    "status": "FROZEN",
                    "input_bindings": len(repo),
                    "runtime_files": len(runtime),
                }
            )
        )
        return
    try:
        result = audit()
        write(OUT / "audit.json", result)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "documents": result["documents"],
                    "totals": result["totals"],
                }
            )
        )
    except Exception as exc:
        write(
            OUT / "failure.json",
            {
                "status": "FAIL_NO_RETRY",
                "error_type": type(exc).__name__,
                "reason": str(exc)
                if isinstance(exc, ValueError)
                else "unexpected_local_audit_error",
                "source_sha256": sha(Path(__file__)),
            },
        )
        raise


if __name__ == "__main__":
    main()
