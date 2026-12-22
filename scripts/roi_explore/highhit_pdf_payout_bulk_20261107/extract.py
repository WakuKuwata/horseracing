"""Fixed saved-stream positive payout candidates; no labels or PDF engine.

Region grammar assigns provisional roles only. A numeric code certificate is
never, by itself, a horse-number or payout-role certificate. No zero is emitted.
"""

import argparse
from collections import Counter, defaultdict
from datetime import date
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import sys


ROOT = Path(__file__).resolve().parents[3]
PLAN = "docs/plan/highhit-pdf-payout-bulk-20261107.md"
SALE_PLAN = "docs/plan/highhit-pdf-payout-sale-headcount-20261107.md"
SOURCE = "scripts/roi_explore/highhit_pdf_payout_bulk_20261107/extract.py"
TEST = "scripts/roi_explore/highhit_pdf_payout_bulk_20261107/test_extract.py"
INVENTORY = "artifacts/highhit-pdf-bulk-inventory-20261107/run01/"
INVENTORY_MANIFEST_SHA = "227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993"
RAW_MANIFEST_SHA = "9067a49ad80281bdca1b4022e3110a02d3361d36ecbbd75f07ca628cf4e7627b"
LIMITS = {
    "documents": 70,
    "pages": 499,
    "scheduled_slots": 840,
    "rows_per_stream": 2500000,
    "line_bytes": 16777216,
    "stream_bytes": 536870912,
    "document_bytes": 1073741824,
    "output_bytes_per_document": 536870912,
}
VENUES = {"福島": "03", "新潟": "04", "東京": "05", "中山": "06", "中京": "07", "京都": "08"}
HEADER_RE = re.compile(
    r"(?P<month>\d{1,2})月(?P<day>\d{1,2})日.*?[（(](?P<year>20\d{2})年(?P<kai>\d{1,2})(?P<venue>福島|新潟|東京|中山|中京|京都)[）)].*?第(?P<nichime>\d{1,2})日第(?P<race>\d{1,2})競走"
)
PAIR_RE = re.compile(r"\[h([1-9]|1[0-8])\]((?:[1-9]\d{0,2}(?:[,，]\d{3})+)|(?:[1-9]\d*))円")
KINDS = {"enclosed_integer", "plain_integer", "legacy_pilot_numeric"}
ADMISSION_KEYS = {
    "catalog_index", "page0", "character_index", "font_sha256", "code", "generated_flag",
    "native_font_id", "textobject_handle_within_page", "text_object_matrix", "origin",
    "code_consensus_classification", "character_admission", "numeric_value", "signature",
    "all_candidate_scope_ids", "context_hold_reasons", "resource_assignment_to_native_object",
    "payout_role_or_race_certified",
}
INPUT_STREAMS = {"characters", "pages"}
BRIDGE_STREAMS = {"code_consensus", "character_admission", "page_proofs"}
AUX_MARKERS = ("競走回数", "出走頭数", "勝馬投票券売得金", "総入場人員")


class Held(Exception):
    """A supported saved input has an unsupported panel grammar, not a loss."""


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def supported(ok, reason):
    if not ok:
        raise Held(reason)


def exact(row, keys, reason):
    need(type(row) is dict and set(row) == set(keys), reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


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
    with path.open("xb") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
    syncdir(path.parent)


def compact(text):
    return re.sub(r"\s+", "", text)


def ordinary_unicode(code):
    # Keep compatibility/circled/superscript/fraction semantics unchanged.
    return chr(code)


def grouped_lines(records, tolerance, text_key="text"):
    """Port of pilot grouping: max-minus-min, never transitive clustering."""
    lines = []
    for row in sorted(records, key=lambda r: (-r["y"], r["x"], r["index"])):
        group = next((g for g in lines if g["baseline"] - row["y"] <= tolerance), None)
        if group is None:
            group = {"baseline": row["y"], "records": []}
            lines.append(group)
        group["records"].append(row)
    for line in lines:
        line["records"].sort(key=lambda r: (r["x"], r["index"]))
        line["text"] = "".join(r[text_key] for r in line["records"])
    return lines


def parse_header(text, catalog):
    match = HEADER_RE.search(compact(text))
    if match is None:
        return None
    values = {k: v if k == "venue" else int(v) for k, v in match.groupdict().items()}
    try:
        observed_date = date(values["year"], values["month"], values["day"]).isoformat()
    except ValueError as exc:
        raise Held("invalid_calendar_header") from exc
    supported(observed_date == catalog["date_from_local_race_metadata"], "header_date_catalog_mismatch")
    supported(all(values[k] == catalog[v] for k, v in (("venue", "venue_japanese"), ("kai", "kai"), ("nichime", "nichime"))), "header_meeting_catalog_mismatch")
    supported(1 <= values["race"] <= 12, "header_race_range")
    return {**values, "race_date": observed_date, "venue_code": VENUES[values["venue"]],
            "race_id": f"{values['year']:04d}{VENUES[values['venue']]}{values['kai']:02d}{values['nichime']:02d}{values['race']:02d}",
            "printed_header": text, "program_annotation_remapped": False}


def trace(row):
    return {k: row[k] for k in ("page0", "index", "font_sha256", "code", "generated_flag", "origin", "signature", "kind", "numeric_value", "admission", "scope_ids")}


def adapt_characters(index, characters, codes, admissions, proofs):
    """Join strict instance admission; no role or fallback from a target raw code."""
    code_by_key = {}
    target = set()
    for row in codes:
        need(row["catalog_index"] == index and row["payout_role_or_race_certified"] is False, "code_scope")
        key = row["page0"], row["font_sha256"], row["code"]
        need(key not in code_by_key, "duplicate_code_consensus")
        code_by_key[key] = row
        target.add(row["font_sha256"])
    admitted = {}
    for row in admissions:
        exact(row, ADMISSION_KEYS, "character_admission_schema")
        key = row["page0"], row["character_index"]
        need(row["catalog_index"] == index and key not in admitted and row["payout_role_or_race_certified"] is False, "admission_scope_duplicate")
        admitted[key] = row
        target.add(row["font_sha256"])
    pages = {p["page0"]: p for p in proofs}
    need(len(pages) == len(proofs), "duplicate_page_proof")
    result, used = [], set()
    for row in characters:
        page, ident = row["page0"], row["index"]
        need(page in pages and type(ident) is int and ident >= 0, "character_page_index")
        need(type(row["unicode"]) is int and type(row["generated_flag"]) is int, "character_integer_types")
        need(all(type(row[k]) in (int, float) and math.isfinite(row[k]) for k in ("x", "y")), "character_finite_origin")
        value = {"page0": page, "index": ident, "font_sha256": row["font_sha256"], "code": row["unicode"],
                 "generated_flag": row["generated_flag"], "origin": [row["x"], row["y"]], "x": row["x"], "y": row["y"],
                 "signature": None, "kind": None, "numeric_value": None, "scope_ids": [],
                 "admission": "ORDINARY_UNICODE_NOT_NUMERIC_BRIDGE", "text": "", "role_assigned": False}
        if row["font_sha256"] in target:
            key = page, ident
            need(key in admitted, "target_instance_missing_admission")
            bound = admitted[key]
            used.add(key)
            need(canonical([bound["font_sha256"], bound["code"], bound["generated_flag"], bound["origin"], bound["native_font_id"], bound["text_object_matrix"], bound["textobject_handle_within_page"]]) == canonical([row["font_sha256"], row["unicode"], row["generated_flag"], [row["x"], row["y"]], row["font_id_within_page"], row["text_object_matrix"], row["text_object_handle_within_page"]]), "admission_character_backlink")
            value.update(admission=bound["character_admission"], signature=bound["signature"], scope_ids=bound["all_candidate_scope_ids"])
            code = code_by_key.get((page, row["font_sha256"], row["unicode"]))
            if bound["character_admission"] == "NUMERIC_MEANING_CANDIDATE":
                need(code is not None and code["classification"] == "NUMERIC_MEANING_CANDIDATE" and not bound["context_hold_reasons"], "numeric_instance_without_code")
                number, kind = bound["numeric_value"], code["kind"]
                need(type(number) is int and number > 0 and kind in KINDS and code["numeric_value"] == number and code["signature"] == bound["signature"], "numeric_kind_value_parity")
                value.update(kind=kind, numeric_value=number)
                value["text"] = str(number) if kind == "plain_integer" else f"[number:{kind}:{number}]"
            else:
                need(bound["numeric_value"] is None, "held_or_nonnum_has_value")
                value["text"] = "[unresolved-authenticated-code]"
        else:
            code = row["unicode"]
            if row["generated_flag"] == 1 and code in (9, 10, 13, 32):
                value["text"] = chr(code)
                value["admission"] = "GENERATED_WHITESPACE_ONLY"
            elif row["generated_flag"] == 0 and 32 <= code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF:
                value["text"] = ordinary_unicode(code)
            else:
                value["text"] = "[unresolved-ordinary-code]"
                value["admission"] = "HELD"
        result.append(value)
    need(used == set(admitted), "admission_unused_or_missing_character")
    return result


def table_upper_border(segments, base, header_y, n_y, width, column):
    candidates = []
    for segment in segments:
        first, second = segment["start"], segment["end"]
        left, right = sorted((first[0], second[0]))
        y = (first[1] + second[1]) / 2
        inside = 0 <= left <= right < width / 2 if column == 0 else width / 2 <= left <= right <= width
        if abs(first[1] - second[1]) <= .01 and right - left >= 350 and abs(left - base) <= 2 and inside and n_y < y < header_y - 10:
            candidates.append({**segment, "left": left, "right": right, "actual_segment_y": y})
    supported(candidates, "no_fixed_role_actual_horizontal_table_border")
    return max(r["actual_segment_y"] for r in candidates), candidates


def field_numbers(records, base, upper_y, n_y):
    selected = [r for r in records if base + 8 <= r["x"] <= base + 18 and n_y + 1 < r["y"] < upper_y - 1]
    selected = [r for r in selected if not (r["admission"] == "GENERATED_WHITESPACE_ONLY")]
    supported(selected, "empty_field_number_strip")
    numbers = []
    for line in grouped_lines(selected, .1):
        supported(all(re.fullmatch(r"[0-9]", r["text"]) is not None and r["kind"] in (None, "plain_integer") for r in line["records"]), "unknown_or_role_ambiguous_field_number")
        supported(re.fullmatch(r"[1-9]|1[0-8]", line["text"]) is not None, "invalid_complete_field_number_row")
        numbers.append(int(line["text"]))
    supported(1 <= len(numbers) <= 18 and len(set(numbers)) == len(numbers), "duplicate_or_invalid_field_strip_count")
    return numbers, selected


def horse_region_text(records):
    """Only this named payout region may assign enclosed/legacy horse roles."""
    output = []
    for row in records:
        if row["kind"] in {"enclosed_integer", "legacy_pilot_numeric"}:
            supported(row["admission"] == "NUMERIC_MEANING_CANDIDATE" and 1 <= row["numeric_value"] <= 18, "invalid_payout_horse_role")
            output.append(f"[h{row['numeric_value']}]")
        else:
            output.append(row["text"])
    return "".join(output)


def parse_pair_part(text, field, counts):
    matches = list(PAIR_RE.finditer(text))
    supported(len(matches) in counts and "".join(m.group(0) for m in matches) == text, "incomplete_exact_horse_yen_pairs")
    result = []
    for match in matches:
        horse = int(match.group(1))
        money = int(match.group(2).replace(",", "").replace("，", ""))
        supported(horse in field and money >= 100 and money % 10 == 0, "invalid_member_or_100yen_unit_payout")
        result.append({"horse_number": horse, "payout_yen": money, "stake_yen": 100})
    supported(len({r["horse_number"] for r in result}) == len(result), "duplicate_payout_horse")
    return result


def payout_pairs(records, field, n_baseline):
    ordered = sorted(records, key=lambda r: r["index"])
    normal = "".join(r["text"] for r in ordered)
    marker = "払戻金・給付金"
    supported(normal.count(marker) == 1, "not_one_payout_marker")
    start = normal.index(marker)
    end = normal.find("枠連", start + len(marker))
    supported(end >= 0, "missing_next_frozen_bet_label_wakuren")
    # Offset bookkeeping is on unnormalized strings, then grammar whitespace is removed.
    cursor, region = 0, []
    for row in ordered:
        last = cursor + len(row["text"])
        if last > start + len(marker) and cursor < end:
            supported(cursor >= start + len(marker) and last <= end, "payout_region_splits_character_token")
            region.append(row)
        cursor = last
    supported(region and all(r["y"] < n_baseline + 1 for r in region), "payout_not_below_field_table")
    tokens = [compact(horse_region_text([row])) for row in region]
    text = "".join(tokens)
    supported(not any(marker in text for marker in ("特払", "返還", "不成立")), "unsupported_special_payment_refund_or_no_result")
    supported(not any(marker in text for marker in ("発売なし", "発売せず", "発売しない")), "PLACE_NOT_SOLD_OBSERVED_NOT_NORMAL_PAIRS")
    supported(text.startswith("単勝") and text.count("単勝") == text.count("複勝") == 1, "normal_first_payout_labels_incomplete")
    win, place = text[len("単勝"):].split("複勝", 1)
    wins = parse_pair_part(win, field, {1})
    places = parse_pair_part(place, field, {2, 3})
    supported(wins[0]["horse_number"] in {r["horse_number"] for r in places}, "win_horse_missing_from_normal_place")
    for part, offset, pairs in ((win, len("単勝"), wins), (place, len("単勝") + len(win) + len("複勝"), places)):
        for match, pair in zip(PAIR_RE.finditer(part), pairs, strict=True):
            start, end = offset + match.start(), offset + match.end()
            cursor, selected = 0, []
            for row, token in zip(region, tokens, strict=True):
                if cursor < end and cursor + len(token) > start:
                    selected.append(row)
                cursor += len(token)
            supported(selected and selected[0]["kind"] in {"enclosed_integer", "legacy_pilot_numeric"}, "payout_pair_missing_explicit_horse_role_trace")
            pair.update(characters=[trace(r) for r in selected],
                        horse_role_evidence="new_region_grammar_provisional_not_inherited_font_role",
                        original_image_QA_pending=True, fullfield_join_pending=True)
    return {"win": wins, "place": places, "observed_normal_place_pair_count": len(places),
            "normal_prefix_fully_consumed": True, "first_row_provisional_role_text": text,
            "region_characters": [trace(r) for r in region],
            "region_bounds": [min(r["x"] for r in region), min(r["y"] for r in region), max(r["x"] for r in region), max(r["y"] for r in region)],
            "next_bet_label": "枠連", "provisional_role_grammar": "exact_WIN1_PLACE2or3_before_wakuren",
            "sale_start_headcount": None, "k_asof_prediction_proven": False}


def panel_extract(records, page, column, catalog, stored_column):
    visible = [r for r in records if r["admission"] != "GENERATED_WHITESPACE_ONLY"]
    header_lines = grouped_lines(visible, 3.)
    headers = [(line, parse_header(line["text"], catalog)) for line in header_lines]
    headers = [(line, header) for line, header in headers if header is not None]
    supported(len(headers) == 1, "not_exactly_one_supported_header")
    line, header = headers[0]
    observed = stored_column["header_candidates"]
    need(len(observed) == 1 and observed[0]["status"] == "matches_saved_catalog_metadata", "stored_header_not_one_catalog_match")
    need(canonical(observed[0]["observed"]) == canonical({k: header[k] for k in ("year", "month", "day", "kai", "venue", "nichime", "race")}), "observed_header_reconstruction_disagrees")
    base = min(r["x"] for r in line["records"])
    lines = grouped_lines(visible, 1.)
    n_lines = []
    for item in lines:
        match = re.fullmatch(r"[（(](\d{1,2})頭[）)]", compact(item["text"]))
        if match:
            n_lines.append((item, int(match.group(1))))
    supported(len(n_lines) == 1 and 1 <= n_lines[0][1] <= 18, "not_one_printed_headcount")
    n_line, printed_n = n_lines[0]
    segments = [{"object_index": p["object_index"], "object_matrix": p["object_matrix"], **s} for p in page["paths"] for s in p["line_segments"]]
    upper, borders = table_upper_border(segments, base, line["baseline"], n_line["baseline"], page["width"], column)
    field, strip = field_numbers(visible, base, upper, n_line["baseline"])
    raw_text = compact("".join(r["text"] for r in sorted(visible, key=lambda r: r["index"])))
    program = re.findall(r"番組第(\d{1,2})競走を順序変更", raw_text)
    supported(len(program) <= 1, "ambiguous_program_order_annotation")
    common = {**header, "page0": page["page0"], "column": column, "printed_headcount": printed_n,
              "observed_field_strip_count": len(field), "field_horse_numbers": field,
              "printed_count_matches_strip": printed_n == len(field), "printed_count_semantics_confirmed": False,
              "actual_started_headcount": None, "nonstarter_statuses_verified": False,
              "program_race_number_annotation": int(program[0]) if program else None,
              "all_rank_ties_verified_absent": False, "fullfield_join_pending": True, "original_image_QA_pending": True,
              "table_upper_actual_segment_y": upper, "table_border_candidates": borders,
              "field_number_characters": [trace(r) for r in strip], "header_characters": [trace(r) for r in line["records"]],
              "number_strip_x": [base + 8, base + 18], "number_strip_y_exclusive": [n_line["baseline"] + 1, upper - 1]}
    if "同着" in raw_text:
        return {**common, "status": "EXCLUDED_DEAD_HEAT", "reasons": ["explicit_any_rank_dead_heat_annotation"], "positive_pairs": None}
    pay = payout_pairs(visible, set(field), n_line["baseline"])
    return {**common, "status": "POSITIVE_CANDIDATES_ONLY", "reasons": [], "positive_pairs": pay}


def process_document(index, catalog, characters, pages, codes, admissions, proofs, cancelled_evidence):
    need(type(index) is int and 0 <= index < 70, "catalog_index")
    if index == 53:
        need(catalog["venue_japanese"] == "京都" and catalog["kai"] == 6 and catalog["nichime"] == 1 and catalog["date_from_local_race_metadata"] == "2024-11-02", "cancelled_document_identity")
    need([p["page0"] for p in pages] == list(range(len(pages))) and len(pages) in (7, 8), "fixed_7_or_8_page_document")
    need([p["page0"] for p in proofs] == list(range(len(pages))), "bridge_all_page_coverage")
    adapted = adapt_characters(index, characters, codes, admissions, proofs)
    by_page = defaultdict(list)
    for row in adapted:
        by_page[row["page0"]].append(row)
    panels, auxiliary = [], []
    stored_races = [head["observed"]["race"] for page in pages for column in page["columns"] for head in column["header_candidates"]]
    expected_races = set(range(1, 13)) - ({8} if index == 53 else set())
    need(len(stored_races) == len(set(stored_races)) and set(stored_races) == expected_races, "stored_printed_race_unique_complete_set")
    for page, proof in zip(pages, proofs, strict=True):
        page0 = page["page0"]
        need(proof["catalog_index"] == index and page["character_count"] == len(by_page[page0]), "page_character_count_or_scope")
        geometry = proof["page_geometry_and_coverage"]
        need(all(canonical(geometry[k]) == canonical(page[k]) for k in geometry), "page_geometry_backlink")
        need(len(page["columns"]) == 2 and [r["column"] for r in page["columns"]] == [0, 1], "page_columns_schema")
        page_text = compact("".join(r["text"] for r in sorted(by_page[page0], key=lambda r: r["index"])))
        auxiliary_marker = all(marker in page_text for marker in AUX_MARKERS)
        no_race_or_pay = all(not c["header_candidates"] and not c["payout_marker_line_count"] for c in page["columns"])
        for column in (0, 1):
            records = [r for r in by_page[page0] if (r["x"] < page["width"] / 2) == (column == 0)]
            raw_text = compact("".join(r["text"] for r in sorted(records, key=lambda r: r["index"])))
            stored = page["columns"][column]
            if page0 >= 6:
                status = "AUXILIARY_STRUCTURAL_ONLY" if no_race_or_pay and auxiliary_marker else "HELD_AUXILIARY_STRUCTURE"
                auxiliary.append({"catalog_index": index, "page0": page0, "column": column, "status": status,
                                  "positive_auxiliary_page_marker_observed": auxiliary_marker, "all_columns_no_header_or_payout": no_race_or_pay,
                                  "reasons": [] if status.startswith("AUXILIARY") else ["auxiliary_not_positively_identified"], "labels_released": 0})
                continue
            slot = page0 * 2 + column + 1
            common = {"catalog_index": index, "physical_panel_slot": slot, "page0": page0, "column": column,
                      "labels_released": 0, "zero_labels_generated": 0, "can_adopt": False}
            if (index, slot) == (53, 8):
                need(cancelled_evidence is True, "required_two_reader_cancellation_evidence")
                supported_cancel = not stored["header_candidates"] and stored["payout_marker_line_count"] == 0 and "競走の中止" in raw_text
                panels.append({**common, "status": "CANCELLED_NO_RACE" if supported_cancel else "HELD",
                               "reasons": [] if supported_cancel else ["cancelled_notice_saved_structure_not_confirmed"],
                               "planned_entry_count_from_frozen_image_QA": 13, "planned_entries_are_started": False,
                               "actual_started_headcount": None, "positive_pairs": None, "race": 8})
                continue
            try:
                supported(not proof["page_hold_reasons"], "bridge_page_context_held")
                result = panel_extract(records, page, column, catalog, stored)
                panels.append({**common, **result})
            except Held as exc:
                panels.append({**common, "status": "HELD", "reasons": [str(exc)], "positive_pairs": None,
                               "ordinary_header_observed": bool(stored["header_candidates"]),
                               "printed_race_from_stored_header": stored["header_candidates"][0]["observed"]["race"] if len(stored["header_candidates"]) == 1 else None})
    need(len(panels) == 12 and [r["physical_panel_slot"] for r in panels] == list(range(1, 13)), "all12_slots_accounted")
    return {"catalog_index": index, "adapter": adapted, "panels": panels, "auxiliary": auxiliary,
            "status": "ACCOUNTED_NOT_LABEL_QUALIFIED", "pages": len(pages),
            "ordinary_printed_headers_observed": len(stored_races), "labels_released": 0}


def safe(name, pdf_hash_only=False):
    need(type(name) is str and not Path(name).is_absolute() and name.startswith(("artifacts/highhit-", "scripts/roi_explore/highhit_pdf_", "docs/plan/highhit-pdf-")), "input_path_scope")
    path = ROOT / name
    need(path.resolve().is_relative_to(ROOT) and path.is_file() and not path.is_symlink(), "input_path_file")
    need(path.suffix.lower() != ".pdf" or (pdf_hash_only and name.startswith(("artifacts/highhit-place-pdf-acquisition-20261107/raw/", "artifacts/highhit-place-pdf-pilot-20261107/raw/"))), "PDF_hash_only_no_decode")
    return path


class Frozen:
    def __init__(self, bindings):
        need(type(bindings) is dict and bindings, "nonempty_bindings")
        self.bindings = bindings
        self.used = set()
        self.check()

    def check(self):
        for name, expected in self.bindings.items():
            need(type(expected) is str and re.fullmatch(r"[0-9a-f]{64}", expected) is not None, "SHA_schema")
            need(sha(safe(name, pdf_hash_only=True)) == expected, "frozen_input_changed:" + name)

    def path(self, name):
        need(name in self.bindings, "unbound_input:" + name)
        self.used.add(name)
        return safe(name)

    def read(self, name):
        return json.loads(self.path(name).read_bytes())


def runtime_check(runtime):
    exact(runtime, {"python", "package_versions", "runtime_files_sha256"}, "runtime_schema")
    need(runtime["python"] == platform.python_version(), "runtime_python")
    need(runtime["package_versions"] == {name: version(name) for name in ("pypdf", "pypdfium2", "fonttools", "Pillow")}, "runtime_versions")
    bindings = runtime["runtime_files_sha256"]
    need(type(bindings) is dict and len(bindings) == 591 and str(Path(sys.executable).resolve()) in bindings, "runtime591_executable")
    for name, expected in bindings.items():
        path = Path(name)
        need(path.is_absolute() and path.is_file() and path.suffix.lower() != ".pdf", "runtime_file_scope")
        need(sha(path) == expected, "runtime_file_changed")


def closure(directory, manifest):
    need(directory.is_dir() and not directory.is_symlink(), "frozen_directory")
    paths = list(directory.rglob("*"))
    need(not any(p.is_symlink() for p in paths), "frozen_directory_symlink")
    need(all(p.is_file() or p.is_dir() for p in paths), "frozen_directory_special")
    need({str(p.relative_to(directory)) for p in paths if p.is_file()} == set(manifest) | {"files-sha256.json"}, "frozen_directory_exact_manifest")
    need(not (directory / "global-failure.json").exists(), "frozen_directory_failure_marker")


def verify_cancelled(files, paths):
    exact(paths, {"parent_path", "independent_path", "image_path"}, "cancelled_evidence_schema")
    parent, independent = files.read(paths["parent_path"]), files.read(paths["independent_path"])
    image_sha = sha(files.path(paths["image_path"]))
    focused = independent["focused_readings"]["053-page04.png"]
    right = focused["right_panel"]
    need(focused["meeting"] == {"year": 2024, "venue": "京都", "kai": 6, "nichime": 1, "date": "2024-11-02"}, "cancelled_independent_meeting")
    need(right["printed_race"] == 8 and right["kind"] == "whole_race_cancelled_notice_not_ordinary_results" and right["listed_entry_rows"] == 13 and right["official_WIN_PLACE_payout_section_visible"] is False and right["do_not_treat_listed_entries_as_started_losing_labels"] is True, "cancelled_independent_disposition")
    rows = [r for r in parent["structural_observations"] if r["document_index"] == 53]
    need(len(rows) == 1 and rows[0]["right_column_race_number"] == 8 and rows[0]["right_column_status_read_from_original_image"] == "race cancelled" and rows[0]["ordinary_result_or_win_place_payout_table_for_cancelled_race"] is False, "cancelled_parent_disposition")
    pimages = [r for r in parent["images"] if r["file"] == "053-page04.png"]
    iimages = [r for r in independent["images"] if r["path"].endswith("/053-page04.png")]
    need(len(pimages) == len(iimages) == 1 and pimages[0]["sha256"] == iimages[0]["sha256"] == image_sha, "cancelled_two_reader_image_SHA")
    return True


def verify_inputs(protocol):
    exact(protocol, {"schema_version", "documents", "catalog_path", "inventory_manifest_path", "raw_manifest_path", "bridge_protocol_path", "bridge_audit_path", "bridge_output_root", "cancellation", "auxiliary_heading_evidence", "runtime", "limits", "inputs_and_source_sha256"}, "protocol_schema")
    need(type(protocol["schema_version"]) is int and protocol["schema_version"] == 1 and canonical(protocol["limits"]) == canonical(LIMITS), "frozen_schema_and_limits")
    files = Frozen(protocol["inputs_and_source_sha256"])
    for name in (SOURCE, TEST, PLAN, SALE_PLAN):
        need(name in files.bindings, "source_test_plan_unbound")
    runtime_check(protocol["runtime"])
    manifest = files.read(protocol["inventory_manifest_path"])
    need(files.bindings[protocol["inventory_manifest_path"]] == INVENTORY_MANIFEST_SHA and len(manifest) == 702, "inventory_manifest_anchor")
    for name, expected in manifest.items():
        need(files.bindings.get(INVENTORY + name) == expected, "inventory703_closure_binding")
    closure(ROOT / INVENTORY, manifest)
    raw = files.read(protocol["raw_manifest_path"])
    need(files.bindings[protocol["raw_manifest_path"]] == RAW_MANIFEST_SHA, "raw70_manifest_anchor")
    need([r["catalog_index"] for r in raw] == list(range(70)) and len({r["raw_path"] for r in raw}) == 70, "raw70_exact_coverage")
    catalog = files.read(protocol["catalog_path"])["links"]
    need(len(catalog) == 70, "catalog70")
    for index, row in enumerate(raw):
        need(row["href"] == catalog[index]["candidate_pdf_url"] and files.bindings.get(row["raw_path"]) == row["file"]["sha256"], "raw_catalog_SHA")
        need(type(row["file"]["size_bytes"]) is int and safe(row["raw_path"], pdf_hash_only=True).stat().st_size == row["file"]["size_bytes"], "raw_size")
    bridge_protocol = files.read(protocol["bridge_protocol_path"])
    audit = files.read(protocol["bridge_audit_path"])
    need(audit["status"] == "PASS_INDEPENDENT_SAVED70_SCOPED_CODE_BRIDGE" and audit["primary_protocol_sha256"] == files.bindings[protocol["bridge_protocol_path"]] and audit["all_bound_input_output_SHA_before_after_equal"] is True, "audited_bridge_required")
    need(audit["documents"] == 70 and audit["pages"] == 499 and audit["payout_roles_certified"] == audit["training_rows_promoted"] == 0 and audit["can_adopt"] is False, "bridge_audit_scope")
    output = protocol["bridge_output_root"].rstrip("/")
    need(output.startswith("artifacts/highhit-pdf-scoped-code-bridge-20261107/"), "bridge_output_scope")
    bridge_manifest = files.read(output + "/files-sha256.json")
    need(len(bridge_manifest) == 492, "bridge_manifest492")
    closure(ROOT / output, bridge_manifest)
    for name, expected in bridge_manifest.items():
        full = output + "/" + name
        need(files.bindings.get(full) == audit["files_sha256"].get(full) == expected, "bridge_output_audit_binding")
    for name, expected in bridge_protocol["inputs_and_source_sha256"].items():
        if name in files.bindings:
            need(files.bindings[name] == expected, "bridge_original_input_disagreement")
    documents = protocol["documents"]
    need([d["catalog_index"] for d in documents] == list(range(70)), "protocol_documents70")
    for index, doc in enumerate(documents):
        exact(doc, {"catalog_index", "source_streams", "source_stream_manifest_path", "bridge_streams", "bridge_stream_manifest_path"}, "document_schema")
        need(set(doc["source_streams"]) == INPUT_STREAMS and set(doc["bridge_streams"]) == BRIDGE_STREAMS, "document_stream_roles")
        need(doc["source_stream_manifest_path"] == f"{INVENTORY}{index:03d}/stream-manifest.json" and doc["bridge_stream_manifest_path"] == f"{output}/{index:03d}/stream-manifest.json", "document_canonical_manifest")
        for kind, name in doc["source_streams"].items():
            need(name == f"{INVENTORY}{index:03d}/{kind}.jsonl.gz", "source_stream_canonical_index")
        for kind, name in doc["bridge_streams"].items():
            need(name == f"{output}/{index:03d}/{kind}.jsonl.gz", "bridge_stream_canonical_index")
    cancelled = verify_cancelled(files, protocol["cancellation"])
    heading_paths = protocol["auxiliary_heading_evidence"]
    exact(heading_paths, {"parent_path", "independent_path"}, "heading_evidence_roles")
    heading = files.read(heading_paths["parent_path"])
    need(heading["status"] == "PRIOR_FROZEN_REPRESENTATIVE_HEADING_LITERALS_ONLY" and heading["aggregate_page_required_literals"] == list(AUX_MARKERS), "heading_witness_literal_contract")
    for name, expected in heading["image_sha256"].items():
        need(files.bindings.get(name) == expected, "heading_witness_image_binding")
    other = files.read(heading_paths["independent_path"])
    need(other["status"] == "PASS_LIMITED_VISUAL_HEADING_LITERALS_FROM_FIXED_IMAGES" and other["parent_witness_sha256"] == files.bindings[heading_paths["parent_path"]], "independent_heading_witness")
    need(other["aggregate_page_required_literals_confirmed"] == list(AUX_MARKERS) and other["agreement_with_parent_heading_witness"] is True and other["source_images_before_after_sha_equal"] is True, "independent_heading_literal_contract")
    witnessed_images = {}
    for row in other["images"]:
        path = Path(row["image_path"]).resolve()
        need(path.is_relative_to(ROOT), "heading_image_scope")
        witnessed_images[str(path.relative_to(ROOT))] = row["image_sha256"]
    need(witnessed_images == heading["image_sha256"] and len(witnessed_images) == 4, "two_reader_heading_images")
    return files, catalog, cancelled, manifest, bridge_manifest


def read_stream(files, name, metadata, document_bytes):
    need(files.bindings.get(name) == metadata["compressed_sha256"], "stream_compressed_manifest_binding")
    h = hashlib.sha256()
    size = count = 0
    rows = []
    with gzip.open(files.path(name), "rb") as f:
        while data := f.readline(LIMITS["line_bytes"] + 1):
            count += 1
            size += len(data)
            need(len(data) <= LIMITS["line_bytes"] and count <= LIMITS["rows_per_stream"] and size <= LIMITS["stream_bytes"] and document_bytes[0] + size <= LIMITS["document_bytes"], "stream_or_document_cap_no_truncation")
            h.update(data)
            rows.append(json.loads(data))
    need((count, size, h.hexdigest()) == (metadata["records"], metadata["uncompressed_bytes"], metadata["uncompressed_sha256"]), "stream_full_content_accounting")
    document_bytes[0] += size
    return rows


def write_stream(path, rows, budget):
    h = hashlib.sha256()
    size = count = 0
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            for row in rows:
                data = canonical(row) + b"\n"
                count += 1
                size += len(data)
                need(len(data) <= LIMITS["line_bytes"] and count <= LIMITS["rows_per_stream"] and size <= LIMITS["stream_bytes"] and budget[0] + size <= LIMITS["output_bytes_per_document"], "output_cap_no_truncation")
                f.write(data)
                h.update(data)
        raw.flush()
        os.fsync(raw.fileno())
    syncdir(path.parent)
    budget[0] += size
    return {"compressed_sha256": sha(path), "records": count, "uncompressed_bytes": size, "uncompressed_sha256": h.hexdigest()}


def run(protocol_path, out):
    need(not out.exists(), "exclusive_new_output")
    protocol_bytes = protocol_path.read_bytes()
    initial = hashlib.sha256(protocol_bytes).hexdigest()
    protocol = json.loads(protocol_bytes)
    files, catalog, cancelled, inventory_manifest, bridge_manifest = verify_inputs(protocol)
    need(sha(protocol_path) == initial, "protocol_changed_before_data")
    out.mkdir(parents=True)
    save(out / "verification-before-data.json", {"status": "PASS_FROZEN_BEFORE_CANDIDATE_EXTRACTION", "protocol_sha256": initial, "limits": LIMITS,
                                              "runtime_verified": True, "all_bound_input_SHA_equal": True, "labels_released": 0})
    ledger, all_panels = [], []
    for doc in protocol["documents"]:
        index = doc["catalog_index"]
        sm = files.read(doc["source_stream_manifest_path"])
        bm = files.read(doc["bridge_stream_manifest_path"])
        budget = [0]
        source = {k: read_stream(files, name, sm[k + ".jsonl.gz"], budget) for k, name in doc["source_streams"].items()}
        bridge = {k: read_stream(files, name, bm[k + ".jsonl.gz"], budget) for k, name in doc["bridge_streams"].items()}
        result = process_document(index, catalog[index], source["characters"], source["pages"], bridge["code_consensus"], bridge["character_admission"], bridge["page_proofs"], cancelled)
        directory = out / f"{index:03d}"
        directory.mkdir()
        output_budget = [0]
        streams = {kind + ".jsonl.gz": write_stream(directory / (kind + ".jsonl.gz"), result[kind], output_budget) for kind in ("adapter", "panels", "auxiliary")}
        summary = {k: v for k, v in result.items() if k not in {"adapter", "panels", "auxiliary"}}
        summary.update(protocol_sha256=initial, status_counts=dict(Counter(r["status"] for r in result["panels"])), positive_pairs_are_not_labels=True,
                       positive_pair_count=sum(len(r["positive_pairs"][kind]) for r in result["panels"] if r["positive_pairs"] for kind in ("win", "place")))
        save(directory / "summary.json", summary)
        save(directory / "stream-manifest.json", streams)
        ledger.append(summary)
        all_panels.extend(result["panels"])
    need(len(all_panels) == 840 and sum(r["pages"] for r in ledger) == 499 and sum(r["ordinary_printed_headers_observed"] for r in ledger) == 839, "global840slots499pages839headers")
    summary = {"status": "COMPLETED70_POSITIVE_CANDIDATE_ACCOUNTING_NOT_LABEL_RELEASE", "documents": 70, "pages": 499, "scheduled_slots": 840,
               "ordinary_reference_headers": 839, "status_counts": dict(Counter(r["status"] for r in all_panels)), "ledger": ledger,
               "protocol_sha256": initial, "printed_headcount_is_not_started_or_sale_start": True,
               "place_count_is_observed_not_inferred_from_final_n": True, "fullfield_join_pending": True, "original_image_QA_pending": True,
               "all_rank_ties_complete_audit_pending": True, "positive_pairs_are_not_labels": True,
               "PDF_engine_calls": 0, "PDF_content_decodes": 0, "HTTP_calls": 0, "DB_calls": 0,
               "zero_labels_generated": 0, "labels_released": 0, "ML_fits": 0, "ROI_scores": 0, "can_adopt": False}
    files.check()
    runtime_check(protocol["runtime"])
    closure(ROOT / INVENTORY, inventory_manifest)
    closure(ROOT / protocol["bridge_output_root"], bridge_manifest)
    need(sha(protocol_path) == initial, "protocol_changed_before_publish")
    summary["all_bound_input_SHA_before_after_equal"] = True
    save(out / "summary.json", summary)
    save(out / "files-sha256.json", {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    return {"status": summary["status"], "documents": 70, "scheduled_slots": 840, "labels_released": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    existed = args.out.exists()
    try:
        result = run(args.protocol, args.out)
    except Exception as exc:
        if not existed and args.out.is_dir() and not (args.out / "global-failure.json").exists():
            save(args.out / "global-failure.json", {"status": "GLOBAL_STOP_NO_AUTOMATIC_RETRY", "exception_type": type(exc).__name__, "partial_prefix_is_not_success": True, "retry_authorized": False})
        raise
    print(json.dumps(result))


if __name__ == "__main__":
    main()
