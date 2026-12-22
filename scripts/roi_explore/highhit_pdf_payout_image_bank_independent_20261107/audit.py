"""Independent saved-PNG audit. No primary import, PDF engine, OCR or labels.

Actual executions require an explicit frozen input closure and new private output.
Only aggregate status/error class/phase is printed; details stay in private files.
"""

import argparse
import gzip
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import platform
import struct
import sys
import traceback

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin


ROOT = Path(__file__).resolve().parents[3]
PREFIX = "artifacts/highhit-pdf-payout-image-bank-independent-20261107/"
SOURCE = "scripts/roi_explore/highhit_pdf_payout_image_bank_independent_20261107/audit.py"
TEST = "scripts/roi_explore/highhit_pdf_payout_image_bank_independent_20261107/test_audit.py"
RAW_SHA = "9067a49ad80281bdca1b4022e3110a02d3361d36ecbbd75f07ca628cf4e7627b"
INVENTORY_SHA = "227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993"
LIMITS = {"repository_files": 6000, "runtime_files": 591, "output_files": 4000,
          "documents": 70, "metadata_pages": 499, "fullpages": 420, "cards": 840,
          "indices": 105, "reading_sheets": 840, "private_columns": 19,
          "PNG_pixels": 50000000, "PNG_bytes": 50000000,
          "line_bytes": 16777216, "stream_bytes": 134217728, "JSON_bytes": 67108864}
KEYS = {"schema_version", "primary_run", "primary_protocol_path", "audit_design_path",
        "source_review_path", "runtime", "limits", "inputs_and_source_sha256"}
RENDER = {"scale": 3.0, "rotation": 0, "crop": [0, 0, 0, 0],
          "fill_color": [255, 255, 255, 255], "may_draw_forms": False,
          "grayscale": False, "optimize_mode": None, "draw_annots": True,
          "no_smoothtext": False, "no_smoothimage": False, "no_smoothpath": False,
          "force_halftone": False, "limit_image_cache": False, "rev_byteorder": False,
          "prefer_bgrx": False, "maybe_alpha": False, "extra_flags": 0,
          "force_bitmap_format": None, "color_scheme": None, "fill_to_stroke": False}
FONT = {"method": "ImageFont.load_default", "size": 18, "external_font_files": False}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def equal(a, b, reason):
    if type(a) is set and type(b) is set:
        a, b = sorted(a), sorted(b)
    check(canonical(a) == canonical(b), reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Frozen:
    def __init__(self, values):
        check(type(values) is dict and 0 < len(values) <= LIMITS["repository_files"], "binding_count")
        self.values = values

    def path(self, name, hash_only=False):
        check(type(name) is str and not Path(name).is_absolute() and name.startswith(("artifacts/highhit-", "scripts/roi_explore/highhit_pdf_", "docs/plan/highhit-pdf-")), "input_scope")
        p = ROOT / name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT), "input_file_scope")
        check(name in self.values, "unbound_input")
        check(p.suffix.lower() != ".pdf" or hash_only, "PDF_open_forbidden")
        return p

    def verify(self):
        for name, expected in self.values.items():
            check(type(expected) is str and len(expected) == 64, "SHA_schema")
            check(sha(self.path(name, True)) == expected, "frozen_input_changed")

    def read(self, name):
        p = self.path(name)
        check(p.stat().st_size <= LIMITS["JSON_bytes"], "JSON_cap")
        return json.loads(p.read_bytes())


def runtime_verify(runtime):
    equal(sorted(runtime), ["package_versions", "python", "runtime_files_sha256"], "runtime_keys")
    check(runtime["python"] == platform.python_version(), "runtime_python")
    equal(runtime["package_versions"], {n: version(n) for n in ("pypdf", "pypdfium2", "fonttools", "Pillow")}, "runtime_packages")
    files = runtime["runtime_files_sha256"]
    check(len(files) == LIMITS["runtime_files"], "runtime591")
    origins = {str(Path(sys.executable).resolve())}
    for module in (Image, ImageDraw, ImageFont, PngImagePlugin, Image.core, ImageFont.core):
        origins.add(str(Path(module.__file__).resolve()))
    check(origins.issubset(files), "loaded_Pillow_origin_unbound")
    for name, expected in files.items():
        p = Path(name)
        check(p.is_absolute() and p.is_file() and p.suffix.lower() != ".pdf" and sha(p) == expected, "runtime_changed")


def tid(doc, page, col):
    return f"D{doc:03d}-P{page:02d}-C{col}"


def all_ids():
    return [tid(d, p, c) for d in range(70) for p in range(6) for c in (0, 1)]


def pixel_rect(rect, w, h):
    left, bottom, right, top = rect
    check(all(type(x) in (int, float) and math.isfinite(x) for x in (*rect, w, h)), "finite_geometry")
    check(0 <= left < right <= w and 0 <= bottom < top <= h, "rectangle_bounds")
    return [math.floor(3 * left), math.floor(3 * (h - top)), math.ceil(3 * right), math.ceil(3 * (h - bottom))]


def viewport(doc, page, col):
    w, h = page["width"], page["height"]
    check(w > 0 and h > 0, "positive_page_dimensions")
    check(page["rotation"] == page["pypdf_rotation"] == 0 and page["UserUnit"] == 1, "unrotated_unit")
    equal(page["MediaBox"], page["CropBox"], "uncropped_page")
    check(page["MediaBox"][:2] == [0, 0], "page_origin")
    column = page["columns"][col]
    check(column["column"] == col, "column_order")
    left, right = max(0, w * col / 2 - 2), min(w, w * (col + 1) / 2 + 2)
    heads, counts = column["header_candidates"], column["printed_headcounts"]
    unresolved = len(heads) != 1 or len(counts) != 1
    reason = ["not_unique_header_and_printed_n_anchor"] if unresolved else []
    if not unresolved:
        y1, y2 = heads[0]["baseline"], counts[0]["baseline"]
        check(all(type(y) in (int, float) and math.isfinite(y) for y in (y1, y2)), "finite_anchor")
        if not 0 < y2 + 12 < y1 - 24 < h:
            unresolved, reason = True, ["outside_or_overlapping_fixed_regions"]
    regions = [("full_column", [left, 0, right, h])] if unresolved else [("header", [left, y1 - 24, right, h]), ("payout", [left, 0, right, y2 + 12])]
    result, y = [], 24
    for name, rect in regions:
        px = pixel_rect(rect, w, h)
        width, height = px[2] - px[0], px[3] - px[1]
        result.append({"region": name, "PDF_rect": rect, "pixel_rect": px,
                       "destination_rect": [0, y, width, y + height]})
        y += height + 12
    dims = [max(r["pixel_rect"][2] - r["pixel_rect"][0] for r in result), y - 12]
    return {"id": tid(doc, page["page0"], col), "catalog_index": doc, "page0": page["page0"], "column": col,
            "regions": result, "card_dimensions": dims, "fullpage_dimensions": [math.ceil(w * 3), math.ceil(h * 3)],
            "full_column_pixel_rect": pixel_rect([left, 0, right, h], w, h),
            "viewport_status": "VIEWPORT_UNRESOLVED_FULL_COLUMN" if unresolved else "TWO_REGIONS_PENDING_SMOKE_QA", "viewport_reasons": reason}


def reading_groups(cards):
    groups, current, height = [], [], 0
    for card in cards:
        w, h = card["card_dimensions"]
        if w > 1888 or h > 1600:
            if current:
                groups.append(current)
                current, height = [], 0
            groups.append([card])
            continue
        if current and (len(current) == 2 or height + 24 + h > 1600):
            groups.append(current)
            current, height = [], 0
        height += (24 if current else 0) + h
        current.append(card)
    if current:
        groups.append(current)
    return groups


def placement(cards, columns):
    width = max(c["card_dimensions"][0] for c in cards)
    rows, y = [], 0
    for start in range(0, len(cards), columns):
        current = cards[start:start + columns]
        for j, card in enumerate(current):
            x = j * (width + 24)
            rows.append({"id": card["id"], "destination_rect": [x, y, x + card["card_dimensions"][0], y + card["card_dimensions"][1]]})
        y += max(c["card_dimensions"][1] for c in current) + 24
    return [columns * width + (columns - 1) * 24, y - 24], rows


def image_open(path, record):
    equal(set(record), {"path", "png_bytes", "png_sha256", "png_dimensions"}, "image_record_keys")
    check(path.stat().st_size == record["png_bytes"] <= LIMITS["PNG_bytes"], "PNG_byte_cap")
    check(sha(path) == record["png_sha256"], "PNG_SHA")
    im = Image.open(path)
    try:
        check(im.format == "PNG" and im.width * im.height <= LIMITS["PNG_pixels"], "PNG_format_pixel_cap")
        equal(list(im.size), record["png_dimensions"], "PNG_dimensions")
        check(im.mode in ("RGB", "RGBA"), "PNG_mode")
        im.load()
        check(im.mode != "RGBA" or im.getextrema()[3] == (255, 255), "PNG_opaque_alpha")
        return im
    except Exception:
        im.close()
        raise


def pixel_equal(a, ar, b, br):
    with a.crop(tuple(ar)) as x, b.crop(tuple(br)) as y:
        check(x.mode == y.mode and x.size == y.size and x.tobytes() == y.tobytes(), "pixel_correspondence")


def white_complement(image, occupied):
    """Independently partition every remaining pixel into disjoint rectangles."""
    w, h = image.size
    boundaries = sorted({0, h, *(r[1] for r in occupied), *(r[3] for r in occupied)})
    for low, high in zip(boundaries, boundaries[1:]):
        spans = sorted((r[0], r[2]) for r in occupied if r[1] <= low and r[3] >= high)
        last = 0
        for left, right in [*spans, (w, w)]:
            check(0 <= last <= left <= right <= w, "nonoverlap_placement")
            if left > last and high > low:
                with image.crop((last, low, left, high)) as region:
                    check(all(pair == (255, 255) for pair in region.getextrema()), "nonwhite_padding")
            last = right


def caption_check(image, identity):
    font = ImageFont.load_default(size=18)
    check(isinstance(font.path, io.BytesIO), "embedded_caption_font")
    with Image.new(image.mode, (image.width, 24), "white") as expected:
        draw = ImageDraw.Draw(expected)
        bbox = draw.textbbox((0, 0), identity, font=font)
        draw.text((4 - bbox[0], -bbox[1]), identity, font=font, fill="black")
        pixel_equal(image, [0, 0, image.width, 24], expected, [0, 0, image.width, 24])


def metadata_stream(files, path, spec):
    check(files.values[path] == spec["compressed_sha256"], "metadata_gzip_binding")
    rows, h, size = [], hashlib.sha256(), 0
    with gzip.open(files.path(path), "rb") as f:
        while line := f.readline(LIMITS["line_bytes"] + 1):
            size += len(line)
            check(len(line) <= LIMITS["line_bytes"] and size <= LIMITS["stream_bytes"] and len(rows) < 8, "metadata_stream_cap")
            h.update(line)
            rows.append(json.loads(line))
    equal([len(rows), size, h.hexdigest()], [spec["records"], spec["uncompressed_bytes"], spec["uncompressed_sha256"]], "metadata_stream_identity")
    return rows


def closure(files, root):
    check(root.startswith("artifacts/highhit-pdf-payout-image-bank-20261107/"), "bank_root_scope")
    manifest_name = root + "/coordinator-only/files-sha256.json"
    manifest = files.read(manifest_name)
    check(type(manifest) is dict and len(manifest) < LIMITS["output_files"], "output_manifest_cap")
    folder = ROOT / root
    entries = list(folder.rglob("*"))
    check(not any(p.is_symlink() for p in entries) and all(p.is_file() or p.is_dir() for p in entries), "output_special_file")
    actual = {str(p.relative_to(folder)) for p in entries if p.is_file()}
    equal(sorted(actual), sorted(set(manifest) | {"coordinator-only/files-sha256.json"}), "actual_file_closure")
    check("global-failure.json" not in actual, "failed_output_prefix")
    for name, expected in manifest.items():
        check(files.values.get(root + "/" + name) == expected, "output_closure_binding")
    return manifest


def geometry(saved, native):
    check(all(type(saved[k]) in (int, float) and math.isfinite(saved[k]) and saved[k] > 0 for k in ("width", "height")), "saved_geometry_finite")
    equal([native["width"], native["height"], native["rotation"]], [saved["width"], saved["height"], saved["rotation"]], "saved_native_dimensions")
    def f32(value):
        return struct.unpack("f", struct.pack("f", value))[0]
    equal(native["effective_bbox"], [f32(x) for x in saved["CropBox"]], "native_effective_bbox")
    for key in ("MediaBox", "CropBox"):
        check(native[key] is None or native[key] == [f32(x) for x in saved[key]], "optional_native_boxes")
    equal(native["bitmap_maker_identity"], {"module": "pypdfium2._helpers.bitmap", "qualname": "PdfBitmap.new_native"}, "native_bitmap_recipe")


def scope_protocol(files, path, runtime, phase):
    p = files.read(path)
    check(p["phase"] == phase, "primary_phase")
    equal(p["runtime"], runtime, "primary_runtime")
    for name, expected in p["inputs_and_source_sha256"].items():
        check(files.values.get(name) == expected, "primary_binding_closure")
    return p


def verify_bank(files, protocol, runtime):
    root, pp = protocol["primary_run"], protocol["primary_protocol_path"]
    primary = scope_protocol(files, pp, runtime, "full")
    manifest = closure(files, root)
    reader = files.read(root + "/public/reader-manifest.json")
    summary = files.read(root + "/coordinator-only/summary.json")
    check(summary["source_sha256"] == files.values["scripts/roi_explore/highhit_pdf_payout_image_bank_20261107/bank.py"], "primary_source_identity")
    equal([summary[k] for k in ("status", "phase", "new_native_calls", "inherited_native_images", "fullpage_images", "cards", "index_sheets", "coordinator_only_exception_columns")],
          ["IMAGE_BANK_COMPLETE_PENDING_READINGS", "full", 414, 6, 420, 840, 105, 19], "full_summary_counts")
    check(summary["protocol_sha256"] == files.values[pp] and summary["all_bound_inputs_and_runtime_before_after_equal"] is True, "full_summary_provenance")
    equal(summary["native_spec"], RENDER, "render_flags")
    equal(summary["font"], FONT, "caption_recipe")
    for key in ("PDF_authoring", "new_text_extractions", "candidate_currency_values_read", "teacher_reads", "new_labels_released", "ML_fits", "ROI_scores", "HTTP_calls", "DB_calls"):
        check(summary[key] == 0, "summary_prohibited_work")
    check(summary["can_adopt"] is False, "not_adoption")
    raw = files.read(primary["raw_manifest_path"])
    check(files.values[primary["raw_manifest_path"]] == RAW_SHA, "raw_manifest_anchor")
    equal([r["catalog_index"] for r in raw], list(range(70)), "raw70_order")
    inv = files.read(primary["inventory_manifest_path"])
    check(files.values[primary["inventory_manifest_path"]] == INVENTORY_SHA and len(inv) == 702, "inventory_anchor")
    invroot = primary["inventory_manifest_path"].rsplit("/", 1)[0] + "/"
    for name, expected in inv.items():
        check(files.values.get(invroot + name) == expected, "inventory_closure")
    docs = {}
    equal([d["catalog_index"] for d in primary["documents"]], list(range(70)), "document_queue")
    for d in primary["documents"]:
        i = d["catalog_index"]
        equal([d["pages_path"], d["stream_manifest_path"]], [invroot + f"{i:03d}/pages.jsonl.gz", invroot + f"{i:03d}/stream-manifest.json"], "canonical_metadata_paths")
        docs[i] = metadata_stream(files, d["pages_path"], files.read(d["stream_manifest_path"])["pages.jsonl.gz"])
        check(len(docs[i]) in (7, 8), "page_count")
        equal([p["page0"] for p in docs[i]], list(range(len(docs[i]))), "metadata_page_order")
        check(files.values[raw[i]["raw_path"]] == raw[i]["file"]["sha256"] and files.path(raw[i]["raw_path"], True).stat().st_size == raw[i]["file"]["size_bytes"], "raw_binding_size")
    check(sum(map(len, docs.values())) == 499, "metadata499")
    cards = [viewport(i, docs[i][p], c) for i in range(70) for p in range(6) for c in (0, 1)]
    equal([c["id"] for c in reader["cards"]], all_ids(), "reader840_order")
    check(len(reader["fullpages"]) == 420, "reader420")
    expected_schema = {"id": None, "viewed_images_SHA": [], "native_resolution_or_fullpage_confirmed": None,
                       "printed_identity": {k: None for k in ("year", "month", "day", "venue", "kai", "nichime", "race")},
                       "state": None, "state_allowed": ["usual", "tie", "cancelled", "unknown"],
                       "WIN_pairs": None, "PLACE_pairs": None, "pair_record_fields": ["horse_number_or_null", "payout_yen_or_null", "clarity"],
                       "observed_WIN_count": None, "observed_PLACE_count": None, "marker_visible": None,
                       "WIN_label_visible": None, "PLACE_label_visible": None, "next_bet_boundary_visible": None,
                       "clipped_or_uncertain": None, "extra_missing_notes": None, "prior_exposure_disclosed": None,
                       "all_expected_values_are_unset": True}
    equal(reader["schema"], expected_schema, "blank_reader_schema")
    equal(set(reader), {"status", "cards", "fullpages", "index_sheets", "reading_sheets", "batches", "schema", "index_is_navigation_only", "original_image_confirmation_pending", "no_expected_pairs_counts_or_primary_verdict"}, "reader_key_whitelist")
    check(reader["status"] == "IMAGES_AND_TECHNICAL_TRACE_ONLY" and reader["index_is_navigation_only"] is True and reader["original_image_confirmation_pending"] is True and reader["no_expected_pairs_counts_or_primary_verdict"] is True, "reader_state")
    def public_only(value):
        if isinstance(value, dict):
            for k, v in value.items():
                check("exception" not in k.lower() and "verdict" not in k.lower() or k == "no_expected_pairs_counts_or_primary_verdict", "private_reader_field")
                if k == "path":
                    check(type(v) is str and v.startswith("public/") and root + "/" + v in files.values, "public_reference")
                public_only(v)
        elif isinstance(value, list):
            for v in value:
                public_only(v)
    public_only(reader)
    reuse = primary["smoke_reuse"]
    smoke = reuse["root"].rstrip("/")
    smoke_protocol = scope_protocol(files, reuse["protocol_path"], runtime, "smoke")
    closure(files, smoke)
    smoke_summary = files.read(smoke + "/coordinator-only/summary.json")
    check(smoke_summary["status"] == "IMAGE_BANK_COMPLETE_PENDING_READINGS" and smoke_summary["phase"] == "smoke", "smoke_complete")
    equal([smoke_summary["new_native_calls"], smoke_summary["inherited_native_images"]], [6, 0], "smoke_native_events")
    check(smoke_summary["protocol_sha256"] == files.values[reuse["protocol_path"]], "smoke_protocol_backlink")
    for name in ("scripts/roi_explore/highhit_pdf_payout_image_bank_20261107/bank.py", "scripts/roi_explore/highhit_pdf_payout_image_bank_20261107/test_bank.py", primary["viewport_manifest_path"]):
        check(smoke_protocol["inputs_and_source_sha256"].get(name) == files.values[name], "smoke_source_viewport_identity")
    prepared = files.read(primary["viewport_manifest_path"])
    check(prepared["status"] == "FROZEN_STRUCTURAL_VIEWPORTS_NOT_READER_INPUT", "prepared_manifest_status")
    equal(prepared["scope"], {"pages": 420, "cards": 840, "batches": 105}, "prepared_manifest_scope")
    equal(prepared["render_spec"], RENDER, "prepared_render")
    equal(prepared["font"], FONT, "prepared_font")
    check(len(prepared["pages"]) == 420 and len(prepared["cards"]) == 840 and len(prepared["batches"]) == 105, "prepared_manifest_coverage")
    for expected, observed in zip(cards, prepared["cards"]):
        for key in ("id", "catalog_index", "page0", "column", "card_dimensions", "fullpage_dimensions", "full_column_pixel_rect", "viewport_status", "viewport_reasons"):
            equal(expected[key], observed[key], "prepared_viewport")
        equal([{k: v for k, v in region.items() if k != "destination_rect"} for region in expected["regions"]], observed["regions"], "prepared_regions")
    for who in ("parent_review_path", "independent_review_path"):
        v = files.read(reuse[who])
        check(v["status"] == "PASS_SMOKE_VIEWPORT12_NO_MONETARY_CERTIFICATE" and v["images_complete_and_uncut"] is True and v["prior_pilot_exposure_disclosed"] is True, "smoke_both_approvals")
        equal(v["card_ids"], [tid(49, p, c) for p in range(6) for c in (0, 1)], "smoke12_coverage")
        check(v["smoke_summary_sha256"] == files.values[smoke + "/coordinator-only/summary.json"], "smoke_approval_SHA")
    for i in range(70):
        for p in range(6):
            row = files.read(root + f"/coordinator-only/native/{i:03d}-{p:02d}.json")
            check(row["catalog_index"] == i and row["page0"] == p and row["source_pdf_path"] == raw[i]["raw_path"] and row["source_pdf_sha256"] == raw[i]["file"]["sha256"], "receipt_raw_identity")
            equal(row["native_spec"], RENDER, "receipt_render")
            equal(row["saved_page_geometry"], {k: docs[i][p][k] for k in ("width", "height", "rotation", "pypdf_rotation", "MediaBox", "CropBox", "UserUnit")}, "receipt_inventory_geometry")
            geometry(docs[i][p], row["native_geometry"])
            im = row["image"]
            equal(im, reader["fullpages"][i * 6 + p], "reader_fullpage_backlink")
            check(im["path"] == f"public/fullpages/{i:03d}-{p:02d}.png", "fullpage_path")
            if i == 49:
                oldpath = smoke + f"/coordinator-only/native/049-{p:02d}.json"
                old = files.read(oldpath)
                equal(row["original_native_receipt"], old, "inherited_receipt_exact")
                check(row["original_receipt_path"] == oldpath and row["original_receipt_sha256"] == files.values[oldpath] and row["origin_protocol_sha256"] == files.values[reuse["protocol_path"]] and row["bank_protocol_sha256"] == files.values[pp], "inherited_provenance")
                equal([row["origin"], row["native_calls_this_run"], old["origin"], old["native_calls_this_run"]], ["inherited_smoke_native_image", 0, "new_native_fullpage", 1], "inherited_events")
                for k in ("source_sha256", "protocol_sha256", "native_geometry", "saved_page_geometry", "native_spec"):
                    equal(row[k], old[k], "inherited_unchanged_metadata")
                check(old["image"]["path"] == f"public/fullpages/049-{p:02d}.png", "canonical_smoke_image_path")
                check(files.values.get(smoke + "/" + old["image"]["path"]) == old["image"]["png_sha256"], "smoke_image_receipt_binding")
                equal(im, old["image"], "inherited_image_record_exact")
                check(im["png_sha256"] == old["image"]["png_sha256"] and (ROOT / root / im["path"]).stat().st_ino != (ROOT / smoke / old["image"]["path"]).stat().st_ino, "inherited_byte_copy_not_hardlink")
            else:
                equal([row["origin"], row["native_calls_this_run"], row["protocol_sha256"]], ["new_native_fullpage", 1, files.values[pp]], "new_native_receipt")
            check(row["source_sha256"] == summary["source_sha256"], "receipt_source")
    return primary, manifest, reader, cards


def verify_pixels(files, root, primary, reader, cards):
    by_id = {c["id"]: c for c in reader["cards"]}
    scope = files.read(primary["exception_scope_path"])
    equal(set(scope), {"status", "source_candidate_audit_sha256", "ids"}, "private_scope_keys")
    check(scope["status"] == "COORDINATOR_ONLY_EXCEPTION_ID_SET" and len(scope["ids"]) == len(set(scope["ids"])) == 19 and set(scope["ids"]).issubset(all_ids()), "private_scope_count")
    check(scope["source_candidate_audit_sha256"] == files.values[primary["candidate_audit_path"]], "private_scope_provenance")
    private = files.read(root + "/coordinator-only/exception-manifest.json")
    check(private["not_reader_input_before_initial_record"] is True, "private_manifest_state")
    private_map = {r["id"]: r for r in private["records"]}
    check(len(private["records"]) == len(private_map) == 19 and set(private_map) == set(scope["ids"]), "private_scope_coverage")
    expected_files = {"coordinator-only/verification-before-images.json", "coordinator-only/summary.json",
                      "coordinator-only/files-sha256.json", "coordinator-only/exception-manifest.json",
                      "coordinator-only/viewport-disposition.json", "public/reader-manifest.json"}
    for page_index, rec in enumerate(reader["fullpages"]):
        doc, page = divmod(page_index, 6)
        receipt_path = root + f"/coordinator-only/native/{doc:03d}-{page:02d}.json"
        receipt = files.read(receipt_path)
        expected_files.update((rec["path"], f"coordinator-only/native/{doc:03d}-{page:02d}.json"))
        with image_open(files.path(root + "/" + rec["path"]), rec) as full:
            for card in cards[page_index * 2:page_index * 2 + 2]:
                row = by_id[card["id"]]
                equal(set(row), {"id", "image", "fullpage_image", "source_pdf_sha256", "catalog_index", "page0", "column", "regions"}, "card_public_keys")
                equal(row["regions"], card["regions"], "card_regions")
                equal(row["fullpage_image"], rec, "card_fullpage")
                check(row["source_pdf_sha256"] == receipt["source_pdf_sha256"], "card_raw_identity")
                equal([row[k] for k in ("catalog_index", "page0", "column")], [card[k] for k in ("catalog_index", "page0", "column")], "card_identity")
                check(row["image"]["path"] == "public/cards/" + card["id"] + ".png", "card_path")
                expected_files.add(row["image"]["path"])
                with image_open(files.path(root + "/" + row["image"]["path"]), row["image"]) as im:
                    equal(list(im.size), card["card_dimensions"], "card_dimensions")
                    equal(list(full.size), card["fullpage_dimensions"], "fullpage_dimensions")
                    caption_check(im, card["id"])
                    for region in card["regions"]:
                        pixel_equal(full, region["pixel_rect"], im, region["destination_rect"])
                    white_complement(im, [[0, 0, im.width, 24]] + [r["destination_rect"] for r in card["regions"]])
                if card["id"] in private_map:
                    private_row = private_map[card["id"]]
                    check(private_row["image"]["path"] == "coordinator-only/exception-columns/" + card["id"] + ".png", "private_column_path")
                    expected_files.add(private_row["image"]["path"])
                    equal(private_row["pixel_rect"], card["full_column_pixel_rect"], "private_column_rectangle")
                    check(private_row["fullpage_SHA"] == rec["png_sha256"], "private_fullpage_SHA")
                    with image_open(files.path(root + "/" + private_row["image"]["path"]), private_row["image"]) as col:
                        pixel_equal(full, card["full_column_pixel_rect"], col, [0, 0, col.width, col.height])
    check(len(reader["index_sheets"]) == len(reader["batches"]) == 105 and len(reader["reading_sheets"]) <= 840, "sheet_counts")
    seen_reading = []
    for number in range(105):
        batch = cards[number * 8:(number + 1) * 8]
        bid = f"B{number + 1:03d}"
        index, info = reader["index_sheets"][number], reader["batches"][number]
        equal(set(index), {"batch_id", "image", "placements", "source_card_SHA", "resized", "index_only_not_sufficient_reading"}, "index_record_keys")
        equal(set(info), {"batch_id", "ids", "reading"}, "batch_record_keys")
        equal([index["batch_id"], info["batch_id"], info["ids"]], [bid, bid, [c["id"] for c in batch]], "batch_coverage")
        check(index["index_only_not_sufficient_reading"] is True, "index_navigation_only")
        check(index["image"]["path"] == "public/index/" + bid + ".png", "index_path")
        expected_files.add(index["image"]["path"])
        verify_sheet(files, root, index, batch, by_id, 2)
        groups = reading_groups(batch)
        check(len(groups) == len(info["reading"]), "reading_group_count")
        for position, (group, item) in enumerate(zip(groups, info["reading"]), 1):
            equal(item["ids"], [c["id"] for c in group], "reading_group_order")
            dims, _ = placement(group, 1)
            if dims[0] > 1888 or dims[1] > 1600:
                check(len(group) == 1 and set(item) == {"ids", "use_individual_card"}, "oversize_individual")
                equal(item["use_individual_card"], by_id[group[0]["id"]]["image"], "oversize_original_card")
            else:
                equal(set(item), {"ids", "image", "placements", "source_card_SHA", "resized"}, "reading_record_keys")
                check(item["image"]["path"] == f"public/reading/{bid}-{position:02d}.png", "reading_path")
                expected_files.add(item["image"]["path"])
                verify_sheet(files, root, item, group, by_id, 1)
                seen_reading.append(item)
    equal(reader["reading_sheets"], seen_reading, "reading_manifest_coverage")
    summary = files.read(root + "/coordinator-only/summary.json")
    check(summary["reading_sheets"] == len(seen_reading), "summary_reading_count")
    actual_files = set(files.read(root + "/coordinator-only/files-sha256.json")) | {"coordinator-only/files-sha256.json"}
    equal(actual_files, expected_files, "generated_output_exact_expected_set")
    equal(files.read(root + "/coordinator-only/viewport-disposition.json"),
          [{"id": c["id"], "status": c["viewport_status"], "reasons": c["viewport_reasons"]} for c in cards],
          "viewport_disposition_all840")
    return {"fullpages_pixel_decoded": 420, "cards_pixel_checked": 840, "index_sheets_pixel_checked": 105,
            "reading_sheets_pixel_checked": len(seen_reading), "private_columns_pixel_checked": 19,
            "viewport_full_column_fallbacks": sum(c["viewport_status"] == "VIEWPORT_UNRESOLVED_FULL_COLUMN" for c in cards)}


def verify_sheet(files, root, item, cards, by_id, columns):
    dims, places = placement(cards, columns)
    equal(item["placements"], places, "sheet_placement")
    equal(item["source_card_SHA"], {c["id"]: by_id[c["id"]]["image"]["png_sha256"] for c in cards}, "sheet_card_SHA")
    check(item["resized"] is False, "no_sheet_resize")
    with image_open(files.path(root + "/" + item["image"]["path"]), item["image"]) as image:
        equal(list(image.size), dims, "sheet_dimensions")
        for place in places:
            rec = by_id[place["id"]]["image"]
            with image_open(files.path(root + "/" + rec["path"]), rec) as card:
                pixel_equal(image, place["destination_rect"], card, [0, 0, card.width, card.height])
        white_complement(image, [p["destination_rect"] for p in places])


def run(protocol_path, out):
    check(not out.exists() and out.resolve().is_relative_to(ROOT / PREFIX), "exclusive_private_output")
    out.mkdir(parents=True)
    stage = "freeze"
    try:
        raw = protocol_path.read_bytes()
        retained_sha = hashlib.sha256(raw).hexdigest()
        p = json.loads(raw)
        equal(set(p), KEYS, "audit_protocol_keys")
        check(p["schema_version"] == 1, "audit_schema_version")
        equal(p["limits"], LIMITS, "audit_limits")
        files = Frozen(p["inputs_and_source_sha256"])
        for name in (SOURCE, TEST, p["audit_design_path"], p["source_review_path"]):
            check(name in files.values, "auditor_evidence_unbound")
        files.verify()
        runtime_verify(p["runtime"])
        check(sha(protocol_path) == retained_sha, "audit_protocol_changed")
        stage = "saved_metadata"
        primary, manifest, reader, cards = verify_bank(files, p, p["runtime"])
        stage = "saved_pixels"
        counts = verify_pixels(files, p["primary_run"], primary, reader, cards)
        stage = "final_hashes"
        closure(files, p["primary_run"])
        closure(files, primary["smoke_reuse"]["root"].rstrip("/"))
        files.verify()
        runtime_verify(p["runtime"])
        check(sha(protocol_path) == retained_sha, "audit_protocol_changed_after")
        result = {"status": "PASS_INDEPENDENT_SAVED_IMAGE_BANK", "protocol_sha256": retained_sha,
                  "source_sha256": files.values[SOURCE], "test_sha256": files.values[TEST],
                  "primary_protocol_sha256": files.values[p["primary_protocol_path"]],
                  "primary_manifest_sha256": files.values[p["primary_run"] + "/coordinator-only/files-sha256.json"],
                  "repository_bindings": len(files.values), "runtime_files": 591,
                  "primary_output_files_including_manifest": len(manifest) + 1, **counts,
                  "new_native_receipt_events": 414, "inherited_smoke_images": 6,
                  "all_bound_inputs_outputs_and_runtime_before_after_equal": True,
                  "private_selector_exposed": False, "public_reader_private_reference_leaks": 0,
                  "original_PDF_engine_opens": 0, "PDF_native_calls": 0, "OCR_calls": 0,
                  "raw_PDF_handling": "Binary SHA/size reads only; no PDF parser/native open or content decode.",
                  "monetary_transcriptions": 0, "teacher_reads": 0, "new_labels_released": 0,
                  "ML_fits": 0, "ROI_scores": 0, "can_adopt": False,
                  "limitations": ["Receipt events and frozen geometry are checked as saved evidence, not independent physical render-call measurements.",
                                  "Pixel preservation does not certify human monetary reading, complete field/status, sale-start k, zero labels, predictive accuracy or ROI."]}
        save(out / "audit.json", result)
        return {"status": result["status"], "phase": "complete"}
    except Exception as exc:
        save(out / "coordinator-private-failure.json", {"status": "FAIL_NO_AUTOMATIC_RETRY", "phase": stage,
             "errorclass": type(exc).__name__, "traceback": traceback.format_exc()})
        return {"status": "FAIL_NO_AUTOMATIC_RETRY", "phase": stage, "errorclass": type(exc).__name__}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.protocol, args.out)
    except Exception as exc:
        result = {"status": "FAIL_BEFORE_OUTPUT", "phase": "entry", "errorclass": type(exc).__name__}
    print(json.dumps(result))
    return 0 if result["status"] == "PASS_INDEPENDENT_SAVED_IMAGE_BANK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
