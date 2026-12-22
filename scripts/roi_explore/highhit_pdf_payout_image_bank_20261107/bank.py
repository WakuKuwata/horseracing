"""Frozen prepare/smoke/full image bank. No candidate currency or teacher reads.

Only public/reader-manifest.json and its named public files are reader inputs.
The exception-ID set, exception images and complete files manifest are private.
"""

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from pypdf import PdfReader
import pypdfium2 as pdfium


ROOT = Path(__file__).resolve().parents[3]
SOURCE = "scripts/roi_explore/highhit_pdf_payout_image_bank_20261107/bank.py"
TEST = "scripts/roi_explore/highhit_pdf_payout_image_bank_20261107/test_bank.py"
PLAN = "docs/plan/highhit-pdf-payout-image-bank-20261107.md"
PARENT_PLAN = "docs/plan/highhit-pdf-payout-image-qa-20261107.md"
ARTIFACT = "artifacts/highhit-pdf-payout-image-bank-20261107/"
INVENTORY = "artifacts/highhit-pdf-bulk-inventory-20261107/run01/"
HELPER = "scripts/roi_explore/highhit_pdf_held_auxiliary_image_qa_20261107/render.py"
HELPER_SHA = "7b0f00ed83dca2a16c9d8aba0cb203cf2b852ed50090a44b668e810089912fef"
RAW_SHA = "9067a49ad80281bdca1b4022e3110a02d3361d36ecbbd75f07ca628cf4e7627b"
INVENTORY_SHA = "227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993"
if hashlib.sha256((ROOT / HELPER).read_bytes()).hexdigest() != HELPER_SHA:
    raise ValueError("frozen_geometry_helper_changed_before_import")
_spec = importlib.util.spec_from_file_location("held_auxiliary_frozen_helper", ROOT / HELPER)
helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helper)
require, same, sha, save = helper.require, helper.same, helper.sha, helper.save
canonical = helper.canonical

SCALE = 3.0
FONT = {"method": "ImageFont.load_default", "size": 18, "external_font_files": False}
RENDER_SPEC = {
    "scale": 3.0, "rotation": 0, "crop": [0, 0, 0, 0],
    "fill_color": [255, 255, 255, 255], "may_draw_forms": False,
    "grayscale": False, "optimize_mode": None, "draw_annots": True,
    "no_smoothtext": False, "no_smoothimage": False, "no_smoothpath": False,
    "force_halftone": False, "limit_image_cache": False, "rev_byteorder": False,
    "prefer_bgrx": False, "maybe_alpha": False, "extra_flags": 0,
    "force_bitmap_format": None, "color_scheme": None, "fill_to_stroke": False,
}
BITMAP_MAKER = {"module": "pypdfium2._helpers.bitmap", "qualname": "PdfBitmap.new_native"}
LIMITS = {
    "documents": 70, "fullpages": 420, "cards": 840, "smoke_document": 49,
    "smoke_native_calls": 6, "full_new_native_calls": 414,
    "exception_columns": 19, "batch_cards": 8, "batches": 105,
    "index_columns": 2, "index_rows": 4, "index_sheets": 105,
    "reading_width": 1888, "reading_height": 1600, "reading_cards": 2,
    "reading_sheets": 840, "ID_band": 24, "region_gap": 12, "sheet_gap": 24,
    "header_margin_pt": 24, "payout_margin_pt": 12, "gutter_margin_pt": 2,
    "PNG_pixels": 50000000, "PNG_bytes": 50000000,
    "output_bytes": 8589934592, "free_space_reserve": 1073741824,
    "inventory_line_bytes": 16777216, "inventory_stream_bytes": 134217728,
}
PROTOCOL_KEYS = {
    "phase", "documents", "raw_manifest_path", "inventory_manifest_path",
    "candidate_audit_path", "exception_scope_path", "viewport_manifest_path",
    "smoke_reuse", "design_review_path", "runtime", "limits", "inputs_and_source_sha256",
}


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def technical_id(index, page0, column):
    return f"D{index:03d}-P{page0:02d}-C{column}"


def all_ids():
    return [technical_id(i, p, c) for i in range(70) for p in range(6) for c in (0, 1)]


def runtime_verify(runtime):
    helper.runtime_verify(runtime)
    origins = {str(Path(module.__file__).resolve()) for module in (ImageDraw, ImageFont, PngImagePlugin)}
    origins.add(str(Path(ImageFont.core.__file__).resolve()))
    require(origins.issubset(runtime["runtime_files_sha256"]), "caption_or_PNG_runtime_origin_unbound")


def caption_font():
    font = ImageFont.load_default(size=FONT["size"])
    require(isinstance(font.path, io.BytesIO), "caption_font_must_be_embedded_not_external")
    return font


def native_dimensions(width, height):
    return helper.png_size(width, height)


def rectangle_pixels(rect, width, height):
    require(len(rect) == 4 and all(type(x) in (int, float) and math.isfinite(x) for x in rect), "finite_viewport_rectangle")
    left, bottom, right, top = rect
    require(0 <= left < right <= width and 0 <= bottom < top <= height, "viewport_outside_original_page")
    value = [math.floor(left * SCALE), math.floor((height - top) * SCALE), math.ceil(right * SCALE), math.ceil((height - bottom) * SCALE)]
    dims = native_dimensions(width, height)
    require(0 <= value[0] < value[2] <= dims[0] and 0 <= value[1] < value[3] <= dims[1], "pixel_rectangle_outside_fullpage")
    return value


def viewport(index, page, column):
    width, height = page["width"], page["height"]
    require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (width, height)), "finite_page_size")
    require(page["rotation"] == page["pypdf_rotation"] == 0 and page["UserUnit"] == 1, "unrotated_unit_layout")
    same(page["MediaBox"], page["CropBox"], "full_uncropped_layout")
    require(page["MediaBox"][:2] == [0, 0], "zero_origin_layout")
    col = page["columns"][column]
    require(col["column"] == column, "column_index_backlink")
    left = max(0, column * width / 2 - LIMITS["gutter_margin_pt"])
    right = min(width, (column + 1) * width / 2 + LIMITS["gutter_margin_pt"])
    full = [left, 0, right, height]
    heads, counts = col["header_candidates"], col["printed_headcounts"]
    reasons = []
    if len(heads) != 1 or len(counts) != 1:
        reasons.append("not_unique_header_and_printed_n_anchor")
    regions = []
    if not reasons:
        h, n = heads[0]["baseline"], counts[0]["baseline"]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (h, n)):
            raise ValueError("nonfinite_anchor_metadata")
        if not (0 < n + LIMITS["payout_margin_pt"] < h - LIMITS["header_margin_pt"] < height):
            reasons.append("outside_or_overlapping_fixed_regions")
        else:
            regions = [{"region": "header", "PDF_rect": [left, h - LIMITS["header_margin_pt"], right, height]},
                       {"region": "payout", "PDF_rect": [left, 0, right, n + LIMITS["payout_margin_pt"]]}]
    if reasons:
        regions = [{"region": "full_column", "PDF_rect": full}]
    for row in regions:
        row["pixel_rect"] = rectangle_pixels(row["PDF_rect"], width, height)
    card_width = max(r["pixel_rect"][2] - r["pixel_rect"][0] for r in regions)
    card_height = LIMITS["ID_band"] + sum(r["pixel_rect"][3] - r["pixel_rect"][1] for r in regions) + LIMITS["region_gap"] * (len(regions) - 1)
    require(card_width * card_height <= LIMITS["PNG_pixels"], "card_pixel_cap")
    return {"id": technical_id(index, page["page0"], column), "catalog_index": index, "page0": page["page0"], "column": column,
            "fullpage_dimensions": list(native_dimensions(width, height)), "regions": regions,
            "card_dimensions": [card_width, card_height], "full_column_PDF_rect": full,
            "full_column_pixel_rect": rectangle_pixels(full, width, height),
            "viewport_status": "VIEWPORT_UNRESOLVED_FULL_COLUMN" if reasons else "TWO_REGIONS_PENDING_SMOKE_QA",
            "viewport_reasons": reasons}


def reading_groups(cards):
    groups, current = [], []
    for card in cards:
        width, height = card["card_dimensions"]
        if width > LIMITS["reading_width"] or height > LIMITS["reading_height"]:
            if current:
                groups.append(current)
                current = []
            groups.append([card["id"]])
            continue
        proposed = current + [card["id"]]
        lookup = {c["id"]: c for c in cards}
        proposed_height = sum(lookup[i]["card_dimensions"][1] for i in proposed) + LIMITS["sheet_gap"] * (len(proposed) - 1)
        if current and (len(proposed) > LIMITS["reading_cards"] or proposed_height > LIMITS["reading_height"]):
            groups.append(current)
            current = []
        current.append(card["id"])
    if current:
        groups.append(current)
    return groups


def make_manifest(documents):
    require(list(documents) == list(range(70)), "all70_inventory_documents")
    require(sum(len(rows) for rows in documents.values()) == 499, "all499_inventory_pages")
    cards, pages = [], []
    for index, rows in documents.items():
        same([r["page0"] for r in rows], list(range(len(rows))), "inventory_page_sequence")
        require(len(rows) in (7, 8), "inventory_7or8_pages")
        for page in rows[:6]:
            same([c["column"] for c in page["columns"]], [0, 1], "two_original_columns")
            pages.append({"catalog_index": index, "page0": page["page0"], "dimensions": list(native_dimensions(page["width"], page["height"]))})
            cards.extend(viewport(index, page, c) for c in (0, 1))
    same([c["id"] for c in cards], all_ids(), "all840_card_order")
    batches = []
    for start in range(0, len(cards), 8):
        group = cards[start:start + 8]
        batches.append({"batch_id": f"B{start // 8 + 1:03d}", "ids": [c["id"] for c in group], "reading_groups": reading_groups(group)})
    return {"status": "FROZEN_STRUCTURAL_VIEWPORTS_NOT_READER_INPUT", "render_spec": RENDER_SPEC, "font": FONT,
            "pages": pages, "cards": cards, "batches": batches, "scope": {"pages": 420, "cards": 840, "batches": 105},
            "source": "inventory structure only; no candidate pair values or expected counts"}


class Inputs:
    def __init__(self, bindings):
        require(type(bindings) is dict and bindings, "nonempty_SHA_bindings")
        self.bindings = bindings
        self.verify()

    def verify(self):
        for name, expected in self.bindings.items():
            require(type(expected) is str and len(expected) == 64 and sha(helper.safe(name, hash_PDF_only=True)) == expected, "frozen_input_changed:" + name)

    def read(self, name):
        require(name in self.bindings, "unbound_JSON:" + name)
        return json.loads(helper.safe(name).read_bytes())

    def metadata(self, name, expected):
        require(self.bindings.get(name) == expected["compressed_sha256"], "inventory_compressed_binding")
        rows, h, size = [], hashlib.sha256(), 0
        with gzip.open(helper.safe(name), "rb") as f:
            while line := f.readline(LIMITS["inventory_line_bytes"] + 1):
                size += len(line)
                require(len(line) <= LIMITS["inventory_line_bytes"] and size <= LIMITS["inventory_stream_bytes"] and len(rows) < 8, "inventory_cap_no_truncation")
                h.update(line)
                rows.append(json.loads(line))
        same([len(rows), size, h.hexdigest()], [expected["records"], expected["uncompressed_bytes"], expected["uncompressed_sha256"]], "inventory_full_stream_identity")
        return rows


def verify(protocol, path, protocol_sha):
    require(sha(path) == protocol_sha and type(protocol) is dict and set(protocol) == PROTOCOL_KEYS, "protocol_schema_or_changed")
    require(protocol["phase"] in {"prepare", "smoke", "full"}, "phase")
    same(protocol["limits"], LIMITS, "fixed_limits")
    files = Inputs(protocol["inputs_and_source_sha256"])
    for name in (SOURCE, TEST, HELPER, PLAN, PARENT_PLAN, protocol["design_review_path"]):
        require(name in files.bindings, "source_test_plan_review_unbound")
    require(files.bindings[HELPER] == HELPER_SHA, "frozen_helper_binding")
    runtime_verify(protocol["runtime"])
    inventory = files.read(protocol["inventory_manifest_path"])
    require(files.bindings[protocol["inventory_manifest_path"]] == INVENTORY_SHA and len(inventory) == 702, "inventory703_anchor")
    for name, expected in inventory.items():
        require(files.bindings.get(INVENTORY + name) == expected, "complete703_inventory_binding")
    raw = files.read(protocol["raw_manifest_path"])
    require(files.bindings[protocol["raw_manifest_path"]] == RAW_SHA, "raw70_anchor")
    same([r["catalog_index"] for r in raw], list(range(70)), "raw70_unique_order")
    for row in raw:
        require(files.bindings.get(row["raw_path"]) == row["file"]["sha256"] and helper.safe(row["raw_path"], hash_PDF_only=True).stat().st_size == row["file"]["size_bytes"], "raw70_SHA_size")
    audit = files.read(protocol["candidate_audit_path"])
    require(audit["status"] == "PASS_INDEPENDENT_SAVED70_POSITIVE_PAYOUT_CANDIDATES" and audit["all_bound_input_output_SHA_before_after_equal"] is True and audit["labels_released"] == 0, "audited_candidate_scope_only")
    exceptions = files.read(protocol["exception_scope_path"])
    require(set(exceptions) == {"status", "source_candidate_audit_sha256", "ids"} and exceptions["status"] == "COORDINATOR_ONLY_EXCEPTION_ID_SET" and exceptions["source_candidate_audit_sha256"] == files.bindings[protocol["candidate_audit_path"]], "private_exception_scope_provenance")
    require(type(exceptions["ids"]) is list and len(exceptions["ids"]) == len(set(exceptions["ids"])) == 19 and set(exceptions["ids"]).issubset(all_ids()), "private19_exception_ID_set")
    documents = {}
    same([d["catalog_index"] for d in protocol["documents"]], list(range(70)), "inventory70_metadata_queue")
    for doc in protocol["documents"]:
        require(set(doc) == {"catalog_index", "pages_path", "stream_manifest_path"}, "metadata_document_schema")
        index = doc["catalog_index"]
        same([doc["pages_path"], doc["stream_manifest_path"]], [f"{INVENTORY}{index:03d}/pages.jsonl.gz", f"{INVENTORY}{index:03d}/stream-manifest.json"], "canonical_inventory_paths")
        metadata = files.read(doc["stream_manifest_path"])["pages.jsonl.gz"]
        documents[index] = files.metadata(doc["pages_path"], metadata)
    manifest = make_manifest(documents)
    if protocol["phase"] == "prepare":
        require(protocol["viewport_manifest_path"] is None and protocol["smoke_reuse"] is None, "prepare_has_no_render_inputs")
    else:
        same(files.read(protocol["viewport_manifest_path"]), manifest, "prefrozen_viewport_manifest_reconstruction")
    require((protocol["smoke_reuse"] is not None) == (protocol["phase"] == "full"), "smoke_reuse_only_for_full")
    require(sha(path) == protocol_sha, "protocol_changed_after_metadata")
    return files, raw, documents, manifest, set(exceptions["ids"])


def validate_image(image):
    require(image.mode in {"RGB", "RGBA"}, "unmodified_RGB_or_RGBA_required")
    if image.mode == "RGBA":
        require(image.getextrema()[3] == (255, 255), "opaque_RGBA_required_no_conversion")


def label(canvas, identity, font, origin=(0, 0)):
    require(identity and all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-" for c in identity), "technical_caption_ID_only")
    draw = ImageDraw.Draw(canvas)
    box = draw.textbbox((0, 0), identity, font=font)
    require(box[2] - box[0] + 8 <= canvas.width and box[3] - box[1] <= LIMITS["ID_band"], "fixed_caption_font_does_not_fit")
    x, y = origin
    draw.text((x + 4 - box[0], y - box[1]), identity, font=font, fill="black")


def card_image(fullpage, card, font):
    validate_image(fullpage)
    same(list(fullpage.size), card["fullpage_dimensions"], "fullpage_card_dimensions")
    canvas = Image.new(fullpage.mode, tuple(card["card_dimensions"]), "white")
    label(canvas, card["id"], font)
    position, traces = LIMITS["ID_band"], []
    for region in card["regions"]:
        rect = tuple(region["pixel_rect"])
        with fullpage.crop(rect) as crop:
            canvas.paste(crop, (0, position))
            traces.append({**region, "destination_rect": [0, position, crop.width, position + crop.height]})
            position += crop.height + LIMITS["region_gap"]
    return canvas, traces


def sheet_layout(cards, columns):
    require(cards and columns in (1, 2), "finite_sheet_layout")
    widths = [c["card_dimensions"][0] for c in cards]
    cell_width = max(widths)
    placements, y = [], 0
    for start in range(0, len(cards), columns):
        row = cards[start:start + columns]
        row_height = max(c["card_dimensions"][1] for c in row)
        for column, card in enumerate(row):
            x = column * (cell_width + LIMITS["sheet_gap"])
            placements.append({"id": card["id"], "destination_rect": [x, y, x + card["card_dimensions"][0], y + card["card_dimensions"][1]]})
        y += row_height + LIMITS["sheet_gap"]
    dimensions = [columns * cell_width + (columns - 1) * LIMITS["sheet_gap"], y - LIMITS["sheet_gap"]]
    require(dimensions[0] * dimensions[1] <= LIMITS["PNG_pixels"], "sheet_pixel_cap_no_resizing")
    return dimensions, placements


class Output:
    def __init__(self, root):
        self.root, self.bytes, self.written = root, 0, {}

    def path(self, name):
        p = self.root / name
        require(p.resolve().is_relative_to(self.root.resolve()), "output_path_scope")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def account(self, path):
        self.bytes += path.stat().st_size
        require(self.bytes <= LIMITS["output_bytes"], "bank_output_byte_cap_no_truncation")
        relative = str(path.relative_to(self.root))
        require(relative not in self.written, "output_accounted_twice")
        self.written[relative] = sha(path)

    def verify(self):
        entries = list(self.root.rglob("*"))
        require(not any(p.is_symlink() for p in entries) and all(p.is_file() or p.is_dir() for p in entries), "output_symlink_or_special")
        same(sorted(str(p.relative_to(self.root)) for p in entries if p.is_file()), sorted(self.written), "actual_output_file_set")
        for name, expected in self.written.items():
            require(sha(self.root / name) == expected, "saved_output_changed_after_write")
        require(not (self.root / "global-failure.json").exists(), "failed_prefix_not_complete")

    def json(self, name, value):
        path = self.path(name)
        save(path, value)
        self.account(path)

    def png(self, name, image):
        validate_image(image)
        path = self.path(name)
        receipt = helper.save_png(path, image, image.size)
        self.account(path)
        return {"path": name, **receipt}

    def copy(self, name, source_path):
        target = self.path(name)
        with Path(source_path).open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1048576)
            dst.flush()
            os.fsync(dst.fileno())
        helper.syncdir(target.parent)
        same(sha(target), sha(source_path), "smoke_PNG_copy_exact")
        self.account(target)
        with Image.open(target) as image:
            validate_image(image)
            dimensions = list(image.size)
        return {"path": name, "png_sha256": sha(target), "png_dimensions": dimensions, "png_bytes": target.stat().st_size}


def geometry_metadata(reader, saved_pages):
    require(not reader.is_encrypted and len(reader.pages) == len(saved_pages), "PDF_inventory_pagecount_or_encryption")
    observed = []
    for page0, saved in enumerate(saved_pages):
        page = reader.pages[page0]
        value = {"MediaBox": [float(v) for v in page.mediabox], "CropBox": [float(v) for v in page.cropbox],
                 "pypdf_rotation": int(page.get("/Rotate", 0)), "UserUnit": float(page.get("/UserUnit", 1))}
        helper.check_geometry(saved, value)
        observed.append(value)
    return observed


def render_native(page, saved, observed):
    native = {"width": float(page.get_width()), "height": float(page.get_height()), "rotation": page.get_rotation(),
              "effective_bbox": list(page.get_bbox()), "MediaBox": page.get_mediabox(fallback_ok=False), "CropBox": page.get_cropbox(fallback_ok=False)}
    for key in ("MediaBox", "CropBox"):
        native[key] = list(native[key]) if native[key] is not None else None
    helper.check_geometry(saved, observed, native)
    maker = pdfium.PdfBitmap.new_native
    same({"module": maker.__module__, "qualname": maker.__qualname__}, BITMAP_MAKER, "frozen_native_bitmap_maker")
    require(maker.__self__ is pdfium.PdfBitmap, "native_bitmap_maker_class")
    native["bitmap_maker_identity"] = BITMAP_MAKER
    args = {**RENDER_SPEC, "crop": tuple(RENDER_SPEC["crop"]), "fill_color": tuple(RENDER_SPEC["fill_color"])}
    bitmap = page.render(bitmap_maker=maker, **args)
    try:
        image = bitmap.to_pil()
        try:
            validate_image(image)
            same(list(image.size), list(native_dimensions(native["width"], native["height"])), "native_render_dimensions")
            return image.copy(), native
        finally:
            image.close()
    finally:
        bitmap.close()


def smoke_receipts(files, protocol):
    spec = protocol["smoke_reuse"]
    require(type(spec) is dict and set(spec) == {"root", "protocol_path", "parent_review_path", "independent_review_path"}, "smoke_reuse_schema")
    root = spec["root"].rstrip("/")
    require(root.startswith(ARTIFACT), "smoke_root_scope")
    prior = files.read(spec["protocol_path"])
    require(prior["phase"] == "smoke", "prior_phase_is_smoke")
    same(prior["runtime"], protocol["runtime"], "smoke_runtime_identical")
    same(prior["limits"], protocol["limits"], "smoke_limits_identical")
    for name in (SOURCE, TEST, HELPER, PLAN, PARENT_PLAN, protocol["viewport_manifest_path"]):
        require(prior["inputs_and_source_sha256"].get(name) == files.bindings.get(name), "smoke_source_viewport_contract_identical")
    summary = files.read(root + "/coordinator-only/summary.json")
    require(summary["phase"] == "smoke" and summary["status"] == "IMAGE_BANK_COMPLETE_PENDING_READINGS" and summary["new_native_calls"] == 6 and summary["inherited_native_images"] == 0, "complete_smoke6_required")
    same(summary["native_spec"], RENDER_SPEC, "smoke_native_spec_same")
    same(summary["protocol_sha256"], files.bindings[spec["protocol_path"]], "smoke_protocol_backlink")
    expected_ids = [technical_id(49, page0, column) for page0 in range(6) for column in (0, 1)]
    for review_path in (spec["parent_review_path"], spec["independent_review_path"]):
        review = files.read(review_path)
        require(review["status"] == "PASS_SMOKE_VIEWPORT12_NO_MONETARY_CERTIFICATE" and review["images_complete_and_uncut"] is True and review["prior_pilot_exposure_disclosed"] is True, "two_reader_smoke_approval")
        same(review["card_ids"], expected_ids, "all12_smoke_cards_approved")
        same(review["smoke_summary_sha256"], files.bindings[root + "/coordinator-only/summary.json"], "smoke_approval_summary_binding")
    manifest = files.read(root + "/coordinator-only/files-sha256.json")
    entries = list((ROOT / root).rglob("*"))
    require(not any(p.is_symlink() for p in entries) and all(p.is_file() or p.is_dir() for p in entries), "smoke_symlink_or_special")
    actual = {str(p.relative_to(ROOT / root)) for p in entries if p.is_file()}
    same(sorted(actual), sorted(set(manifest) | {"coordinator-only/files-sha256.json"}), "smoke_actual_file_closure")
    require(not (ROOT / root / "global-failure.json").exists(), "failed_smoke_not_reused")
    for name, expected in manifest.items():
        require(files.bindings.get(root + "/" + name) == expected, "complete_smoke_output_binding")
    rows = {}
    for page0 in range(6):
        receipt_path = root + f"/coordinator-only/native/049-{page0:02d}.json"
        row = files.read(receipt_path)
        same([row["catalog_index"], row["page0"], row["native_calls_this_run"]], [49, page0, 1], "smoke6_native_receipts")
        same(row["native_spec"], RENDER_SPEC, "smoke_receipt_native_spec")
        same(row["source_sha256"], files.bindings[SOURCE], "smoke_native_source_identical")
        same(row["protocol_sha256"], files.bindings[spec["protocol_path"]], "smoke_native_protocol_identical")
        path = root + "/" + row["image"]["path"]
        require(files.bindings.get(path) == row["image"]["png_sha256"], "smoke_image_binding")
        rows[page0] = {"receipt": row, "receipt_path": receipt_path, "image_path": path, "origin_protocol_sha256": files.bindings[spec["protocol_path"]]}
    return rows


def fullpages(output, files, protocol, protocol_sha, raw, documents, reuse):
    receipts, calls = [], 0
    selected = [49] if protocol["phase"] == "smoke" else list(range(70))
    for index in selected:
        row = raw[index]
        raw_path = helper.safe(row["raw_path"], hash_PDF_only=True)
        if index == 49 and reuse:
            for page0 in range(6):
                origin = reuse[page0]
                prior = origin["receipt"]
                same(prior["source_pdf_sha256"], row["file"]["sha256"], "reused_raw_identical")
                same(prior["saved_page_geometry"], {k: documents[index][page0][k] for k in prior["saved_page_geometry"]}, "reused_geometry_identical")
                image = output.copy(f"public/fullpages/049-{page0:02d}.png", helper.safe(origin["image_path"]))
                receipt = {**prior, "image": image, "native_calls_this_run": 0, "origin": "inherited_smoke_native_image", "original_native_receipt": prior,
                           "original_receipt_path": origin["receipt_path"], "original_receipt_sha256": files.bindings[origin["receipt_path"]],
                           "origin_protocol_sha256": origin["origin_protocol_sha256"], "bank_protocol_sha256": protocol_sha}
                output.json(f"coordinator-only/native/049-{page0:02d}.json", receipt)
                receipts.append(receipt)
            continue
        require(sha(raw_path) == row["file"]["sha256"], "raw_changed_before_open")
        with raw_path.open("rb") as handle:
            observed = geometry_metadata(PdfReader(handle, strict=True), documents[index])
        with pdfium.PdfDocument(str(raw_path)) as document:
            require(len(document) == len(documents[index]), "native_pagecount")
            for page0 in range(6):
                require(calls < (6 if protocol["phase"] == "smoke" else 414), "native_render_call_cap")
                page = document[page0]
                try:
                    image, native = render_native(page, documents[index][page0], observed[page0])
                    calls += 1
                    try:
                        png = output.png(f"public/fullpages/{index:03d}-{page0:02d}.png", image)
                    finally:
                        image.close()
                finally:
                    page.close()
                receipt = {"catalog_index": index, "page0": page0, "source_pdf_path": row["raw_path"], "source_pdf_sha256": row["file"]["sha256"],
                           "source_sha256": files.bindings[SOURCE], "protocol_sha256": protocol_sha, "native_spec": RENDER_SPEC, "native_geometry": native,
                           "saved_page_geometry": {k: documents[index][page0][k] for k in ("width", "height", "rotation", "pypdf_rotation", "MediaBox", "CropBox", "UserUnit")},
                           "image": png, "native_calls_this_run": 1, "origin": "new_native_fullpage"}
                output.json(f"coordinator-only/native/{index:03d}-{page0:02d}.json", receipt)
                receipts.append(receipt)
    require(calls == (6 if protocol["phase"] == "smoke" else 414), "exact_native_call_count")
    return receipts, calls


def compose_sheet(output, name, cards, card_records, columns):
    dimensions, placements = sheet_layout(cards, columns)
    require(len(cards) <= 8, "bounded_sheet_cards")
    first = output.root / card_records[cards[0]["id"]]["image"]["path"]
    with Image.open(first) as image:
        mode = image.mode
    with Image.new(mode, tuple(dimensions), "white") as canvas:
        for place in placements:
            row = card_records[place["id"]]
            with Image.open(output.root / row["image"]["path"]) as image:
                validate_image(image)
                require(image.mode == mode, "sheet_no_mode_conversion")
                canvas.paste(image, tuple(place["destination_rect"][:2]))
        image_record = output.png(name, canvas)
    return {"image": image_record, "placements": placements, "source_card_SHA": {c["id"]: card_records[c["id"]]["image"]["png_sha256"] for c in cards}, "resized": False}


def cards_and_sheets(output, manifest, receipts, exceptions, phase):
    font = caption_font()
    by_page = {(r["catalog_index"], r["page0"]): r for r in receipts}
    cards = [c for c in manifest["cards"] if (c["catalog_index"], c["page0"]) in by_page]
    public, private = {}, []
    for card in cards:
        origin = by_page[(card["catalog_index"], card["page0"])]
        source = output.root / origin["image"]["path"]
        with Image.open(source) as full:
            full.load()
            canvas, traces = card_image(full, card, font)
            try:
                image = output.png(f"public/cards/{card['id']}.png", canvas)
            finally:
                canvas.close()
            if card["id"] in exceptions:
                with full.crop(tuple(card["full_column_pixel_rect"])) as column:
                    item = output.png(f"coordinator-only/exception-columns/{card['id']}.png", column)
                    private.append({"id": card["id"], "image": item, "fullpage_SHA": origin["image"]["png_sha256"], "pixel_rect": card["full_column_pixel_rect"]})
        public[card["id"]] = {"id": card["id"], "image": image, "fullpage_image": origin["image"],
                              "source_pdf_sha256": origin["source_pdf_sha256"], "catalog_index": card["catalog_index"], "page0": card["page0"], "column": card["column"], "regions": traces}
    same(list(public), [c["id"] for c in cards], "all_selected_cards_exact_once")
    indices, reading, batches = [], [], []
    for start in range(0, len(cards), 8):
        batch_cards = cards[start:start + 8]
        bid = f"B{start // 8 + 1:03d}"
        index = compose_sheet(output, f"public/index/{bid}.png", batch_cards, public, 2)
        indices.append({"batch_id": bid, **index, "index_only_not_sufficient_reading": True})
        groups = reading_groups(batch_cards)
        entries = []
        for pos, group in enumerate(groups):
            rows = [c for c in batch_cards if c["id"] in group]
            width, height = sheet_layout(rows, 1)[0]
            if width > LIMITS["reading_width"] or height > LIMITS["reading_height"]:
                require(len(rows) == 1, "oversize_group_must_be_single_card")
                entries.append({"ids": group, "use_individual_card": public[group[0]]["image"]})
            else:
                sheet = compose_sheet(output, f"public/reading/{bid}-{pos + 1:02d}.png", rows, public, 1)
                item = {"ids": group, **sheet}
                reading.append(item)
                entries.append(item)
        batches.append({"batch_id": bid, "ids": [c["id"] for c in batch_cards], "reading": entries})
    if phase == "full":
        same(list(public), all_ids(), "full840_public_cards")
        require(len(indices) == len(batches) == 105 and len(private) == 19 and len(reading) <= 840, "full_bank_sheet_and_private_coverage")
    output.json("coordinator-only/exception-manifest.json", {"not_reader_input_before_initial_record": True, "records": private})
    output.json("coordinator-only/viewport-disposition.json", [{"id": c["id"], "status": c["viewport_status"], "reasons": c["viewport_reasons"]} for c in cards])
    reader = {"status": "IMAGES_AND_TECHNICAL_TRACE_ONLY", "cards": list(public.values()), "fullpages": [r["image"] for r in receipts],
              "index_sheets": indices, "reading_sheets": reading, "batches": batches,
              "schema": blank_schema(), "index_is_navigation_only": True,
              "original_image_confirmation_pending": True, "no_expected_pairs_counts_or_primary_verdict": True}
    output.json("public/reader-manifest.json", reader)
    return len(cards), len(indices), len(reading), len(private)


def blank_schema():
    return {"id": None, "viewed_images_SHA": [], "native_resolution_or_fullpage_confirmed": None,
            "printed_identity": {k: None for k in ("year", "month", "day", "venue", "kai", "nichime", "race")},
            "state": None, "state_allowed": ["usual", "tie", "cancelled", "unknown"],
            "WIN_pairs": None, "PLACE_pairs": None, "pair_record_fields": ["horse_number_or_null", "payout_yen_or_null", "clarity"],
            "observed_WIN_count": None, "observed_PLACE_count": None,
            "marker_visible": None, "WIN_label_visible": None, "PLACE_label_visible": None,
            "next_bet_boundary_visible": None, "clipped_or_uncertain": None, "extra_missing_notes": None,
            "prior_exposure_disclosed": None, "all_expected_values_are_unset": True}


def run(protocol_path, out):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    require(not out.exists() and out.resolve().is_relative_to(ROOT / ARTIFACT), "new_scoped_exclusive_output")
    retained = protocol_path.read_bytes()
    protocol_sha = hashlib.sha256(retained).hexdigest()
    protocol = json.loads(retained)
    files, raw, documents, manifest, exceptions = verify(protocol, protocol_path, protocol_sha)
    needed = LIMITS["free_space_reserve"] + (LIMITS["output_bytes"] if protocol["phase"] == "full" else 1073741824)
    require(shutil.disk_usage(ROOT).free >= needed, "insufficient_prefrozen_space_budget")
    out.mkdir(parents=True)
    output = Output(out)
    output.json("coordinator-only/verification-before-images.json", {"status": "PASS_BEFORE_PDF_OPEN", "protocol_sha256": protocol_sha, "phase": protocol["phase"], "limits": LIMITS, "native_spec": RENDER_SPEC, "font": FONT})
    if protocol["phase"] == "prepare":
        output.json("coordinator-only/viewport-manifest.json", manifest)
        receipt_count = native_calls = inherited = card_count = index_count = reading_count = private_count = 0
    else:
        reuse = smoke_receipts(files, protocol) if protocol["phase"] == "full" else {}
        receipts, native_calls = fullpages(output, files, protocol, protocol_sha, raw, documents, reuse)
        receipt_count, inherited = len(receipts), len(reuse)
        card_count, index_count, reading_count, private_count = cards_and_sheets(output, manifest, receipts, exceptions, protocol["phase"])
        require(receipt_count == (6 if protocol["phase"] == "smoke" else 420), "all_fullpage_images")
    files.verify()
    runtime_verify(protocol["runtime"])
    if protocol["phase"] == "full":
        smoke_receipts(files, protocol)
    require(sha(protocol_path) == protocol_sha, "protocol_changed_before_publication")
    summary = {"status": "METADATA_VIEWPORT_PREPARED" if protocol["phase"] == "prepare" else "IMAGE_BANK_COMPLETE_PENDING_READINGS",
               "phase": protocol["phase"], "protocol_sha256": protocol_sha, "source_sha256": files.bindings[SOURCE],
               "native_spec": RENDER_SPEC, "font": FONT, "fullpage_images": receipt_count,
               "new_native_calls": native_calls, "inherited_native_images": inherited, "cards": card_count,
               "index_sheets": index_count, "reading_sheets": reading_count, "coordinator_only_exception_columns": private_count,
               "all_bound_inputs_and_runtime_before_after_equal": True, "initial_reader_inputs": "public/reader-manifest.json and only its public paths",
               "private_manifests_not_reader_inputs": True, "PDF_authoring": 0, "new_text_extractions": 0,
               "candidate_currency_values_read": 0, "teacher_reads": 0, "new_labels_released": 0, "ML_fits": 0, "ROI_scores": 0, "HTTP_calls": 0, "DB_calls": 0, "can_adopt": False}
    output.json("coordinator-only/summary.json", summary)
    output.verify()
    file_manifest = dict(sorted(output.written.items()))
    output.json("coordinator-only/files-sha256.json", file_manifest)
    output.verify()
    same(sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()), sorted(set(file_manifest) | {"coordinator-only/files-sha256.json"}), "actual_output_closure")
    return {"status": summary["status"], "phase": protocol["phase"], "new_native_calls": native_calls, "cards": card_count}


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
            save(args.out / "global-failure.json", {"status": "GLOBAL_STOP_NO_AUTOMATIC_RETRY", "exception_type": type(exc).__name__, "partial_bank_not_complete": True, "retry_authorized": False})
        raise
    print(json.dumps(result))


if __name__ == "__main__":
    main()
