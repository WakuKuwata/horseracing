"""Nine fixed full-page auxiliary PNGs; no text extraction or label changes."""

import argparse
import ctypes
import gzip
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys

from PIL import Image
from pypdf import PdfReader
import pypdfium2 as pdfium


ROOT = Path(__file__).resolve().parents[3]
PREFIX = "artifacts/highhit-pdf-held-auxiliary-image-qa-20261107/"
SOURCE = "scripts/roi_explore/highhit_pdf_held_auxiliary_image_qa_20261107/render.py"
TEST = "scripts/roi_explore/highhit_pdf_held_auxiliary_image_qa_20261107/test_render.py"
PLAN = "docs/plan/highhit-pdf-held-auxiliary-image-qa-20261107.md"
REVIEW = PREFIX + "held-auxiliary-design-review.json"
INVENTORY = "artifacts/highhit-pdf-bulk-inventory-20261107/run01/"
INDICES = (5, 13, 21, 29, 38, 44, 52, 60, 69)
PAGE0 = 7
SCALE = 3.0
RAW_MANIFEST_SHA = "9067a49ad80281bdca1b4022e3110a02d3361d36ecbbd75f07ca628cf4e7627b"
INVENTORY_MANIFEST_SHA = "227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993"
SCOPE_SHA = "e1b19954fe0caf1d306ae91eec811bbc30c262d25f87759d58c71a6fa094f6ae"
LIMITS = {
    "selected_PDFs": 9,
    "render_calls": 9,
    "scopes": 18,
    "pages_per_PDF": 8,
    "scale": 3.0,
    "inventory_line_bytes": 16777216,
    "inventory_stream_bytes": 134217728,
    "max_PNG_pixels": 50000000,
    "max_PNG_bytes": 50000000,
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def same(left, right, reason):
    require(canonical(left) == canonical(right), reason)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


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


def safe(name, hash_PDF_only=False):
    require(type(name) is str and not Path(name).is_absolute() and name.startswith(("artifacts/highhit-", "scripts/roi_explore/highhit_pdf_", "docs/plan/highhit-pdf-")), "repository_path_scope")
    path = ROOT / name
    require(path.resolve().is_relative_to(ROOT) and path.is_file() and not path.is_symlink(), "repository_file_scope")
    require(path.suffix.lower() != ".pdf" or (hash_PDF_only and name.startswith(("artifacts/highhit-place-pdf-acquisition-20261107/raw/", "artifacts/highhit-place-pdf-pilot-20261107/raw/"))), "raw_PDF_path_scope")
    return path


class Frozen:
    def __init__(self, bindings):
        require(type(bindings) is dict and bindings, "nonempty_bindings")
        self.bindings = bindings
        self.verify()

    def verify(self):
        for name, expected in self.bindings.items():
            require(type(expected) is str and len(expected) == 64 and sha(safe(name, hash_PDF_only=True)) == expected, "frozen_input_changed:" + name)

    def path(self, name):
        require(name in self.bindings, "unbound_input:" + name)
        return safe(name)

    def read(self, name):
        return json.loads(self.path(name).read_bytes())


def runtime_verify(runtime):
    require(type(runtime) is dict and set(runtime) == {"python", "package_versions", "runtime_files_sha256"}, "runtime_schema")
    require(runtime["python"] == platform.python_version(), "runtime_python")
    same(runtime["package_versions"], {name: version(name) for name in ("pypdf", "pypdfium2", "fonttools", "Pillow")}, "runtime_versions")
    bindings = runtime["runtime_files_sha256"]
    require(type(bindings) is dict and len(bindings) == 591, "runtime591")
    origins = {str(Path(sys.executable).resolve()), str(Path(Image.core.__file__).resolve())}
    for name in ("pypdf", "pypdf.generic", "pypdfium2", "pypdfium2.raw", "pypdfium2_raw.bindings", "PIL", "PIL.Image"):
        origins.add(str(Path(import_module(name).__file__).resolve()))
    origins.add(str(Path(import_module("pypdfium2_raw.bindings")._libs["pdfium"]._name).resolve()))
    require(origins.issubset(bindings), "loaded_runtime_origin_unbound")
    for name, expected in bindings.items():
        path = Path(name)
        require(path.is_absolute() and path.is_file() and path.suffix.lower() != ".pdf" and sha(path) == expected, "runtime_file_changed")


def queue(scope, summary_sha):
    require(type(scope) is dict and set(scope) == {"status", "source_summary_sha256", "scopes", "pages", "selection", "scope_count", "page_count", "new_labels_released"}, "scope_schema")
    require(scope["status"] == "ALL_INITIAL_HELD_AUXILIARY_SCOPES_FIXED_FOR_ORIGINAL_IMAGE_QA" and scope["source_summary_sha256"] == summary_sha, "scope_initial_summary_backlink")
    expected_pages = [{"catalog_index": index, "page0": PAGE0} for index in INDICES]
    expected_scopes = [{"catalog_index": index, "page0": PAGE0, "column": column} for index in INDICES for column in (0, 1)]
    same(scope["pages"], expected_pages, "fixed9page_queue")
    same(scope["scopes"], expected_scopes, "fixed18column_scope")
    same([scope["page_count"], scope["scope_count"], scope["new_labels_released"]], [9, 18, 0], "scope_counts_and_no_labels")
    return expected_pages, expected_scopes


def inventory_pages(files, name, expected):
    require(files.bindings[name] == expected["compressed_sha256"], "inventory_compressed_binding")
    rows, digest, size = [], hashlib.sha256(), 0
    with gzip.open(files.path(name), "rb") as f:
        while data := f.readline(LIMITS["inventory_line_bytes"] + 1):
            size += len(data)
            require(len(data) <= LIMITS["inventory_line_bytes"] and size <= LIMITS["inventory_stream_bytes"] and len(rows) < 8, "inventory_cap_no_truncation")
            digest.update(data)
            rows.append(json.loads(data))
    same([len(rows), size, digest.hexdigest()], [expected["records"], expected["uncompressed_bytes"], expected["uncompressed_sha256"]], "inventory_full_content_SHA")
    same([r["page0"] for r in rows], list(range(8)), "inventory8pages_complete")
    return rows


def check_geometry(saved, observed, native=None):
    """Float64 metadata exact; native box precision is explicitly float32."""
    for name in ("MediaBox", "CropBox"):
        require(type(saved[name]) is list and len(saved[name]) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in saved[name]), "saved_box_shape")
        same([float(v) for v in observed[name]], [float(v) for v in saved[name]], "pypdf_" + name + "_changed")
    same([float(observed["UserUnit"]), observed["pypdf_rotation"]], [float(saved["UserUnit"]), saved["pypdf_rotation"]], "pypdf_rotation_or_UserUnit_changed")
    require(saved["rotation"] == saved["pypdf_rotation"] == 0 and saved["UserUnit"] == 1, "fixed_unrotated_unit_page")
    same(saved["MediaBox"], saved["CropBox"], "uncropped_full_page_required")
    if native is None:
        return
    same([native["width"], native["height"], native["rotation"]], [saved["width"], saved["height"], saved["rotation"]], "native_size_or_rotation_changed")
    require(all(type(native[k]) in (int, float) and math.isfinite(native[k]) and native[k] > 0 for k in ("width", "height")), "native_positive_size")
    expected_box = [ctypes.c_float(float(v)).value for v in saved["CropBox"]]
    same(native["effective_bbox"], expected_box, "native_effective_bbox_float32_changed")
    for name in ("MediaBox", "CropBox"):
        if native[name] is not None:
            same(native[name], [ctypes.c_float(float(v)).value for v in saved[name]], "native_explicit_" + name + "_float32_changed")


def png_size(width, height):
    require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (width, height)), "positive_finite_render_size")
    dims = math.ceil(width * SCALE), math.ceil(height * SCALE)
    require(dims[0] * dims[1] <= LIMITS["max_PNG_pixels"], "PNG_pixel_cap")
    return dims


def save_png(path, image, expected_size):
    require(image.size == expected_size and image.width * image.height <= LIMITS["max_PNG_pixels"], "PNG_dimensions")
    with path.open("xb") as f:
        image.save(f, format="PNG")
        f.flush()
        os.fsync(f.fileno())
    syncdir(path.parent)
    require(path.stat().st_size <= LIMITS["max_PNG_bytes"], "PNG_byte_cap")
    with Image.open(path) as reopened:
        require(reopened.format == "PNG" and reopened.size == expected_size, "saved_PNG_format_or_size")
        reopened.load()
    return {"png_sha256": sha(path), "png_dimensions": list(expected_size), "png_bytes": path.stat().st_size}


def verify(protocol, protocol_path, protocol_sha):
    require(sha(protocol_path) == protocol_sha, "protocol_file_changed")
    require(type(protocol) is dict and set(protocol) == {"scope_path", "raw_manifest_path", "primary_summary_path", "inventory_manifest_path", "documents", "runtime", "limits", "inputs_and_source_sha256"}, "protocol_schema")
    same(protocol["limits"], LIMITS, "frozen_limits")
    files = Frozen(protocol["inputs_and_source_sha256"])
    for name in (SOURCE, TEST, PLAN, REVIEW):
        require(name in files.bindings, "source_test_plan_review_binding")
    runtime_verify(protocol["runtime"])
    require(files.bindings.get(protocol["scope_path"]) == SCOPE_SHA, "fixed_scope_anchor")
    scope = files.read(protocol["scope_path"])
    require(protocol["primary_summary_path"] in files.bindings, "initial_summary_unbound")
    queue(scope, files.bindings[protocol["primary_summary_path"]])
    inventory = files.read(protocol["inventory_manifest_path"])
    require(files.bindings[protocol["inventory_manifest_path"]] == INVENTORY_MANIFEST_SHA, "original_inventory_manifest_anchor")
    manifest = files.read(protocol["raw_manifest_path"])
    require(files.bindings[protocol["raw_manifest_path"]] == RAW_MANIFEST_SHA and [r["catalog_index"] for r in manifest] == list(range(70)), "original_raw70_manifest_anchor")
    same([row["catalog_index"] for row in protocol["documents"]], list(INDICES), "fixed9documents")
    selected = []
    for doc in protocol["documents"]:
        require(type(doc) is dict and set(doc) == {"catalog_index", "inventory_pages_path", "inventory_stream_manifest_path"}, "document_schema")
        index = doc["catalog_index"]
        expected_pages = f"{INVENTORY}{index:03d}/pages.jsonl.gz"
        expected_manifest = f"{INVENTORY}{index:03d}/stream-manifest.json"
        same([doc["inventory_pages_path"], doc["inventory_stream_manifest_path"]], [expected_pages, expected_manifest], "canonical_inventory_document")
        require(files.bindings.get(expected_pages) == inventory[f"{index:03d}/pages.jsonl.gz"] and files.bindings.get(expected_manifest) == inventory[f"{index:03d}/stream-manifest.json"], "inventory_page_stream_binding")
        raw = manifest[index]
        path = safe(raw["raw_path"], hash_PDF_only=True)
        require(files.bindings.get(raw["raw_path"]) == raw["file"]["sha256"] and path.stat().st_size == raw["file"]["size_bytes"], "selected_raw_SHA_size_binding")
        selected.append({"catalog_index": index, "raw": raw, "pages_path": expected_pages, "stream_manifest_path": expected_manifest})
    require(sha(protocol_path) == protocol_sha, "protocol_changed_after_verification")
    return files, selected, scope


def run(protocol_path, out):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    require(not out.exists() and out.resolve().is_relative_to(ROOT / PREFIX), "new_exclusive_scoped_output")
    retained = protocol_path.read_bytes()
    protocol_sha = hashlib.sha256(retained).hexdigest()
    protocol = json.loads(retained)
    files, selected, scope = verify(protocol, protocol_path, protocol_sha)
    out.mkdir(parents=True)
    (out / "receipts").mkdir()
    save(out / "verification-before-render.json", {"status": "PASS_FROZEN9_BEFORE_PDF_OPEN", "protocol_sha256": protocol_sha,
                                                 "indices": list(INDICES), "page0": PAGE0, "scope_count": 18, "limits": LIMITS})
    receipts = []
    for row in selected:
        require(len(receipts) < 9 and sha(protocol_path) == protocol_sha, "render_cap_or_protocol_changed")
        metadata = files.read(row["stream_manifest_path"])["pages.jsonl.gz"]
        pages = inventory_pages(files, row["pages_path"], metadata)
        raw = row["raw"]
        raw_path = safe(raw["raw_path"], hash_PDF_only=True)
        require(sha(raw_path) == raw["file"]["sha256"], "selected_raw_changed_before_open")
        with raw_path.open("rb") as handle:
            reader = PdfReader(handle, strict=True)
            require(not reader.is_encrypted and len(reader.pages) == 8, "pypdf_exact8_unencrypted")
            observed_geometry = []
            for page0, saved in enumerate(pages):
                page = reader.pages[page0]
                observed = {"MediaBox": [float(v) for v in page.mediabox], "CropBox": [float(v) for v in page.cropbox],
                            "pypdf_rotation": int(page.get("/Rotate", 0)), "UserUnit": float(page.get("/UserUnit", 1))}
                check_geometry(saved, observed)
                observed_geometry.append(observed)
        with pdfium.PdfDocument(str(raw_path)) as document:
            require(len(document) == 8, "native_exact8_pages")
            page = document[PAGE0]
            bitmap = image = None
            try:
                native = {"width": float(page.get_width()), "height": float(page.get_height()), "rotation": page.get_rotation(),
                          "effective_bbox": list(page.get_bbox()),
                          "MediaBox": page.get_mediabox(fallback_ok=False), "CropBox": page.get_cropbox(fallback_ok=False)}
                native["MediaBox"] = list(native["MediaBox"]) if native["MediaBox"] is not None else None
                native["CropBox"] = list(native["CropBox"]) if native["CropBox"] is not None else None
                check_geometry(pages[PAGE0], observed_geometry[PAGE0], native)
                dimensions = png_size(native["width"], native["height"])
                bitmap = page.render(scale=SCALE, rotation=0, crop=(0, 0, 0, 0))
                image = bitmap.to_pil()
                name = f"{row['catalog_index']:03d}-page08.png"
                png = save_png(out / name, image, dimensions)
            finally:
                if image is not None:
                    image.close()
                if bitmap is not None:
                    bitmap.close()
                page.close()
        index = row["catalog_index"]
        receipt = {"catalog_index": index, "source_page0": PAGE0, "source_pdf_path": raw["raw_path"], "source_pdf_sha256": raw["file"]["sha256"],
                   "source_inventory_pages_path": row["pages_path"], "source_inventory_pages_sha256": files.bindings[row["pages_path"]],
                   "scope_path": protocol["scope_path"], "scope_sha256": files.bindings[protocol["scope_path"]],
                   "scope_backlinks": [r for r in scope["scopes"] if r["catalog_index"] == index],
                   "png_path": name, **png, "scale": SCALE, "native_render_calls": 1, "PDF_page_count": 8,
                   "pypdf_geometry_all8": observed_geometry, "native_geometry": native,
                   "native_box_comparison": "Saved float64 box coordinates rounded explicitly to IEEE754 float32 (PDFium FS_RECTF/API precision). Missing optional native boxes recorded as null, no fallback success claim.",
                   "native_size_comparison": "Exact same-runtime stored PDFium dimensions; PNG uses ceil(native dimension*3).",
                   "full_page_no_crop_overlay_caption": True, "protocol_sha256": protocol_sha,
                   "printed_date": None, "printed_date_status": "NOT_READ_BY_RENDERER", "original_image_reading_pending": True}
        save(out / "receipts" / f"{index:03d}-07.json", receipt)
        receipts.append(receipt)
    same([r["catalog_index"] for r in receipts], list(INDICES), "all9_render_receipts")
    same([s for r in receipts for s in r["scope_backlinks"]], scope["scopes"], "all18_scope_receipt_backlinks")
    files.verify()
    runtime_verify(protocol["runtime"])
    require(sha(protocol_path) == protocol_sha, "protocol_changed_before_publish")
    for receipt in receipts:
        require(sha(out / receipt["png_path"]) == receipt["png_sha256"], "saved_PNG_changed")
        same(json.loads((out / "receipts" / f"{receipt['catalog_index']:03d}-07.json").read_bytes()), receipt, "saved_receipt_changed")
    summary = {"status": "RENDERED9_HELD_AUXILIARY_PAGES_PENDING_TWO_READER_QA", "protocol_sha256": protocol_sha,
               "selected_PDFs": 9, "pages": 9, "scopes": 18, "scale": SCALE, "receipts": receipts,
               "all_bound_inputs_and_runtime_before_after_equal": True, "original_HELD_outputs_changed": False,
               "PDF_authoring": 0, "crops_or_overlays": 0, "new_text_extractions": 0,
               "payout_pairs_generated": 0, "teacher_reads": 0, "new_labels_released": 0,
               "ML_fits": 0, "ROI_scores": 0, "HTTP_calls": 0, "DB_calls": 0, "can_adopt": False,
               "not_full_monetary_QA": True}
    save(out / "summary.json", summary)
    save(out / "files-sha256.json", {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    return {"status": summary["status"], "pages": 9, "scopes": 18}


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
            save(args.out / "global-failure.json", {"status": "GLOBAL_STOP_NO_AUTOMATIC_RETRY", "exception_type": type(exc).__name__, "partial_images_are_not_complete9": True, "retry_authorized": False})
        raise
    print(json.dumps(result))


if __name__ == "__main__":
    main()
