"""Only fake metadata/streams and a tiny synthetic PNG; no PDF opened."""

import copy
import ctypes
import gzip
import hashlib
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image


SOURCE = Path(__file__).with_name("render.py")
SPEC = importlib.util.spec_from_file_location("held_auxiliary_renderer_synthetic", SOURCE)
renderer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(renderer)


def scope():
    return {"status": "ALL_INITIAL_HELD_AUXILIARY_SCOPES_FIXED_FOR_ORIGINAL_IMAGE_QA",
            "source_summary_sha256": "0" * 64, "selection": "synthetic fixed queue, no amounts",
            "scopes": [{"catalog_index": index, "page0": 7, "column": column} for index in renderer.INDICES for column in (0, 1)],
            "pages": [{"catalog_index": index, "page0": 7} for index in renderer.INDICES],
            "scope_count": 18, "page_count": 9, "new_labels_released": 0}


def geometry():
    box = [0., 0., 841.8898, 595.2756]
    saved = {"MediaBox": box, "CropBox": box[:], "rotation": 0, "pypdf_rotation": 0,
             "UserUnit": 1., "width": ctypes.c_float(box[2]).value, "height": ctypes.c_float(box[3]).value}
    observed = {k: copy.deepcopy(saved[k]) for k in ("MediaBox", "CropBox", "pypdf_rotation", "UserUnit")}
    native = {"width": saved["width"], "height": saved["height"], "rotation": 0,
              "effective_bbox": [ctypes.c_float(v).value for v in box],
              "MediaBox": [ctypes.c_float(v).value for v in box], "CropBox": None}
    return saved, observed, native


class Synthetic(unittest.TestCase):
    def test_fixed9_pages_and_all18_column_backlinks(self):
        selected, scopes = renderer.queue(scope(), "0" * 64)
        self.assertEqual(len(selected), 9)
        self.assertEqual(len(scopes), 18)
        self.assertEqual([p["catalog_index"] for p in selected], [5, 13, 21, 29, 38, 44, 52, 60, 69])
        for mutation in ("duplicate", "page", "column", "type", "source", "extra"):
            record = scope()
            if mutation == "duplicate":
                record["pages"][-1] = record["pages"][0]
            elif mutation == "page":
                record["pages"][0]["page0"] = 6
            elif mutation == "column":
                record["scopes"][1]["column"] = 0
            elif mutation == "type":
                record["page_count"] = True
            elif mutation == "source":
                record["source_summary_sha256"] = "1" * 64
            else:
                record["extra"] = None
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                renderer.queue(record, "0" * 64)

    def test_metadata_exact_and_native_float32_geometry(self):
        saved, observed, native = geometry()
        renderer.check_geometry(saved, observed, native)
        self.assertNotEqual(native["effective_bbox"][2], saved["MediaBox"][2])
        for mutation in ("metadata", "rotation", "UserUnit", "crop", "native", "native_box"):
            stored, current, page = geometry()
            if mutation == "metadata":
                current["MediaBox"][2] += .000001
            elif mutation == "rotation":
                current["pypdf_rotation"] = 90
            elif mutation == "UserUnit":
                current["UserUnit"] = 2.
            elif mutation == "crop":
                stored["CropBox"][0] = current["CropBox"][0] = 1.
            elif mutation == "native":
                page["width"] += .000001
            else:
                page["effective_bbox"][2] += .000001
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                renderer.check_geometry(stored, current, page)

    def test_native_dimensions_ceil_pixels_cap_and_optional_boxes(self):
        saved, observed, native = geometry()
        native["MediaBox"] = None
        renderer.check_geometry(saved, observed, native)
        expected = math.ceil(saved["width"] * 3.), math.ceil(saved["height"] * 3.)
        self.assertEqual(renderer.png_size(saved["width"], saved["height"]), expected)
        for dims in ((0, 1), (-1, 1), (float("nan"), 1), (100000, 100000), (True, 10)):
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                renderer.png_size(*dims)

    def test_tiny_PNG_exclusive_write_roundtrip_and_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp, Image.new("RGB", (9, 11), "white") as image:
            path = Path(tmp) / "synthetic.png"
            receipt = renderer.save_png(path, image, (9, 11))
            self.assertEqual(receipt["png_dimensions"], [9, 11])
            self.assertEqual(receipt["png_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                renderer.save_png(path, image, (9, 11))
            with self.assertRaisesRegex(ValueError, "PNG_dimensions"):
                renderer.save_png(Path(tmp) / "wrong.png", image, (9, 10))

    def test_fake8_row_inventory_content_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.jsonl.gz"
            rows = [{"page0": n} for n in range(8)]
            data = b"".join(renderer.canonical(row) + b"\n" for row in rows)
            path.write_bytes(gzip.compress(data, mtime=0))
            metadata = {"records": 8, "uncompressed_bytes": len(data), "uncompressed_sha256": hashlib.sha256(data).hexdigest(), "compressed_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            class Files:
                bindings = {"fixture": metadata["compressed_sha256"]}

                def path(self, name):
                    return path
            self.assertEqual(renderer.inventory_pages(Files(), "fixture", metadata), rows)
            with self.assertRaisesRegex(ValueError, "full_content_SHA"):
                renderer.inventory_pages(Files(), "fixture", {**metadata, "records": 7})
            path.write_bytes(gzip.compress(data + renderer.canonical({"page0": 8}) + b"\n", mtime=0))
            with self.assertRaisesRegex(ValueError, "cap_no_truncation"):
                renderer.inventory_pages(Files(), "fixture", metadata)


if __name__ == "__main__":
    unittest.main()
