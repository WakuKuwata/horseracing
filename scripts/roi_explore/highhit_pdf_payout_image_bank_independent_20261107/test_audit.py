"""Synthetic PNG/metadata only; no primary imports or original data reads."""

import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


SPEC = importlib.util.spec_from_file_location("independent_image_audit", Path(__file__).with_name("audit.py"))
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def page():
    return {"width": 300.0, "height": 200.0, "page0": 0, "rotation": 0,
            "pypdf_rotation": 0, "UserUnit": 1.0,
            "MediaBox": [0.0, 0.0, 300.0, 200.0], "CropBox": [0.0, 0.0, 300.0, 200.0],
            "columns": [{"column": c, "header_candidates": [{"baseline": 170.0}],
                         "printed_headcounts": [{"baseline": 80.0}]} for c in (0, 1)]}


class Synthetic(unittest.TestCase):
    def test_independent_viewport_rounding_fallback_and_finite(self):
        row = audit.viewport(0, page(), 0)
        self.assertEqual(row["regions"][0]["pixel_rect"], [0, 0, 456, 162])
        self.assertEqual(row["regions"][1]["pixel_rect"], [0, 324, 456, 600])
        self.assertEqual(row["regions"][1]["destination_rect"], [0, 198, 456, 474])
        self.assertEqual(row["card_dimensions"], [456, 474])
        self.assertEqual(audit.pixel_rect([0.1, 0.2, 4.1, 6.2], 10, 10), [0, 11, 13, 30])
        missing = page()
        missing["columns"][1]["printed_headcounts"] = []
        full = audit.viewport(1, missing, 1)
        self.assertEqual(full["viewport_status"], "VIEWPORT_UNRESOLVED_FULL_COLUMN")
        self.assertEqual(full["card_dimensions"], [456, 624])
        malformed = page()
        malformed["columns"][0]["header_candidates"][0]["baseline"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite_anchor"):
            audit.viewport(0, malformed, 0)

    def test_greedy_groups_and_two_column_placement(self):
        cards = [{"id": f"C{i}", "card_dimensions": d} for i, d in enumerate(([900, 600], [800, 600], [900, 900], [900, 900], [1900, 100]))]
        self.assertEqual([[c["id"] for c in g] for g in audit.reading_groups(cards)], [["C0", "C1"], ["C2"], ["C3"], ["C4"]])
        dims, places = audit.placement(cards[:3], 2)
        self.assertEqual(dims, [1824, 1524])
        self.assertEqual(places[1]["destination_rect"], [924, 0, 1724, 600])
        self.assertEqual(places[2]["destination_rect"], [0, 624, 900, 1524])
        self.assertEqual(len(audit.all_ids()), len(set(audit.all_ids())))
        self.assertEqual(len(audit.all_ids()), 840)

    def test_exact_pixel_regions_padding_and_caption(self):
        with Image.new("RGB", (30, 40), "white") as first, Image.new("RGB", (30, 40), "white") as second:
            first.putpixel((4, 8), (1, 2, 3))
            second.putpixel((4, 8), (1, 2, 3))
            audit.pixel_equal(first, [0, 0, 30, 40], second, [0, 0, 30, 40])
            audit.white_complement(first, [[0, 0, 10, 20]])
            with self.assertRaisesRegex(ValueError, "nonwhite_padding"):
                audit.white_complement(first, [])
            second.putpixel((4, 8), (1, 2, 4))
            with self.assertRaisesRegex(ValueError, "pixel_correspondence"):
                audit.pixel_equal(first, [0, 0, 30, 40], second, [0, 0, 30, 40])
            with self.assertRaisesRegex(ValueError, "nonoverlap"):
                audit.white_complement(first, [[0, 0, 20, 20], [10, 0, 30, 20]])
        from PIL import ImageDraw, ImageFont
        with Image.new("RGB", (400, 50), "white") as card:
            draw = ImageDraw.Draw(card)
            font = ImageFont.load_default(size=18)
            box = draw.textbbox((0, 0), "D000-P00-C0", font=font)
            draw.text((4 - box[0], -box[1]), "D000-P00-C0", fill="black", font=font)
            audit.caption_check(card, "D000-P00-C0")
            with self.assertRaisesRegex(ValueError, "pixel_correspondence"):
                audit.caption_check(card, "D000-P00-C1")

    def test_PNG_integrity_mode_and_alpha_without_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "synthetic.png"
            with Image.new("RGB", (5, 7), (2, 3, 4)) as im:
                im.save(p)
            record = {"path": "public/synthetic.png", "png_dimensions": [5, 7], "png_sha256": audit.sha(p), "png_bytes": p.stat().st_size}
            with audit.image_open(p, record) as im:
                self.assertEqual(im.getpixel((0, 0)), (2, 3, 4))
            with Image.new("RGBA", (5, 7), (2, 3, 4, 100)) as im:
                im.save(p)
            record.update(png_sha256=audit.sha(p), png_bytes=p.stat().st_size)
            with self.assertRaisesRegex(ValueError, "opaque_alpha"):
                audit.image_open(p, record)
            p.write_bytes(p.read_bytes() + b"tamper")
            record["png_bytes"] = p.stat().st_size
            with self.assertRaisesRegex(ValueError, "PNG_SHA"):
                audit.image_open(p, record)

    def test_frozen_gzip_and_exact_output_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "artifacts/highhit-pdf-payout-image-bank-20261107/synthetic"
            folder.mkdir(parents=True)
            name = str(folder.relative_to(root))
            data = b'{"page0":0}\n'
            path = folder / "pages.jsonl.gz"
            path.write_bytes(gzip.compress(data))
            manifest_name = name + "/coordinator-only/files-sha256.json"
            (root / manifest_name).parent.mkdir()
            audit.save(root / manifest_name, {"pages.jsonl.gz": audit.sha(path)})
            values = {str(p.relative_to(root)): audit.sha(p) for p in folder.rglob("*") if p.is_file()}
            with patch.object(audit, "ROOT", root):
                files = audit.Frozen(values)
                files.verify()
                rows = audit.metadata_stream(files, name + "/pages.jsonl.gz", {"compressed_sha256": audit.sha(path), "records": 1, "uncompressed_bytes": len(data), "uncompressed_sha256": hashlib.sha256(data).hexdigest()})
                self.assertEqual(rows, [{"page0": 0}])
                self.assertEqual(len(audit.closure(files, name)), 1)
                (folder / "nested").mkdir()
                (folder / "nested/files-sha256.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "actual_file_closure"):
                    audit.closure(files, name)

    def test_failure_return_is_aggregate_and_details_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            proto = root / "bad-protocol.json"
            proto.write_text("{}")
            out = root / audit.PREFIX / "synthetic-failure"
            with patch.object(audit, "ROOT", root):
                result = audit.run(proto, out)
                self.assertEqual(result, {"status": "FAIL_NO_AUTOMATIC_RETRY", "phase": "freeze", "errorclass": "ValueError"})
                failure = json.loads((out / "coordinator-private-failure.json").read_bytes())
                self.assertIn("audit_protocol_keys", failure["traceback"])
                self.assertNotIn("traceback", result)
                with patch.object(audit, "run", side_effect=ValueError("private technical identifier")), patch.object(sys_module(), "argv", ["audit.py", "--protocol", str(proto), "--out", str(out)]), patch("sys.stdout", new_callable=io.StringIO) as output:
                    self.assertEqual(audit.main(), 1)
                    self.assertNotIn("identifier", output.getvalue())
                    self.assertEqual(json.loads(output.getvalue())["errorclass"], "ValueError")


def sys_module():
    import sys
    return sys


if __name__ == "__main__":
    unittest.main()
