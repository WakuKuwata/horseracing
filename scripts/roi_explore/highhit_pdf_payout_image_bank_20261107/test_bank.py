"""Unexecuted synthetic fixtures: metadata/PIL only, no original PDF/value reads."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


SOURCE = Path(__file__).with_name("bank.py")
SPEC = importlib.util.spec_from_file_location("payout_image_bank_synthetic", SOURCE)
bank = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bank)


def page(page0=0):
    return {"page0": page0, "width": 300., "height": 200., "rotation": 0, "pypdf_rotation": 0,
            "UserUnit": 1., "MediaBox": [0., 0., 300., 200.], "CropBox": [0., 0., 300., 200.],
            "columns": [{"column": c, "header_candidates": [{"baseline": 170., "span": 2.3}],
                         "printed_headcounts": [{"baseline": 80.}]} for c in (0, 1)]}


def documents():
    long = {5, 13, 21, 29, 38, 44, 52, 60, 69}
    return {i: [page(p) for p in range(8 if i in long else 7)] for i in range(70)}


class Synthetic(unittest.TestCase):
    def test_all420_840_105_and_metadata_only_fallback(self):
        data = documents()
        data[53][3]["columns"][1]["header_candidates"] = []
        result = bank.make_manifest(data)
        self.assertEqual(len(result["pages"]), 420)
        self.assertEqual([c["id"] for c in result["cards"]], bank.all_ids())
        self.assertEqual(len(result["batches"]), 105)
        self.assertEqual([i for b in result["batches"] for i in b["ids"]], bank.all_ids())
        fallback = next(c for c in result["cards"] if c["id"] == "D053-P03-C1")
        self.assertEqual(fallback["viewport_status"], "VIEWPORT_UNRESOLVED_FULL_COLUMN")
        self.assertEqual([r["region"] for r in fallback["regions"]], ["full_column"])
        self.assertNotIn("positive_pairs", json.dumps(result))
        with self.assertRaisesRegex(ValueError, "all70"):
            bank.make_manifest({0: data[0]})

    def test_outward_pixels_region_separation_and_oversize_reading(self):
        selected = bank.viewport(0, page(), 0)
        self.assertEqual(selected["regions"][0]["PDF_rect"], [0, 146., 152., 200.])
        self.assertEqual(selected["regions"][1]["PDF_rect"], [0, 0, 152., 92.])
        self.assertEqual(selected["regions"][1]["pixel_rect"], [0, 324, 456, 600])
        whole = bank.rectangle_pixels([0, 0, 300., 200.], 300., 200.)
        self.assertEqual(whole, [0, 0, 900, 600])
        with self.assertRaisesRegex(ValueError, "outside_original"):
            bank.rectangle_pixels([0, -1, 300., 200.], 300., 200.)
        wrong = page()
        wrong["columns"][0]["printed_headcounts"][0]["baseline"] = 160
        self.assertEqual(bank.viewport(0, wrong, 0)["regions"][0]["region"], "full_column")
        cards = [{"id": f"C{i}", "card_dimensions": dims} for i, dims in enumerate(([900, 600], [900, 600], [900, 900], [900, 900], [1900, 100]))]
        self.assertEqual(bank.reading_groups(cards), [["C0", "C1"], ["C2"], ["C3"], ["C4"]])

    def test_card_pixel_copy_caption_and_no_mode_conversion(self):
        selected = bank.viewport(0, page(), 0)
        with Image.new("RGB", (900, 600), (12, 34, 56)) as original:
            original.putpixel((100, 350), (250, 1, 99))
            card, traces = bank.card_image(original, selected, bank.caption_font())
            try:
                for trace in traces:
                    with original.crop(tuple(trace["pixel_rect"])) as src, card.crop(tuple(trace["destination_rect"])) as dst:
                        self.assertEqual(src.mode, dst.mode)
                        self.assertEqual(src.tobytes(), dst.tobytes())
            finally:
                card.close()
        with Image.new("RGBA", (10, 10), (10, 20, 30, 100)) as translucent:
            with self.assertRaisesRegex(ValueError, "opaque_RGBA"):
                bank.validate_image(translucent)
        with Image.new("RGB", (300, 30), "white") as canvas:
            with self.assertRaisesRegex(ValueError, "technical_caption_ID_only"):
                bank.label(canvas, "horse=1 yen=100", bank.caption_font())

    def test_public_manifest_omits_private_subset_and_output_tamper_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = bank.Output(Path(tmp))
            cards = [bank.viewport(0, page(), c) for c in (0, 1)]
            with Image.new("RGB", (900, 600), "white") as image:
                source = output.png("public/fullpages/000-00.png", image)
            receipts = [{"catalog_index": 0, "page0": 0, "source_pdf_sha256": "a" * 64, "image": source}]
            counts = bank.cards_and_sheets(output, {"cards": cards}, receipts, {cards[0]["id"]}, "smoke")
            self.assertEqual(counts[0], 2)
            self.assertEqual(counts[3], 1)
            reader = json.loads((Path(tmp) / "public/reader-manifest.json").read_bytes())
            text = json.dumps(reader)
            self.assertNotIn("coordinator-only/", text)
            self.assertNotIn("exception", text)
            self.assertEqual([c["id"] for c in reader["cards"]], [c["id"] for c in cards])
            self.assertIsNone(reader["schema"]["WIN_pairs"])
            self.assertIsNone(reader["schema"]["PLACE_pairs"])
            self.assertNotIn("expected_count", reader["schema"])
            output.verify()
            path = Path(tmp) / source["path"]
            path.write_bytes(path.read_bytes() + b"synthetic tamper")
            with self.assertRaisesRegex(ValueError, "saved_output_changed"):
                output.verify()

    def test_output_caps_and_exclusive_prefix_are_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = bank.Output(Path(tmp))
            output.json("coordinator-only/one.json", {"x": 1})
            with self.assertRaises(FileExistsError):
                output.json("coordinator-only/one.json", {"x": 2})
            with patch.dict(bank.LIMITS, {"output_bytes": output.bytes}):
                with self.assertRaisesRegex(ValueError, "byte_cap_no_truncation"):
                    output.json("coordinator-only/partial.json", {"x": 3})
            with self.assertRaisesRegex(ValueError, "actual_output_file_set"):
                output.verify()

    def test_smoke_reuse_frozen_protocol_source_reviews_and_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            name = bank.ARTIFACT + "smoke-synthetic"
            folder = root / name
            folder.mkdir(parents=True)
            proto_name, view_name = "artifacts/highhit-fake/smoke-protocol.json", "artifacts/highhit-fake/viewports.json"
            selected = (bank.SOURCE, bank.TEST, bank.HELPER, bank.PLAN, bank.PARENT_PLAN, view_name)
            bindings = {key: hashlib.sha256(key.encode()).hexdigest() for key in selected}
            bindings[proto_name] = "d" * 64
            runtime = {"synthetic": True}
            proto = {"phase": "smoke", "runtime": runtime, "limits": bank.LIMITS, "inputs_and_source_sha256": dict(bindings)}
            summary_name = name + "/coordinator-only/summary.json"
            summary = {"phase": "smoke", "status": "IMAGE_BANK_COMPLETE_PENDING_READINGS", "new_native_calls": 6, "inherited_native_images": 0,
                       "native_spec": bank.RENDER_SPEC, "protocol_sha256": bindings[proto_name]}
            content = {proto_name: proto, summary_name: summary}
            for p in range(6):
                image_name = f"public/fullpages/049-{p:02d}.png"
                image_path = folder / image_name
                image_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.new("RGB", (2, 2), "white") as image:
                    image.save(image_path, format="PNG")
                full_image_name = name + "/" + image_name
                bindings[full_image_name] = hashlib.sha256(image_path.read_bytes()).hexdigest()
                content[name + f"/coordinator-only/native/049-{p:02d}.json"] = {"catalog_index": 49, "page0": p, "native_calls_this_run": 1,
                    "native_spec": bank.RENDER_SPEC, "source_sha256": bindings[bank.SOURCE], "protocol_sha256": bindings[proto_name],
                    "image": {"path": image_name, "png_sha256": bindings[full_image_name]}}
            for path, value in list(content.items()):
                if path.startswith(name + "/"):
                    target = root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(value))
                    bindings[path] = hashlib.sha256(target.read_bytes()).hexdigest()
            manifest = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob("*") if p.is_file()}
            manifest_name = name + "/coordinator-only/files-sha256.json"
            (root / manifest_name).write_text(json.dumps(manifest))
            content[manifest_name] = manifest
            ids = [bank.technical_id(49, p, c) for p in range(6) for c in (0, 1)]
            for who in ("parent", "independent"):
                content[f"artifacts/highhit-fake/{who}.json"] = {"status": "PASS_SMOKE_VIEWPORT12_NO_MONETARY_CERTIFICATE", "images_complete_and_uncut": True,
                    "prior_pilot_exposure_disclosed": True, "card_ids": ids, "smoke_summary_sha256": bindings[summary_name]}
            class Files:
                def __init__(self):
                    self.bindings = bindings

                def read(self, path):
                    return content[path]
            protocol = {"runtime": runtime, "limits": bank.LIMITS, "viewport_manifest_path": view_name,
                "smoke_reuse": {"root": name, "protocol_path": proto_name, "parent_review_path": "artifacts/highhit-fake/parent.json", "independent_review_path": "artifacts/highhit-fake/independent.json"}}
            with patch.object(bank, "ROOT", root):
                self.assertEqual(list(bank.smoke_receipts(Files(), protocol)), list(range(6)))
                bad = content["artifacts/highhit-fake/independent.json"]
                bad["images_complete_and_uncut"] = False
                with self.assertRaisesRegex(ValueError, "two_reader_smoke_approval"):
                    bank.smoke_receipts(Files(), protocol)
                bad["images_complete_and_uncut"] = True
                (folder / "extra.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "actual_file_closure"):
                    bank.smoke_receipts(Files(), protocol)


if __name__ == "__main__":
    unittest.main()
