"""Synthetic metadata, operands and local streams only; no PDF authoring/opening."""

import ctypes
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
)

SOURCE = Path(__file__).with_name("inventory.py")
spec = importlib.util.spec_from_file_location("bulk_pdf_inventory", SOURCE)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class Sink:
    def __init__(self):
        self.values = []

    def add(self, value):
        self.values.append(value)


class Ref(dict):
    def get_object(self):
        return self


class Stream(Ref):
    def __init__(self, value, data=b"synthetic CFF bytes, not a PDF"):
        super().__init__(value)
        self.data = data

    def get_data(self):
        return self.data


class FakeCFF:
    fontNames = ["synthetic"]

    def decompile(self, data, unused):
        pass

    def __getitem__(self, index):
        class Top:
            CharStrings = type("Strings", (), {"charStrings": {".notdef": None}})()

        return Top()


class InventoryTests(unittest.TestCase):
    def directory(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def sinks(self):
        return {
            name: Sink() for name in ("fonts", "outlines", "unsupported", "font-parity")
        }

    def test_exact_geometry_preserves_small_changes_and_requires_closed_paths(self):
        commands = [("moveTo", [(0, 0)]), ("lineTo", [(1, 1)]), ("closePath", [])]
        payload = inventory.glyph_payload([0.001, 0, 0, 0.001, 0, 0], 600, commands)
        altered = inventory.glyph_payload(
            [0.001, 0, 0, 0.001, 0, 0], 600.000000001, commands
        )
        self.assertNotEqual(
            inventory.digest(inventory.canonical(payload)),
            inventory.digest(inventory.canonical(altered)),
        )
        with self.assertRaisesRegex(inventory.Held, "unclosed_glyph_contour"):
            inventory.glyph_payload([1, 0, 0, 1, 0, 0], 600, commands[:-1])
        with self.assertRaisesRegex(inventory.Held, "nonfinite_glyph"):
            inventory.glyph_payload([1, 0, 0, 1, 0, 0], float("nan"), commands)

    def test_real_pypdf_number_objects_and_differences_errors_not_dropped(self):
        differences = ArrayObject(
            [
                NumberObject(2),
                NameObject("/foo"),
                NumberObject(2),
                NameObject("/bar"),
                NumberObject(256),
                NameObject("/missing"),
            ]
        )
        encoding = DictionaryObject({NameObject("/Differences"): differences})
        self.assertIs(type(inventory.encoding_value(NumberObject(2))), int)
        self.assertIs(type(inventory.encoding_value(FloatObject(1.25))), float)
        font = Ref({"/Subtype": "/Type1", "/Encoding": encoding})
        sinks = self.sinks()
        result = inventory.font_resource(font, 0, "/F1", sinks, set(), set(), {}, {})
        self.assertEqual(result["Differences_code_to_glyph"], {"2": "/foo"})
        reasons = {x["reason"] for x in sinks["unsupported"].values}
        self.assertIn("duplicate_Differences_code", reasons)
        self.assertIn("Differences_code_out_of_byte_range", reasons)
        self.assertIn("unsupported_Differences_sequence", reasons)

    def test_same_font_bytes_different_encoding_and_tounicode_modes_are_ambiguous(self):
        stream = Stream({"/Subtype": "/Type1C"})
        aliases = {}
        sinks = self.sinks()
        seen = {}
        with patch.object(inventory, "CFFFontSet", FakeCFF):
            for index in (2, 3):
                font = Ref(
                    {
                        "/Subtype": "/Type1",
                        "/Encoding": Ref({"/Differences": [index, "/missing"]}),
                        "/FontDescriptor": Ref({"/FontFile3": stream}),
                    }
                )
                inventory.font_resource(
                    font, 0, f"/F{index}", sinks, set(), set(), seen, aliases
                )
        self.assertEqual(len(next(iter(aliases.values()))), 2)
        self.assertTrue(
            any(
                x["reason"] == "same_font_bytes_different_Encoding_or_ToUnicode_mode"
                for x in sinks["unsupported"].values
            )
        )
        self.assertTrue(
            any(
                x["reason"] == "Differences_glyph_not_in_CFF"
                for x in sinks["unsupported"].values
            )
        )

    def test_same_font_bytes_different_tounicode_stream_sha_is_separate_mode(self):
        sinks = self.sinks()
        modes = {}
        stream = Stream({"/Subtype": "/Type1C"})
        for payload in (b"opaque CMap A", b"opaque CMap B"):
            font = Ref(
                {
                    "/Subtype": "/Type1",
                    "/Encoding": NameObject("/StandardEncoding"),
                    "/ToUnicode": Stream({}, data=payload),
                    "/FontDescriptor": Ref({"/FontFile3": stream}),
                }
            )
            inventory.font_resource(font, 0, "/F1", sinks, set(), set(), {}, modes)
        self.assertEqual(len(next(iter(modes.values()))), 2)
        self.assertNotEqual(
            sinks["fonts"].values[0]["ToUnicode_stream_sha256"],
            sinks["fonts"].values[1]["ToUnicode_stream_sha256"],
        )

    def test_alias_ambiguity_disables_rawbyte_applicability_for_every_scope(self):
        scopes = {
            "/F1": {
                "embedded": [
                    {
                        "sha256": "same",
                        "pilot_font_bytes_exact": True,
                        "alias_mode_ambiguous_observed": False,
                    }
                ]
            },
            "/F2": {
                "embedded": [
                    {
                        "sha256": "same",
                        "pilot_font_bytes_exact": True,
                        "alias_mode_ambiguous_observed": True,
                    }
                ]
            },
        }
        self.assertFalse(inventory.known_rawbyte_mode(scopes, "same"))
        self.assertTrue(inventory.known_rawbyte_mode({"/F1": scopes["/F1"]}, "same"))

    def test_raw_textshows_quotes_forms_and_font_stack_are_all_accounted(self):
        operations = [
            (["/F1", 8], b"Tf"),
            ([b"\x02\x03"], b"Tj"),
            ([], b"q"),
            (["/F2", 8], b"Tf"),
            ([[b"a", -10, b"b"]], b"TJ"),
            ([], b"Q"),
            ([b"c"], b"'"),
            ([1, 2, b"d"], b'"'),
            (["/X1"], b"Do"),
            ([], b"Q"),
        ]
        rows, issues = inventory.operation_inventory(
            operations, {"/F1": {}, "/F2": {}}, 0, {"/X1": "/Form"}
        )
        self.assertEqual(
            [
                r["operator"]
                for r in rows
                if r["operator"] in ("Tj", "TJ", "'", '"', "Do")
            ],
            ["Tj", "TJ", "'", '"', "Do"],
        )
        textrows = [r for r in rows if "font_resource" in r]
        self.assertEqual(textrows[2]["font_resource"], "/F1")
        self.assertEqual(textrows[0]["chunks"][0]["raw_hex"], "0203")
        reasons = [x["reason"] for x in issues]
        self.assertEqual(reasons.count("unsupported_quote_text_operator"), 2)
        self.assertIn("Form_or_unresolved_XObject_not_traversed", reasons)
        self.assertIn("unbalanced_graphics_font_stack", reasons)

    def test_two_distinct_font_handles_with_missing_or_same_SHA_keep_separate_counts(
        self,
    ):
        class Text:
            raw = object()

            def close(self):
                pass

        class Page:
            def get_textpage(self):
                return Text()

            def get_width(self):
                return 800

            def get_height(self):
                return 1000

            def get_rotation(self):
                return 0

        def origin(text, index, x, y):
            x._obj.value = 10 + index
            y._obj.value = 100
            return 1

        for fontdata in (None, b"same font bytes"):
            sinks = self.sinks()
            sinks["characters"] = Sink()
            with (
                patch.object(inventory.raw, "FPDFText_CountChars", return_value=2),
                patch.object(
                    inventory.raw,
                    "FPDFText_GetUnicode",
                    side_effect=lambda text, index: 65 + index,
                ),
                patch.object(inventory.raw, "FPDFText_IsGenerated", return_value=0),
                patch.object(
                    inventory.raw,
                    "FPDFText_GetTextObject",
                    side_effect=lambda text, index: ctypes.c_void_p(index + 1),
                ),
                patch.object(
                    inventory.raw,
                    "FPDFTextObj_GetFont",
                    side_effect=lambda obj: ctypes.c_void_p(obj.value + 10),
                ),
                patch.object(
                    inventory.raw, "FPDFText_GetCharOrigin", side_effect=origin
                ),
                patch.object(inventory, "font_bytes", return_value=fontdata),
                patch.object(inventory, "matrix", return_value=[1, 0, 0, 1, 0, 0]),
                patch.object(inventory, "path_inventory", return_value=([], [])),
            ):
                inventory.pdfium_page(Page(), 0, sinks, {}, [], {})
            rows = [row for row in sinks["font-parity"].values if "font_id" in row]
            self.assertEqual([row["character_uses"] for row in rows], [1, 1])
            self.assertEqual([row["font_id"] for row in rows], [0, 1])

    def test_grouping_is_max_minus_min_not_chained_and_headers_never_create_ids(self):
        rows = [
            {"index": i, "x": i, "y": y, "token": str(i)}
            for i, y in enumerate([10, 7.1, 4.2])
        ]
        grouped = inventory.grouped_lines(rows, 3)
        self.assertEqual(len(grouped), 2)
        self.assertLessEqual(max(x["span"] for x in grouped), 3)
        catalog = {
            "venue_japanese": "京都",
            "kai": 5,
            "nichime": 5,
            "date_from_local_race_metadata": "2024-10-19",
        }
        result = inventory.header_observation(
            "10月19日（2024年5京都）第5日第8競走", catalog
        )
        self.assertEqual(result["status"], "matches_saved_catalog_metadata")
        self.assertFalse(result["race_id_constructed"])
        self.assertNotIn("race_id", result)
        self.assertEqual(
            inventory.header_observation("2月30日（2024年5京都）第5日第8競走", catalog)[
                "status"
            ],
            "invalid_calendar_header",
        )

    def test_gzip_rows_content_hash_and_overflow_explicit(self):
        root = self.directory()
        budget = [0]
        writer = inventory.JsonLines(root / "rows.gz", budget)
        row = {"raw_hex": "0203", "unknown_font": True}
        writer.add(row)
        writer.close()
        content = gzip.decompress((root / "rows.gz").read_bytes())
        self.assertEqual(writer.content_hash.hexdigest(), inventory.digest(content))
        self.assertEqual(writer.rows, 1)
        self.assertEqual(json.loads(content), row)
        limited = inventory.JsonLines(
            root / "limit.gz",
            [inventory.LIMITS["uncompressed_jsonl_bytes_per_document"]],
        )
        try:
            with self.assertRaisesRegex(inventory.Held, "document_output_limit"):
                limited.add(row)
            self.assertEqual(limited.rows, 0)
        finally:
            limited.close()

    def test_output_IO_is_not_downgraded_to_CFF_or_document_hold(self):
        class BadSink:
            def add(self, value):
                raise OSError("synthetic output disk failure")

        sinks = self.sinks()
        sinks["outlines"] = BadSink()
        stream = Stream({"/Subtype": "/Type1C"})
        font = Ref(
            {
                "/Subtype": "/Type1",
                "/Encoding": Ref({"/Differences": [2, "/.notdef"]}),
                "/FontDescriptor": Ref({"/FontFile3": stream}),
            }
        )
        with patch.object(inventory, "CFFFontSet", FakeCFF):
            with self.assertRaises(OSError):
                inventory.font_resource(font, 0, "/F1", sinks, set(), set(), {}, {})
        root = self.directory()
        path = root / "input.bin"
        path.write_bytes(b"synthetic metadata only")
        output = root / "out"
        output.mkdir()
        with patch.object(
            inventory, "PdfReader", side_effect=OSError("synthetic failure")
        ):
            with self.assertRaises(OSError):
                inventory.inventory_document(path, output, {}, set(), set())
        self.assertFalse((output / "failure.json").exists())

    def test_document_unknown_is_held_with_stream_manifests_and_no_retry(self):
        root = self.directory()
        source = root / "input.bin"
        source.write_bytes(b"not a PDF; reader is mocked")
        output = root / "out"
        output.mkdir()
        with patch.object(
            inventory,
            "PdfReader",
            side_effect=inventory.Held("unsupported_synthetic_structure"),
        ) as reader:
            result = inventory.inventory_document(source, output, {}, set(), set())
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(result["parser_status"], "HELD_NO_RETRY")
        self.assertFalse(result["inventory_complete"])
        self.assertFalse(result["future_extraction_support"])
        manifest = json.loads((output / "stream-manifest.json").read_text())
        self.assertEqual(len(manifest), 7)
        self.assertTrue(all(x["records"] == 0 for x in manifest.values()))
        self.assertEqual(result["payout_pairs_generated"], 0)

    def test_all70_manifest_and_late_tamper_verified_before_content(self):
        root = self.directory()
        manifest = []
        catalog = []
        bindings = {}
        for index in range(70):
            relative = f"artifacts/highhit-place-pdf-acquisition-20261107/raw/synthetic-{index}.bin"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"synthetic bytes {index}; not a PDF".encode())
            url = f"https://www.jra.go.jp/datafile/seiseki/report/2024/synthetic-{index}.pdf"
            value = inventory.sha(path)
            bindings[relative] = value
            catalog.append({"candidate_pdf_url": url})
            manifest.append(
                {
                    "catalog_index": index,
                    "href": url,
                    "raw_path": relative,
                    "file": {"sha256": value, "size_bytes": path.stat().st_size},
                }
            )
        audit = {
            "status": "PASS_RAW_ONLY_ACQUISITION_SEAL",
            "all_frozen_input_hashes_before_after_unchanged": True,
            "raw_manifest": manifest,
        }
        with patch.object(inventory, "PILOT_SHA", manifest[49]["file"]["sha256"]):
            inventory.verify_manifest(manifest, catalog, audit, bindings, root)
            (root / manifest[69]["raw_path"]).write_bytes(b"late tamper")
            with self.assertRaisesRegex(inventory.Held, "raw_sha_or_size_changed"):
                inventory.verify_manifest(manifest, catalog, audit, bindings, root)

    def test_protocol_file_change_stops_before_parser_and_after_prefix(self):
        root = self.directory()
        protocol = root / "protocol.json"
        protocol.write_text("{}")

        def changed_during_verification(value):
            protocol.write_text('{"changed":true}')
            return [], [], set(), set()

        with (
            patch.object(
                inventory, "verify_inputs", side_effect=changed_during_verification
            ),
            patch.object(inventory, "PdfReader") as reader,
            patch.object(inventory.pdfium, "PdfDocument") as second,
        ):
            with self.assertRaisesRegex(inventory.Held, "protocol_file_changed"):
                inventory.run(protocol, root / "before-open")
        reader.assert_not_called()
        second.assert_not_called()
        self.assertFalse((root / "before-open").exists())
        protocol.write_text("{}")
        source = root / "synthetic.bin"
        source.write_bytes(b"not PDF data, never parsed")
        value = inventory.sha(source)
        row = {
            "catalog_index": 0,
            "href": "synthetic",
            "raw_path": str(source),
            "file": {"sha256": value},
        }

        def changed_after_prefix(*args):
            protocol.write_text('{"changed":true}')
            return {"input_sha256_after": value, "parser_status": "INVENTORIED"}

        result = root / "prefix"
        with (
            patch.object(
                inventory, "verify_inputs", return_value=([row], [{}], set(), set())
            ),
            patch.object(
                inventory, "inventory_document", side_effect=changed_after_prefix
            ),
            patch.object(inventory, "PdfReader") as reader,
            patch.object(inventory.pdfium, "PdfDocument") as second,
            patch.object(
                inventory.sys,
                "argv",
                ["inventory.py", "--protocol", str(protocol), "--out", str(result)],
            ),
        ):
            with self.assertRaisesRegex(inventory.Held, "protocol_file_changed"):
                inventory.main()
        reader.assert_not_called()
        second.assert_not_called()
        self.assertTrue((result / "ledger-000.json").exists())
        self.assertEqual(
            json.loads((result / "global-failure.json").read_text())["status"],
            "GLOBAL_STOP_NO_RETRY",
        )
        self.assertFalse((result / "summary.json").exists())
        self.assertFalse((result / "files-sha256.json").exists())

    def test_global_verification_failure_precedes_any_PDF_parser(self):
        root = self.directory()
        protocol = root / "protocol.json"
        protocol.write_text("{}")
        with (
            patch.object(
                inventory,
                "verify_inputs",
                side_effect=inventory.Held("frozen_input_changed"),
            ),
            patch.object(inventory, "PdfReader") as reader,
            patch.object(inventory.pdfium, "PdfDocument") as second,
        ):
            with self.assertRaisesRegex(inventory.Held, "frozen_input_changed"):
                inventory.run(protocol, root / "out")
        reader.assert_not_called()
        second.assert_not_called()
        self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
