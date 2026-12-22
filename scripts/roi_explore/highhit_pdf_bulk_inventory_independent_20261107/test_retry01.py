"""One synthetic regression for the saved font-mode4field schema; no corpus read."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).with_name("audit_retry01.py")
SPEC = importlib.util.spec_from_file_location("independent_inventory_retry01", SOURCE)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class FontModeSchema(unittest.TestCase):
    def test_four_field_font_mode_is_verified_by_document_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "000").mkdir()
            (root / "000/failure.json").write_text("{}")
            common = {
                "input_sha256_before": "a" * 64,
                "input_sha256_after": "a" * 64,
                "extract_ready": False,
                "future_extraction_support": False,
                "payout_pairs_generated": 0,
                "labels_generated": 0,
                "renders": 0,
                "inventory_complete": False,
                "parser_status": "HELD_NO_RETRY",
                "font_alias_modes_ambiguous": {},
            }
            manifest = {
                "href": "synthetic",
                "raw_path": "synthetic",
                "file": {"sha256": "a" * 64},
            }
            ledger = {
                **common,
                "catalog_index": 0,
                "href": manifest["href"],
                "raw_path": manifest["raw_path"],
            }
            streams = {name: [] for name in audit.NAMES}
            stream_manifest = {
                name + ".jsonl.gz": {"uncompressed_bytes": 0} for name in audit.NAMES
            }

            def saved_json(path):
                if path.name == "summary.json":
                    return copy.deepcopy(common)
                if path.name == "ledger-000.json":
                    return copy.deepcopy(ledger)
                if path.name == "stream-manifest.json":
                    return copy.deepcopy(stream_manifest)
                raise AssertionError("Unexpected synthetic read")

            def saved_stream(path, expected):
                return copy.deepcopy(streams[path.name.removesuffix(".jsonl.gz")])

            for mode in [
                None,
                {"stream_dict": {"/Length": 17}, "stream_sha256": "b" * 64},
            ]:
                font = {
                    "page0": 0,
                    "resource": "/F0",
                    "classification": "nonembedded_or_unavailable",
                    "embedded": [],
                    "subtype": "/Type0",
                    "encoding": "/Identity-H",
                    "ToUnicode_present": mode is not None,
                    "ToUnicode_stream_sha256": None if mode is None else "b" * 64,
                    "ToUnicode_mode": mode,
                }
                declared = {
                    "Encoding": font["encoding"],
                    "ToUnicode_present": font["ToUnicode_present"],
                    "ToUnicode_stream_sha256": font["ToUnicode_stream_sha256"],
                    "ToUnicode_mode": font["ToUnicode_mode"],
                }
                font["alias_mode_sha256"] = hashlib.sha256(
                    json.dumps(
                        declared,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                        allow_nan=False,
                    ).encode()
                ).hexdigest()
                streams["fonts"] = [font]
                with (
                    patch.object(audit, "RUN", root),
                    patch.object(audit, "read", side_effect=saved_json),
                    patch.object(audit, "decode_stream", side_effect=saved_stream),
                ):
                    result = audit.audit_document(
                        0,
                        manifest,
                        {"original_race_ids": []},
                        ledger,
                        set(),
                        set(),
                        {"uncompressed_jsonl_bytes_per_document": 100},
                    )
                    self.assertEqual(result["parser_status"], "HELD_NO_RETRY")
                    self.assertEqual(
                        result["fontclasses"], {"nonembedded_or_unavailable": 1}
                    )
                    streams["fonts"][0]["ToUnicode_mode"] = {"changed": True}
                    with self.assertRaisesRegex(ValueError, "font_mode_hash"):
                        audit.audit_document(
                            0,
                            manifest,
                            {"original_race_ids": []},
                            ledger,
                            set(),
                            set(),
                            {"uncompressed_jsonl_bytes_per_document": 100},
                        )


if __name__ == "__main__":
    unittest.main()
