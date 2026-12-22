"""Small independent-oracle checks; no primary module or corpus outputs opened."""

import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "independent_inventory_audit", Path(__file__).with_name("audit.py")
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AuditHelpers(unittest.TestCase):
    def directory(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_compressed_and_content_hashes_bytes_and_counts_are_independent(self):
        path = self.directory() / "stream.gz"
        rows = [{"scope": "synthetic", "n": 1}, {"scope": "synthetic", "n": 2}]
        content = b"".join(json.dumps(x).encode() + b"\n" for x in rows)
        with path.open("wb") as f:
            with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as z:
                z.write(content)
        expected = {
            "compressed_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "uncompressed_sha256": hashlib.sha256(content).hexdigest(),
            "uncompressed_bytes": len(content),
            "records": 2,
        }
        self.assertEqual(audit.decode_stream(path, expected), rows)
        for key, value in [
            ("records", 3),
            ("uncompressed_bytes", 1),
            ("uncompressed_sha256", "0" * 64),
            ("compressed_sha256", "0" * 64),
        ]:
            bad = copy.deepcopy(expected)
            bad[key] = value
            with self.assertRaises(ValueError):
                audit.decode_stream(path, bad)

    def test_exact_glyph_has_no_rounding_or_signed_zero_normalization(self):
        original = {
            "fontMatrix": [0.001, 0.0, 0.0, 0.001, 0.0, 0.0],
            "advance": 1000.0,
            "path": [
                ["moveTo", [[0.0, 0.0]]],
                ["lineTo", [[1.0, 1.0]]],
                ["closePath", []],
            ],
        }
        first = audit.payload_signature(original)
        modified = copy.deepcopy(original)
        modified["advance"] += 1e-10
        self.assertNotEqual(first, audit.payload_signature(modified))
        modified = copy.deepcopy(original)
        modified["fontMatrix"][1] = -0.0
        self.assertNotEqual(first, audit.payload_signature(modified))
        modified = copy.deepcopy(original)
        modified["path"].pop()
        with self.assertRaises(ValueError):
            audit.payload_signature(modified)

    def test_grouping_uses_fixed_top_and_independent_x_order(self):
        rows = [
            {"index": 0, "x": 2, "y": 100.0, "token": "a"},
            {"index": 1, "x": 1, "y": 98.0, "token": "b"},
            {"index": 2, "x": 3, "y": 96.0, "token": "c"},
        ]
        observed = audit.grouped(rows, 3.0)
        self.assertEqual([r["text"] for r in observed], ["ba", "c"])
        self.assertEqual([r["span"] for r in observed], [2.0, 0.0])

    def test_six_explicit_header_venues_and_date_mismatch_do_not_invent_ids(self):
        for venue in audit.VENUES:
            catalog = {
                "venue_japanese": venue,
                "kai": 5,
                "nichime": 5,
                "date_from_local_race_metadata": "2024-10-19",
            }
            observed = audit.header(f"10月19日（2024年5{venue}）第5日第12競走", catalog)
            self.assertEqual(observed["status"], "matches_saved_catalog_metadata")
            self.assertFalse(observed["race_id_constructed"])
            catalog["date_from_local_race_metadata"] = "2024-10-20"
            self.assertEqual(
                audit.header(f"10月19日（2024年5{venue}）第5日第12競走", catalog)[
                    "status"
                ],
                "header_catalog_mismatch",
            )

    def test_vector_affine_and_real_closure_are_checked(self):
        path = {
            "object_matrix": [2.0, 0.0, 0.0, 3.0, 10.0, 20.0],
            "segments": [
                {
                    "kind": "move",
                    "local_point": [0.0, 0.0],
                    "transformed_point": [10.0, 20.0],
                    "closed": False,
                },
                {
                    "kind": "line",
                    "local_point": [1.0, 0.0],
                    "transformed_point": [12.0, 20.0],
                    "closed": True,
                },
            ],
            "line_segments": [
                {
                    "start": [10.0, 20.0],
                    "end": [12.0, 20.0],
                    "closure": False,
                    "horizontal_001pt": True,
                },
                {
                    "start": [12.0, 20.0],
                    "end": [10.0, 20.0],
                    "closure": True,
                    "horizontal_001pt": True,
                },
            ],
        }
        audit.vector_check(path)
        path["segments"][1]["transformed_point"][0] += 1e-8
        with self.assertRaises(ValueError):
            audit.vector_check(path)

    def test_runtime_path_scope_rejects_private_settings_before_open(self):
        with self.assertRaisesRegex(ValueError, "runtime_path"):
            audit.verify({}, {"/tmp/private-settings.json": "0" * 64})


if __name__ == "__main__":
    unittest.main()
