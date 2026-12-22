"""Synthetic paths/JSON/PNG only; no corpus135 or PDF inputs are read."""

import copy
import gzip
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).with_name("contact.py")
spec = importlib.util.spec_from_file_location("anonymous_contact", SOURCE)
contact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contact)


def rectangle(matrix=None):
    return {
        "fontMatrix": matrix or [1, 0, 0, 1, 0, 0],
        "advance": 600.0,
        "path": [
            ["moveTo", [[0, 0]]],
            ["lineTo", [[2, 0]]],
            ["lineTo", [[2, 1]]],
            ["lineTo", [[0, 1]]],
            ["closePath", []],
        ],
    }


class ContactTests(unittest.TestCase):
    def temporary(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_full_affine_aspect_and_yflip_do_not_mutate_signature(self):
        payload = rectangle([2, 1, 0.5, 3, 7, -4])
        before = contact.canonical(payload)
        transformed = contact.transformed_commands(payload)
        self.assertEqual(transformed[1][1][0], [11, -2])
        lines, meta = contact.display_lines(payload)
        self.assertEqual(meta["affine_bbox"], [7, -4, 11.5, 1])
        self.assertEqual(meta["display_scale"], 29)
        self.assertEqual(lines[0][0], [17, 155])
        self.assertEqual(lines[0][1], [133, 97])
        self.assertEqual(contact.canonical(payload), before)
        for matrix in ([0, 1, -1, 0, 0, 0], [-1, 0, 0, 1, 10, 0]):
            self.assertTrue(contact.display_lines(rectangle(matrix))[0])

    def test_cubic24_subdivisions_and_contour_holes(self):
        payload = {
            "fontMatrix": [1, 0, 0, 1, 0, 0],
            "advance": 500,
            "path": [
                ["moveTo", [[0, 0]]],
                ["curveTo", [[0, 1], [1, 1], [1, 0]]],
                ["closePath", []],
            ],
        }
        lines, _ = contact.display_lines(payload)
        self.assertEqual(len(lines[0]), 25)
        self.assertEqual(lines[0][0], [17, 155])
        self.assertEqual(lines[0][-1], [162, 155])
        self.assertEqual(lines[0][12], [89.5, 46.25])
        hole = rectangle()
        hole["path"] += [
            ["moveTo", [[0.5, 0.25]]],
            ["lineTo", [[1.5, 0.25]]],
            ["lineTo", [[1.5, 0.75]]],
            ["lineTo", [[0.5, 0.75]]],
            ["closePath", []],
        ]
        self.assertEqual(len(contact.display_lines(hole)[0]), 8)

    def test_invalid_paths_matrices_bbox_and_caps_reject(self):
        broken = []
        p = rectangle()
        p["path"].pop()
        broken.append((p, "unclosed_contour"))
        p = rectangle()
        p["path"][1][0] = "qCurveTo"
        broken.append((p, "unsupported_path_command"))
        p = rectangle([1, 0, 0, 0, 0, 0])
        broken.append((p, "singular_FontMatrix"))
        p = rectangle()
        p["advance"] = float("nan")
        broken.append((p, "nonfinite"))
        for payload, reason in broken:
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                contact.display_lines(payload)
        flat = rectangle()
        flat["path"] = [
            [cmd, [[x, 0] for x, y in points]] for cmd, points in flat["path"]
        ]
        with self.assertRaisesRegex(ValueError, "degenerate_bbox"):
            contact.display_lines(flat)
        with patch.dict(contact.LIMITS, {"max_path_commands": 2}):
            with self.assertRaisesRegex(ValueError, "path_cap"):
                contact.validate_payload(rectangle())

    def test_exact_payload_dedup_order_and_collision_guard(self):
        first = rectangle()
        second = rectangle()
        second["advance"] += 0.000000001
        one = contact.digest(contact.canonical(first))
        two = contact.digest(contact.canonical(second))
        self.assertNotEqual(one, two)
        registry = {}
        contact.payload_insert(registry, two, second)
        contact.payload_insert(registry, one, first)
        contact.payload_insert(registry, one, copy.deepcopy(first))
        self.assertEqual(contact.cell_order(registry, set()), sorted([one, two]))
        self.assertEqual(len(registry), 2)
        collision = "0" * 64
        with patch.object(contact, "digest", return_value=collision):
            store = {}
            contact.payload_insert(store, collision, first)
            with self.assertRaisesRegex(ValueError, "same_signature_different_payload"):
                contact.payload_insert(store, collision, second)
        with self.assertRaisesRegex(ValueError, "signature_payload_mismatch"):
            contact.payload_insert({}, "f" * 64, first)

    def test_gzip_record_content_and_explicit_byte_caps(self):
        root = self.temporary()
        path = root / "rows.gz"
        content = b'{"signature":"synthetic-only"}\n'
        with gzip.open(path, "wb") as f:
            f.write(content)
        expected = {
            "compressed_sha256": contact.sha(path),
            "records": 1,
            "uncompressed_bytes": len(content),
            "uncompressed_sha256": contact.digest(content),
        }
        self.assertEqual(
            list(contact.jsonl(path, expected, [0])), [{"signature": "synthetic-only"}]
        )
        changed = {**expected, "uncompressed_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "decompressed_stream_contract"):
            list(contact.jsonl(path, changed, [0]))
        with patch.dict(contact.LIMITS, {"max_json_line_bytes": 5}):
            with self.assertRaisesRegex(ValueError, "JSON_line_cap"):
                list(contact.jsonl(path, expected, [0]))

    def test_synthetic135_produce9_PNGs_only_anonymous_cell_labels(self):
        root = self.temporary()
        order = [f"{i:064x}" for i in range(135)]
        provenance = [{"signature": value, "payload": rectangle()} for value in order]
        original = contact.ImageDraw.ImageDraw.text
        labels = []

        def spy(draw, xy, text, *args, **kwargs):
            labels.append(text)
            return original(draw, xy, text, *args, **kwargs)

        with patch.object(
            contact.ImageDraw.ImageDraw, "text", autospec=True, side_effect=spy
        ):
            cells, sheets = contact.render_sheets(order, provenance, root)
        self.assertEqual(len(cells), 135)
        self.assertEqual(len(sheets), 9)
        self.assertEqual(labels, [f"cell{i:03d}" for i in range(1, 136)])
        self.assertEqual(len(list(root.glob("*.png"))), 9)
        for row in sheets:
            with contact.Image.open(root / row["path"]) as image:
                self.assertEqual(image.size, (900, 570))
            self.assertEqual(contact.sha(root / row["path"]), row["sha256"])
        with self.assertRaises(FileExistsError):
            contact.render_sheets(order, provenance, root)

    def test_contact_coverage_and_draw_IO_fail_before_success(self):
        root = self.temporary()
        order = [f"{i:064x}" for i in range(135)]
        provenance = [{"signature": value, "payload": rectangle()} for value in order]
        with self.assertRaisesRegex(ValueError, "cell_order_or_coverage"):
            contact.render_sheets(order[:-1], provenance, root)
        self.assertFalse(list(root.iterdir()))
        with patch.object(
            contact.Image.Image, "save", side_effect=OSError("synthetic disk failure")
        ):
            with self.assertRaises(OSError):
                contact.render_sheets(order, provenance, root)

    def test_failed_freeze_verification_precedes_all_corpus_parse_and_draw(self):
        root = self.temporary()
        protocol = root / "protocol.json"
        protocol.write_text("{}")
        with (
            patch.object(
                contact, "verify", side_effect=ValueError("frozen_input_changed")
            ),
            patch.object(contact, "collect") as collect,
            patch.object(contact, "render_sheets") as render,
        ):
            with self.assertRaisesRegex(ValueError, "frozen_input_changed"):
                contact.run(protocol, root / "out")
        collect.assert_not_called()
        render.assert_not_called()
        self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
