from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
import unittest
from pypdf.generic import ByteStringObject, NameObject, NumberObject, TextStringObject

PATH = (
    Path(__file__).resolve().parents[1]
    / "roi_explore/highhit_pdf_payout_recovery_20261107/run.py"
)
SPEC = importlib.util.spec_from_file_location("highhit_pdf_payout_recovery", PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def payload(offset=0.0):
    return m.glyph_payload(
        [0.001, 0, 0, 0.001, 0, 0],
        1000,
        [
            ("moveTo", [(offset, 0.0)]),
            ("lineTo", [(offset + 10, 0.0)]),
            ("curveTo", [(offset + 11, 1.0), (offset + 10, 5.0), (offset, 5.0)]),
            ("closePath", []),
        ],
        "c033",
    )


def template(value, number):
    return {"number": number, "payload": value, "canonical_payload": m.canonical(value)}


def blind_metadata():
    outline = {"input_pdf_sha256": m.PDF_SHA, "contact_sheet_order": [], "records": []}
    parent = {
        "contact_sheet_sha256": "contact",
        "glyph_semantics": [],
        "values_by_cell": list(range(1, 16)),
    }
    independent = {
        "image_sha256": "contact",
        "parent_number_reading_received_before_this_record": False,
        "cells": [],
    }
    for number in range(1, 16):
        value = payload(float(number))
        signature = m.sha_bytes(m.canonical(value))
        outline["contact_sheet_order"].append({"cell": number, "signature": signature})
        outline["records"].append({"signature": signature, "glyph": "c033", **value})
        parent["glyph_semantics"].append(
            {"cell": number, "signature": signature, "value": number}
        )
        independent["cells"].append(
            {
                "cell": number,
                "read_number": number,
                "ambiguous": False,
                "confidence": "clear",
            }
        )
    return outline, parent, independent


def char(token, x, y, index, generated=False, target=False):
    return {
        "token": token,
        "x": x,
        "y": y,
        "index": index,
        "generated": generated,
        "numbered_font_character": target,
        "font_sha256": "fake" if target else None,
        "unicode": ord(token) if len(token) == 1 else 2,
    }


def synthetic_pages():
    pages = []
    for page0 in range(7):
        records = []
        vectors = []
        for column in (0, 1):
            if page0 == 6:
                continue
            base = 20 + 410 * column
            race = page0 * 2 + column + 1
            n = 6 if race == 6 else 8

            def text(value, x, y):
                for i, token in enumerate(value):
                    records.append(char(token, x + i * 4, y, len(records)))

            text(f"10月19日（2024年5京都）第5日第{race}競走", base, 540)
            if race in (6, 7):
                text(f"番組第{7 if race == 6 else 6}競走を順序変更", base + 30, 525)
            # Digits outside the table must not enter its horse strip.
            text("10", base + 10, 500)
            for number in range(1, n + 1):
                text(str(number), base + 9, 460 - number * 20)
            text(f"（{n}頭）", base, 250)
            text("18", base + 9, 240)  # excluded entry after printed started count
            text("払戻金・給付金", base, 205)
            pairs = "[h4]120円[h2]110円" + ("" if n <= 7 else "[h5]210円")
            text("単勝[h4]360円複勝" + pairs + "枠連（2－4）340円", base, 185)
            vectors.append(
                {
                    "start": [base, 470.0],
                    "end": [base + 390, 470.0],
                    "object_index": column,
                    "closure": False,
                }
            )
        pages.append(
            {
                "page0": page0,
                "width": 840.0,
                "height": 600.0,
                "characters": records,
                "vector_lines": vectors,
            }
        )
    return pages


class RecoveryTests(unittest.TestCase):
    def test_fifteen_blind_visual_values_are_unique_and_exact(self):
        records = m.semantic_templates(*blind_metadata(), "contact")
        self.assertEqual(
            sorted(x["number"] for x in records.values()), list(range(1, 16))
        )

    def test_unknown_and_ambiguous_visual_records_rejected(self):
        for fault in ("ambiguity", "mismatch", "duplicate", "bad_payload"):
            with self.subTest(fault=fault):
                outline, parent, independent = blind_metadata()
                if fault == "ambiguity":
                    independent["cells"][0]["ambiguous"] = True
                elif fault == "mismatch":
                    independent["cells"][0]["read_number"] = 3
                elif fault == "duplicate":
                    parent["glyph_semantics"][1]["signature"] = parent[
                        "glyph_semantics"
                    ][0]["signature"]
                else:
                    outline["records"][0]["advance"] += 1
                with self.assertRaises(ValueError):
                    m.semantic_templates(outline, parent, independent, "contact")

    def test_distinct_font_bytes_same_raw_code_do_not_share_meaning(self):
        first, second = payload(0.0), payload(20.0)
        templates = {
            m.sha_bytes(m.canonical(first)): template(first, 2),
            m.sha_bytes(m.canonical(second)): template(second, 14),
        }
        a = m.register_font("font-a", [2, "/c033"], {"c033": first}, templates)
        b = m.register_font("font-b", [2, "/c033"], {"c033": second}, templates)
        registry = {"font-a": a, "font-b": b}
        self.assertEqual(m.mapped_token("font-a", 2, registry), "[h2]")
        self.assertEqual(m.mapped_token("font-b", 2, registry), "[h14]")
        self.assertIsNone(m.mapped_token("unrelated-normal-font", 2, registry))
        with self.assertRaises(ValueError):
            m.mapped_token("font-a", 3, registry)

    def test_matrix_advance_coordinate_and_closure_modifications_rejected(self):
        original = payload()
        templates = {m.sha_bytes(m.canonical(original)): template(original, 2)}
        for fault in ("matrix", "advance", "coordinate", "closure"):
            with self.subTest(fault=fault):
                value = copy.deepcopy(original)
                if fault == "matrix":
                    value["fontMatrix"][0] = 0.002
                elif fault == "advance":
                    value["advance"] += 1
                elif fault == "coordinate":
                    value["path"][1][1][0][0] += 0.00000000001
                else:
                    value["path"].pop()
                with self.assertRaises(ValueError):
                    m.register_font("same", [2, "/c033"], {"c033": value}, templates)

    def test_empty_notdef_open_and_unknown_path_commands_rejected(self):
        cases = [
            ([], "c033"),
            ([("moveTo", [(0, 0)])], ".notdef"),
            ([("moveTo", [(0, 0)])], "c033"),
            ([("moveTo", [(0, 0)]), ("qCurveTo", [(1, 1)]), ("closePath", [])], "c033"),
        ]
        for path, name in cases:
            with self.subTest(name=name, path=path):
                with self.assertRaises(ValueError):
                    m.glyph_payload([1, 0, 0, 1, 0, 0], 1000, path, name)

    def test_exact_signed_zero_and_alias_mode_do_not_get_normalized(self):
        first, second = payload(), payload()
        second["fontMatrix"][1] = -0.0
        self.assertNotEqual(m.canonical(first), m.canonical(second))
        modes = {}
        mode = {
            "Encoding": {
                "/Differences": [2, "/c033"],
                "/BaseEncoding": "/WinAnsiEncoding",
            },
            "ToUnicode_present": False,
        }
        m.require_alias_mode(modes, "same-font", mode)
        m.require_alias_mode(modes, "same-font", copy.deepcopy(mode))
        for changed in [
            dict(mode, ToUnicode_present=True),
            {
                "Encoding": {
                    "/Differences": [2, "/c033"],
                    "/BaseEncoding": "/MacRomanEncoding",
                },
                "ToUnicode_present": False,
            },
        ]:
            with self.assertRaises(ValueError):
                m.require_alias_mode(modes, "same-font", changed)

    def test_raw_Tj_TJ_font_stack_and_preserved_bytes(self):
        operations = [
            ([NameObject("/A"), NumberObject(1)], b"Tf"),
            ([ByteStringObject(b"\x02")], b"Tj"),
            ([], b"q"),
            ([NameObject("/B"), 1], b"Tf"),
            ([[ByteStringObject(b"\x02"), -120, ByteStringObject(b"\x09")]], b"TJ"),
            ([], b"Q"),
            ([ByteStringObject(b"\x03")], b"Tj"),
        ]
        rows = m.raw_codes_from_operations(operations, {"/A": "a", "/B": "b"}, 0)
        self.assertEqual(
            [(r["font_sha256"], r["raw_code"]) for r in rows],
            [("a", 2), ("b", 2), ("b", 9), ("a", 3)],
        )
        preserved = TextStringObject("A")
        preserved.autodetect_pdfdocencoding = True
        self.assertEqual(m.original_bytes(preserved), b"A")

    def test_unsupported_forms_unknown_xobjects_and_text_show_rejected(self):
        for operator, operands, xobjects in [
            (b"Do", ["/form"], {"/form": "/Form"}),
            (b"Do", ["/unknown"], {}),
            (b"'", [b"\x02"], {}),
        ]:
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    m.raw_codes_from_operations(
                        [(["/A", 1], b"Tf"), (operands, operator)],
                        {"/A": "a"},
                        0,
                        xobjects,
                    )
        self.assertEqual(
            m.raw_codes_from_operations(
                [(["/image"], b"Do")], {}, 0, {"/image": "/Image"}
            ),
            [],
        )

    def test_rawcode_whitespace_values_are_not_isspace_filtered(self):
        raw = [{"page0": 0, "font_sha256": "a", "raw_code": 9}]
        pages = [
            {
                "characters": [
                    {
                        "page0": 0,
                        "font_sha256": "a",
                        "unicode": 9,
                        "numbered_font_character": True,
                    },
                    {
                        "page0": 0,
                        "font_sha256": None,
                        "unicode": 32,
                        "numbered_font_character": False,
                    },
                ]
            }
        ]
        self.assertEqual(m.reconcile_codes(raw, pages)[0]["count"], 1)
        pages[0]["characters"][0]["unicode"] = 2
        with self.assertRaises(ValueError):
            m.reconcile_codes(raw, pages)

    def test_explicit_horse_tokens_keep_number_and_money_separate(self):
        text = "払戻金・給付金 単勝[h10]1，230円 複勝[h10]210円[h2]100円[h3]120円 枠連"
        result = m.payout_pairs(text, 12, set(range(1, 13)))
        self.assertEqual(result["win"], [{"horse_number": 10, "payout_yen": 1230}])
        self.assertEqual(len(result["place"]), 3)

    def test_invalid_money_duplicate_missing_and_field_mismatch_rejected(self):
        valid = "払戻金・給付金単勝[h4]360円複勝[h4]120円[h2]110円[h5]210円枠連"
        cases = [
            valid.replace("120円", "120.0円"),
            valid.replace("120円", "125円"),
            valid.replace("120円", "90円"),
            valid.replace("[h2]", "[h4]"),
            valid.replace("[h5]210円", ""),
            valid.replace("[h5]", "[h18]"),
            valid.replace("360円", "360円[h2]200円"),
            valid.replace("[h5]210円", "?210円"),
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    m.payout_pairs(text, 8, set(range(1, 9)))
        self.assertEqual(
            len(
                m.payout_pairs(valid.replace("[h5]210円", ""), 6, set(range(1, 7)))[
                    "place"
                ]
            ),
            2,
        )

    def test_actual_vector_line_transform_and_close_are_retained(self):
        segments = [
            {"kind": "move", "point": [0, 0], "closed": False},
            {"kind": "line", "point": [390, 0], "closed": False},
            {"kind": "line", "point": [390, 10], "closed": False},
            {"kind": "line", "point": [0, 10], "closed": True},
        ]
        lines = m.path_line_segments(segments, [1, 0, 0, 1, 20, 460])
        self.assertEqual(lines[-1]["start"], [20, 470])
        self.assertEqual(lines[-1]["end"], [20, 460])
        upper, candidates = m.table_upper_border(lines, 20, 540, 250, 840, 0)
        self.assertEqual(upper, 470)
        self.assertEqual(len(candidates), 2)

    def test_vector_border_rejects_short_sloped_wrong_column_or_empty(self):
        cases = [
            [],
            [{"start": [20, 470], "end": [369, 470]}],
            [{"start": [20, 470], "end": [410, 470.02]}],
            [{"start": [20, 470], "end": [430, 470]}],
            [{"start": [25, 470], "end": [415, 470]}],
        ]
        for lines in cases:
            with self.subTest(lines=lines):
                with self.assertRaises(ValueError):
                    m.table_upper_border(lines, 20, 540, 250, 840, 0)

    def test_horse_baseline_max_min_prevents_tolerance_chaining(self):
        records = [
            char("1", 30, 100, 0),
            char("2", 34, 99.94, 1),
            char("3", 38, 99.88, 2),
        ]
        lines = m.grouped_lines(records, 0.1)
        self.assertEqual(len(lines), 2)
        self.assertTrue(
            all(
                max(r["y"] for r in line["records"])
                - min(r["y"] for r in line["records"])
                <= 0.1
                for line in lines
            )
        )

    def test_full_twelve_race_layout_auxiliary_page_and_program_annotations(self):
        races, traces = m.extract_layout(synthetic_pages())
        self.assertEqual(len(races), 12)
        self.assertEqual(len(traces), 12)
        race6 = next(r for r in races if r["race"] == 6)
        race7 = next(r for r in races if r["race"] == 7)
        self.assertEqual(race6["program_race_number_annotation"], 7)
        self.assertEqual(race7["program_race_number_annotation"], 6)
        self.assertFalse(race6["program_annotation_remapped"])
        self.assertEqual(race6["race_id"], "202408050506")
        self.assertEqual(race6["n"], 6)
        self.assertEqual(len(race6["place"]), 2)
        self.assertEqual(traces[0]["number_strip_y_exclusive"], [251, 469])

    def test_missing_field_or_changed_header_or_auxiliary_pay_is_held(self):
        for fault in ("field", "header", "auxiliary"):
            with self.subTest(fault=fault):
                pages = synthetic_pages()
                if fault == "field":
                    pages[0]["characters"] = [
                        r
                        for r in pages[0]["characters"]
                        if not (r["x"] == 29 and r["y"] == 440)
                    ]
                elif fault == "header":
                    pages[0]["characters"] = [
                        r for r in pages[0]["characters"] if r["y"] != 540
                    ]
                else:
                    pages[6]["characters"] = [char("[h4]", 20, 400, 0, target=True)]
                with self.assertRaises(ValueError):
                    m.extract_layout(pages)


if __name__ == "__main__":
    unittest.main()
