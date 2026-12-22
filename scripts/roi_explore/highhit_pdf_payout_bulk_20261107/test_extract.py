"""Synthetic saved-stream fixtures only; no actual PDF/currency inputs."""

import copy
import gzip
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).with_name("extract.py")
SPEC = importlib.util.spec_from_file_location("payout_bulk_synthetic", SOURCE)
extract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extract)


def catalog(kyoto=False):
    return {"date_from_local_race_metadata": "2024-11-02", "venue_japanese": "京都" if kyoto else "福島", "kai": 6 if kyoto else 3, "nichime": 1}


class Builder:
    def __init__(self, index=0):
        self.index = index
        self.characters = []
        self.codes = {}
        self.admissions = []
        self.per_page = {}

    def char(self, page, x, y, text=None, number=None, kind="enclosed_integer"):
        ident = self.per_page.get(page, 0)
        self.per_page[page] = ident + 1
        numeric = number is not None
        code = number + ({"enclosed_integer": 0, "plain_integer": 100, "legacy_pilot_numeric": 150}[kind]) if numeric else ord(text)
        font = "a" * 64 if numeric else "b" * 64
        matrix = [1., 0., 0., 1., 0., 0.]
        source = {"page0": page, "index": ident, "font_sha256": font, "unicode": code,
                  "generated_flag": 0, "font_id_within_page": 1 if numeric else 2,
                  "text_object_matrix": matrix, "text_object_handle_within_page": 123,
                  "x": float(x), "y": float(y), "token": chr(code)}
        self.characters.append(source)
        if numeric:
            signature = hashlib.sha256(f"synthetic:{number}:{kind}".encode()).hexdigest()
            code_record = {"catalog_index": self.index, "page0": page, "font_sha256": font, "code": code,
                           "classification": "NUMERIC_MEANING_CANDIDATE", "kind": kind, "numeric_value": number,
                           "signature": signature, "payout_role_or_race_certified": False}
            self.codes[(page, font, code)] = code_record
            self.admissions.append({"catalog_index": self.index, "page0": page, "character_index": ident,
                                    "font_sha256": font, "code": code, "generated_flag": 0, "native_font_id": 1,
                                    "textobject_handle_within_page": 123, "text_object_matrix": matrix,
                                    "origin": [float(x), float(y)], "code_consensus_classification": "NUMERIC_MEANING_CANDIDATE",
                                    "character_admission": "NUMERIC_MEANING_CANDIDATE", "numeric_value": number,
                                    "signature": signature, "all_candidate_scope_ids": [f"{self.index}:{page}:/F"],
                                    "context_hold_reasons": [], "resource_assignment_to_native_object": None,
                                    "payout_role_or_race_certified": False})
        return source

    def text(self, page, x, y, text):
        for offset, char in enumerate(text):
            self.char(page, x + offset, y, text=char)
        return x + len(text)

    def payment(self, page, base, place_count=3, legacy=False):
        x = self.text(page, base, 460, "単勝")
        kind = "legacy_pilot_numeric" if legacy else "enclosed_integer"
        self.char(page, x, 460, number=1, kind=kind)
        x = self.text(page, x + 1, 460, "1,100円複勝")
        for number in range(1, place_count + 1):
            self.char(page, x, 460, number=number, kind=kind)
            x = self.text(page, x + 1, 460, f"{100 + number * 10}円")
        self.text(page, x, 460, "枠連")


def document(index=0, n=7, place_count=3, swap=False, legacy=False, pages_count=7):
    data = Builder(index)
    cat = catalog(index == 53)
    pages = []
    proofs = []
    for page0 in range(pages_count):
        columns = []
        paths = []
        for column in (0, 1):
            base = 20 + column * 500
            slot = page0 * 2 + column + 1
            if page0 >= 6:
                if column == 0:
                    data.text(page0, base, 800, "競走回数出走頭数勝馬投票券売得金総入場人員")
                columns.append({"column": column, "header_candidates": [], "payout_marker_line_count": 0})
                continue
            if index == 53 and slot == 8:
                data.text(page0, base, 800, "競走の中止")
                columns.append({"column": column, "header_candidates": [], "payout_marker_line_count": 0})
                continue
            race = {6: 7, 7: 6}.get(slot, slot) if swap else slot
            header = f"11月2日（2024年{cat['kai']}{cat['venue_japanese']}）第1日第{race}競走"
            data.text(page0, base, 800, header)
            for number in range(1, n + 1):
                data.text(page0, base + 10, 700 - number * 20, str(number))
            data.text(page0, base, 500, f"（{n}頭）")
            data.text(page0, base, 480, "払戻金・給付金")
            data.payment(page0, base, place_count=place_count, legacy=legacy)
            if swap and slot in (6, 7):
                data.text(page0, base, 440, f"番組第{slot}競走を順序変更")
            observed = {"month": 11, "day": 2, "year": 2024, "kai": cat["kai"], "venue": cat["venue_japanese"], "nichime": 1, "race": race}
            columns.append({"column": column, "header_candidates": [{"status": "matches_saved_catalog_metadata", "observed": observed}], "payout_marker_line_count": 1})
            paths.append({"object_index": column, "object_matrix": [1, 0, 0, 1, 0, 0], "line_segments": [{"start": [base, 750], "end": [base + 400, 750], "closure": False}]})
        geometry = {"width": 1000., "height": 900., "MediaBox": [0., 0., 1000., 900.], "CropBox": [0., 0., 1000., 900.], "rotation": 0, "pypdf_rotation": 0, "UserUnit": 1, "actual_nested_Form_coverage_complete": True}
        page = {"page0": page0, **geometry, "columns": columns, "paths": paths, "character_count": data.per_page.get(page0, 0)}
        pages.append(page)
        proofs.append({"catalog_index": index, "page0": page0, "page_geometry_and_coverage": geometry, "page_hold_reasons": []})
    return data, cat, pages, proofs


def process(data, cat, pages, proofs, cancelled=True):
    return extract.process_document(data.index, cat, data.characters, pages, list(data.codes.values()), data.admissions, proofs, cancelled)


def adapted_panel(n=7, place_count=3, legacy=False):
    data, cat, pages, proofs = document(n=n, place_count=place_count, legacy=legacy)
    rows = extract.adapt_characters(0, data.characters, list(data.codes.values()), data.admissions, proofs)
    selected = [r for r in rows if r["page0"] == 0 and r["x"] < 500]
    return selected, cat, pages[0]


class Synthetic(unittest.TestCase):
    def test_n7_place3_and_n7_place2_both_observed_not_inferred(self):
        for count in (2, 3):
            rows, cat, page = adapted_panel(n=7, place_count=count)
            result = extract.panel_extract(rows, page, 0, cat, page["columns"][0])
            self.assertEqual(result["status"], "POSITIVE_CANDIDATES_ONLY")
            self.assertEqual(result["positive_pairs"]["observed_normal_place_pair_count"], count)
            self.assertIsNone(result["positive_pairs"]["sale_start_headcount"])
            self.assertFalse(result["positive_pairs"]["k_asof_prediction_proven"])

    def test_legacy_new_region_role_and_plain_digit_no_global_horse(self):
        rows, cat, page = adapted_panel(legacy=True)
        numeric = [r for r in rows if r["numeric_value"] is not None]
        self.assertTrue(all(r["kind"] == "legacy_pilot_numeric" and not r["role_assigned"] and "[h" not in r["text"] for r in numeric))
        result = extract.panel_extract(rows, page, 0, cat, page["columns"][0])
        self.assertEqual(result["status"], "POSITIVE_CANDIDATES_ONLY")
        builder = Builder()
        builder.char(0, 1, 1, number=2, kind="plain_integer")
        plain = extract.adapt_characters(0, builder.characters, list(builder.codes.values()), builder.admissions, [{"page0": 0}])[0]
        self.assertEqual(plain["text"], "2")
        self.assertEqual(extract.horse_region_text([plain]), "2")

    def test_no_compatibility_unicode_numeric_conversion(self):
        data = Builder()
        for number, char in enumerate("①²¼"):
            data.char(0, number, 1, text=char)
        rows = extract.adapt_characters(0, data.characters, [], [], [{"page0": 0}])
        self.assertEqual("".join(r["text"] for r in rows), "①²¼")
        for row in rows:
            with self.assertRaises(extract.Held):
                extract.parse_pair_part("[h1]" + row["text"] + "円", {1}, {1})

    def test_full7_and8_page_driver_all12_and_pagewide_auxiliary(self):
        for count in (7, 8):
            data, cat, pages, proofs = document(pages_count=count)
            result = process(data, cat, pages, proofs)
            self.assertEqual(len(result["panels"]), 12)
            self.assertEqual([r["physical_panel_slot"] for r in result["panels"]], list(range(1, 13)))
            self.assertTrue(all(r["status"] == "POSITIVE_CANDIDATES_ONLY" for r in result["panels"]))
            self.assertTrue(all(r["status"] == "AUXILIARY_STRUCTURAL_ONLY" for r in result["auxiliary"]))
            self.assertTrue(all(r["labels_released"] == 0 and r["zero_labels_generated"] == 0 for r in result["panels"]))

    def test_printed_identity_independent_of_physical_program_order(self):
        data, cat, pages, proofs = document(swap=True)
        result = process(data, cat, pages, proofs)
        panel6, panel7 = result["panels"][5:7]
        self.assertEqual((panel6["physical_panel_slot"], panel6["race"]), (6, 7))
        self.assertEqual((panel7["physical_panel_slot"], panel7["race"]), (7, 6))
        self.assertTrue(panel6["race_id"].endswith("07"))
        self.assertFalse(panel6["program_annotation_remapped"])

    def test_whole_cancellation_is_not13_started_losses(self):
        data, cat, pages, proofs = document(index=53)
        result = process(data, cat, pages, proofs)
        cancelled = result["panels"][7]
        self.assertEqual(cancelled["status"], "CANCELLED_NO_RACE")
        self.assertEqual(cancelled["planned_entry_count_from_frozen_image_QA"], 13)
        self.assertFalse(cancelled["planned_entries_are_started"])
        self.assertIsNone(cancelled["actual_started_headcount"])
        self.assertIsNone(cancelled["positive_pairs"])
        with self.assertRaisesRegex(ValueError, "two_reader_cancellation"):
            process(data, cat, pages, proofs, cancelled=False)

    def test_header3_body1_number_point1_and_vector_actual_segment(self):
        rows = [{"index": i, "x": i, "y": y, "text": str(i)} for i, y in enumerate((10., 8.5, 7.))]
        self.assertEqual(len(extract.grouped_lines(rows, 3.)), 1)
        self.assertEqual(len(extract.grouped_lines(rows, 1.)), 3)
        rows[-1]["y"] = 6.99
        self.assertEqual(len(extract.grouped_lines(rows, 3.)), 2)
        border = {"start": [20, 750], "end": [420, 750], "closure": True}
        upper, found = extract.table_upper_border([border], 20, 800, 500, 1000, 0)
        self.assertEqual(upper, 750)
        self.assertTrue(found[0]["closure"])
        with self.assertRaises(extract.Held):
            extract.table_upper_border([{**border, "start": [23, 750]}], 20, 800, 500, 1000, 0)
        self.assertEqual(len(extract.grouped_lines([{**r, "y": y} for r, y in zip(rows, (1., .95, .89))], .1)), 2)

    def test_pair_money_units_duplicates_partial_and_membership(self):
        for text in ("[h1]99円", "[h1]101円", "[h1]100.0円", "[h1]1,10円", "[h1]100円extra", "[h2]100円", "[h1]100円[h1]110円"):
            with self.subTest(text=text), self.assertRaises(extract.Held):
                extract.parse_pair_part(text, {1}, {1, 2})
        self.assertEqual(extract.parse_pair_part("[h1]1,100円", {1}, {1})[0]["payout_yen"], 1100)

    def test_win_must_be_in_place_and_next_boundary_required(self):
        rows, _, _ = adapted_panel()
        first = next(r for r in rows if r["numeric_value"] == 1)
        first["numeric_value"] = 7
        first["text"] = "[number:enclosed_integer:7]"
        with self.assertRaisesRegex(extract.Held, "win_horse_missing"):
            extract.payout_pairs(rows, set(range(1, 8)), 500)
        rows, _, _ = adapted_panel()
        for row in rows:
            if row["text"] == "枠":
                row["text"] = "別"
        with self.assertRaisesRegex(extract.Held, "next_frozen_bet_label"):
            extract.payout_pairs(rows, set(range(1, 8)), 500)

    def test_unknown_critical_glyph_held_not_drop_or_zero(self):
        data, cat, pages, proofs = document()
        bound = data.admissions[0]
        bound.update(character_admission="HELD", numeric_value=None, context_hold_reasons=["semantic_uncertain_or_held"])
        result = process(data, cat, pages, proofs)
        self.assertEqual(result["panels"][0]["status"], "HELD")
        self.assertIsNone(result["panels"][0]["positive_pairs"])
        self.assertEqual(result["panels"][0]["zero_labels_generated"], 0)
        changed = copy.deepcopy(data)
        changed.admissions[1]["origin"][0] += 1
        with self.assertRaisesRegex(ValueError, "admission_character_backlink"):
            process(changed, cat, pages, proofs)

    def test_deadheat_any_rank_annotation_excludes_not_zero(self):
        data, cat, pages, proofs = document()
        data.text(0, 20, 420, "第6着同着")
        pages[0]["character_count"] = data.per_page[0]
        result = process(data, cat, pages, proofs)
        self.assertEqual(result["panels"][0]["status"], "EXCLUDED_DEAD_HEAT")
        self.assertIsNone(result["panels"][0]["positive_pairs"])

    def test_wrong_date_duplicate_printed_identity_and_printed_n_not_started(self):
        data, cat, pages, proofs = document()
        wrong = {**cat, "date_from_local_race_metadata": "2024-11-03"}
        result = process(data, wrong, pages, proofs)
        self.assertTrue(all(r["status"] == "HELD" for r in result["panels"]))
        bad = copy.deepcopy(pages)
        bad[0]["columns"][1]["header_candidates"][0]["observed"]["race"] = 1
        with self.assertRaisesRegex(ValueError, "printed_race_unique_complete_set"):
            process(data, cat, bad, proofs)
        rows, cat, page = adapted_panel()
        n = next(r for r in rows if r["text"] == "7" and r["y"] == 500)
        n["text"] = "8"
        result = extract.panel_extract(rows, page, 0, cat, page["columns"][0])
        self.assertEqual(result["printed_headcount"], 8)
        self.assertEqual(result["observed_field_strip_count"], 7)
        self.assertIsNone(result["actual_started_headcount"])

    def test_stream_full_hash_roundtrip_caps_and_immutable_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "synthetic.jsonl.gz"
            metadata = extract.write_stream(path, [{"x": 1}, {"x": None}], [0])
            class Files:
                bindings = {"stream": metadata["compressed_sha256"]}

                def path(self, name):
                    self.assertion = name
                    return path
            self.assertEqual(extract.read_stream(Files(), "stream", metadata, [0]), [{"x": 1}, {"x": None}])
            with self.assertRaises(FileExistsError):
                extract.write_stream(path, [], [0])
            bad = {**metadata, "records": 3}
            with self.assertRaisesRegex(ValueError, "full_content_accounting"):
                extract.read_stream(Files(), "stream", bad, [0])
            with self.assertRaisesRegex(ValueError, "cap_no_truncation"):
                extract.read_stream(Files(), "stream", metadata, [extract.LIMITS["document_bytes"]])
            self.assertEqual(len(gzip.decompress(path.read_bytes()).splitlines()), 2)

    def test_global_schema_mismatch_and_pending_scope_fields(self):
        data, cat, pages, proofs = document()
        proofs[0]["page_hold_reasons"] = ["page_global_font_code_order_mismatch"]
        result = process(data, cat, pages, proofs)
        self.assertTrue(all(r["status"] == "HELD" for r in result["panels"][:2]))
        result = process(*document())
        panel = result["panels"][0]
        self.assertTrue(panel["fullfield_join_pending"] and panel["original_image_QA_pending"])
        self.assertFalse(panel["all_rank_ties_verified_absent"])
        self.assertEqual(result["labels_released"], 0)


if __name__ == "__main__":
    unittest.main()
