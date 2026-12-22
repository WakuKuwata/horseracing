"""Ten finite synthetic cases. Never reads repository data or primary code.

This file is authored for frozen review; authoring does not authorize execution.
"""

import copy
from datetime import date, datetime, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SPEC = importlib.util.spec_from_file_location("independent_fullfield_audit", Path(__file__).with_name("audit.py"))
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def fixture():
    panel = {
        "catalog_index": 0, "physical_panel_slot": 1,
        "status": "POSITIVE_CANDIDATES_ONLY", "race_id": "202406050101",
        "race_date": "2024-12-01", "year": 2024, "month": 12, "day": 1,
        "venue": "中山", "kai": 5, "nichime": 1, "race": 1,
        "program_annotation_remapped": False,
        "program_race_number_annotation": None, "printed_headcount": 5,
        "field_horse_numbers": [1, 2, 3, 4, 5],
        "positive_pairs": {
            "win": [{"horse_number": 1, "payout_yen": 150, "stake_yen": 100}],
            "place": [{"horse_number": n, "payout_yen": 110 + n * 10, "stake_yen": 100} for n in (1, 2, 3)],
        },
    }
    rows = []
    for n in range(1, 7):
        rows.append({
            "race_id": panel["race_id"], "race_date": date(2024, 12, 1),
            "horse_id": "synthetic-horse-" + str(n), "horse_number": n,
            "entry_status": "excluded" if n == 6 else "started",
            "result_status": None if n == 6 else "stopped" if n == 5 else "finished",
            "finish_order": None if n == 6 else 0 if n == 5 else n,
            "n_entries": 6, "n_started": 5,
            "entry_created_at": None, "entry_updated_at": None,
            "result_created_at": None, "result_updated_at": None,
        })
    dimensions = [{"race_id": panel["race_id"], "race_date": "2024-12-01", "venue_code": "06", "race_number": 1}]
    return panel, rows, dimensions


def derive(parts=None, notes=None):
    panel, rows, dims = fixture() if parts is None else parts
    return audit.derive_facts(panel, rows, dims, [] if notes is None else notes)


def character(index, text, x=10, page=0):
    return {"page0": page, "index": index, "text": text, "admission": "ORDINARY_UNICODE_NOT_NUMERIC_BRIDGE", "origin": [x, 20], "font_sha256": "synthetic-font", "code": ord(text[0]) if text else 32, "x": x, "y": 20, "kind": None}


class IndependentAuditTests(unittest.TestCase):
    def test_01_clean_partition_and_shuffled_raw(self):
        fact = derive()
        self.assertEqual(fact["expected_primary"]["status"], "JOIN_CONSISTENT_PENDING_QA")
        self.assertEqual(fact["partition"], {"all_entries": 6, "started": 5, "nonstarted": 1, "disjoint_and_complete": True})
        self.assertEqual(fact["rank_facts"]["finished_order"], [1, 2, 3, 4])
        self.assertEqual(fact["rank_facts"]["stopped_numbers"], [5])
        self.assertFalse(fact["rank_facts"]["stopped_tail_internal_order_proven"])
        p, rows, dims = fixture()
        other = derive((p, list(reversed(rows)), dims))
        self.assertEqual(fact["expected_primary"], other["expected_primary"])
        self.assertEqual(fact["all_evaluated_failures"], [])

    def test_02_scalar_null_bool_and_calendar_boundaries(self):
        for value in (None, True, False, float("nan"), float("inf"), 1.5, "1", -1):
            with self.subTest(value_type=type(value).__name__):
                self.assertIsNone(audit.whole(value, 0))
        self.assertEqual(audit.whole(100.0), 100)
        self.assertEqual(audit.day(date(2024, 12, 1)), "2024-12-01")
        self.assertEqual(audit.day(datetime(2024, 12, 1)), "2024-12-01")
        for value in ("2024-12-1", " 2024-12-01", "2024-02-30", datetime(2024, 12, 1, 1), datetime(2024, 12, 1, tzinfo=timezone.utc), None, True):
            self.assertIsNone(audit.day(value))
        for key, value, reason in (("horse_number", True, "HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY"), ("horse_id", " synthetic ", "HELD_DUPLICATE_OR_MISSING_ENTRY_IDENTITY"), ("entry_status", "unknown", "HELD_UNKNOWN_ENTRY_STATUS"), ("result_status", None, "HELD_UNKNOWN_OR_MISSING_STARTED_RESULT"), ("result_status", "disqualified", "HELD_DISQUALIFIED_NOT_SUPPORTED")):
            p, rows, dims = fixture()
            rows[0][key] = value
            self.assertEqual(derive((p, rows, dims))["independent_first_blocking_reason"], reason)

    def test_03_identity_duplicates_and_dimensions(self):
        for kind in ("horse", "number", "dimension_missing", "dimension_duplicate", "date", "race_id"):
            p, rows, dims = fixture()
            if kind == "horse":
                rows[1]["horse_id"] = rows[0]["horse_id"]
            elif kind == "number":
                rows[1]["horse_number"] = 1
            elif kind == "dimension_missing":
                dims = []
            elif kind == "dimension_duplicate":
                dims = dims * 2
            elif kind == "date":
                rows[-1]["race_date"] = "2024-12-02"
            else:
                p["race_id"] = "202406050102"
            result = derive((p, rows, dims))
            self.assertNotEqual(result["expected_primary"]["status"], "JOIN_CONSISTENT_PENDING_QA")
            self.assertTrue(result["all_evaluated_failures"])

    def test_04_counts_and_nonstarter_contradictions(self):
        p, rows, dims = fixture()
        rows[-1]["n_entries"] = 5
        self.assertEqual(derive((p, rows, dims))["independent_first_blocking_reason"], "HELD_ENTRY_COUNT_MISMATCH")
        p, rows, dims = fixture()
        rows[-1]["result_status"], rows[-1]["finish_order"] = "finished", 6
        self.assertEqual(derive((p, rows, dims))["independent_first_blocking_reason"], "HELD_NONSTARTER_RESULT_CONTRADICTION")
        p, rows, dims = fixture()
        p["field_horse_numbers"][-1] = 6
        self.assertEqual(derive((p, rows, dims))["independent_first_blocking_reason"], "HELD_NOT_SUPPORTED_NONSTARTER_ROW")

    def test_05_all_ranks_not_only_payout_prefix(self):
        for bad, reason in ((5, "HELD_FINISHED_RANK_INVALID_OR_GAPPED"), (None, "HELD_FINISHED_RANK_INVALID_OR_GAPPED"), (3, "EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE")):
            p, rows, dims = fixture()
            rows[3]["finish_order"] = bad
            fact = derive((p, rows, dims))
            self.assertEqual(fact["independent_first_blocking_reason"], reason)
            self.assertEqual(fact["predicates"]["finished_prefix_stopped_tail"]["state"], "UNREACHED")
            self.assertFalse(fact["expected_primary"]["flags"]["db_rank_status_verified"])
            self.assertNotIn("observed_positive_winner_numbers", fact["expected_primary"])

    def test_06_stopped_tail_set_not_internal_order(self):
        for stop_rank in (None, 0):
            p, rows, dims = fixture()
            rows[4]["finish_order"] = stop_rank
            self.assertEqual(derive((p, rows, dims))["expected_primary"]["status"], "JOIN_CONSISTENT_PENDING_QA")
        p, rows, dims = fixture()
        rows[4]["finish_order"] = 2
        self.assertEqual(derive((p, rows, dims))["independent_first_blocking_reason"], "HELD_UNKNOWN_OR_MISSING_STARTED_RESULT")
        p, rows, dims = fixture()
        p["field_horse_numbers"] = [1, 2, 3, 5, 4]
        self.assertEqual(derive((p, rows, dims))["independent_first_blocking_reason"], "HELD_ROW_ORDER_OR_STOPPED_SET_MISMATCH")
        p, rows, dims = fixture()
        seventh = copy.deepcopy(rows[4])
        seventh.update(horse_id="synthetic-seventh", horse_number=7)
        rows.append(seventh)
        for row in rows:
            row.update(n_entries=7, n_started=6)
        p["field_horse_numbers"] = [1, 2, 3, 4, 7, 5]
        result = derive((p, rows, dims))
        self.assertEqual(result["expected_primary"]["status"], "JOIN_CONSISTENT_PENDING_QA")
        self.assertEqual(result["rank_facts"]["stopped_numbers"], [5, 7])
        self.assertFalse(result["expected_primary"]["flags"]["stopped_tail_internal_order_proven"])

    def test_07_observed_free_length_pair_sets_and_money_units(self):
        for count in (2, 3):
            p, rows, dims = fixture()
            p["positive_pairs"]["place"] = list(reversed(p["positive_pairs"]["place"][:count]))
            result = derive((p, rows, dims))
            self.assertEqual(result["expected_primary"]["status"], "JOIN_CONSISTENT_PENDING_QA")
            self.assertEqual(result["expected_primary"]["observed_place_positive_count"], count)
            self.assertIsNone(result["expected_primary"]["sale_start_headcount"])
        for kind in ("duplicate", "outside", "rank_wrong", "105yen", "bool_stake"):
            p, rows, dims = fixture()
            if kind == "duplicate":
                p["positive_pairs"]["place"][1]["horse_number"] = 1
            elif kind == "outside":
                p["positive_pairs"]["place"][1]["horse_number"] = 18
            elif kind == "rank_wrong":
                p["positive_pairs"]["place"][2]["horse_number"] = 4
            elif kind == "105yen":
                p["positive_pairs"]["win"][0]["payout_yen"] = 105
            else:
                p["positive_pairs"]["win"][0]["stake_yen"] = True
            self.assertEqual(derive((p, rows, dims))["expected_primary"]["status"], "HELD")
        p, rows, dims = fixture()
        p["positive_pairs"]["win"][0]["stake_yen"] = 100.0
        result = derive((p, rows, dims))
        self.assertEqual(result["expected_primary"]["status"], "JOIN_CONSISTENT_PENDING_QA")
        self.assertEqual(result["additional_findings"], ["win_stake_not_exact_integer"])

    def test_08_note_split_overlap_scope_and_backlink(self):
        records = [character(0, "出走"), character(1, " \n"), character(2, "取"), character(3, "消"), character(4, "取消"), character(5, "返還", x=100), character(6, "同着", page=1)]
        records[1]["admission"] = "GENERATED_WHITESPACE_ONLY"
        allocated = [r for r in records if r["page0"] == 0 and r["x"] < 50]
        notes = audit.independent_notes(allocated)
        self.assertEqual([r["literal"] for r in notes], ["出走取消", "取消", "取消"])
        self.assertEqual([r["index"] for r in notes[0]["character_refs"]], [0, 2, 3])
        fact = derive(notes=notes)
        self.assertEqual(fact["independent_first_blocking_reason"], "HELD_PDF_NOTE_ROLE_NOT_SUPPORTED")
        self.assertFalse(fact["expected_primary"]["flags"]["pdf_explicit_notes_classified"])
        for literal, expected in (("返還", "HELD_UNSUPPORTED_SPECIAL_PAYMENT"), ("同着", "PDF_EXPLICIT_DEAD_HEAT_NOTE")):
            special = audit.independent_notes([character(0, literal)])
            self.assertEqual(derive(notes=special)["independent_first_blocking_reason"], expected)
        source = {"page0": 0, "index": 0, "font_sha256": "synthetic-font", "unicode": ord("A"), "generated_flag": 0, "x": 10, "y": 20}
        adapted = {**character(0, "A"), "generated_flag": 0, "signature": None, "numeric_value": None, "scope_ids": [], "role_assigned": False}
        audit.check_adapter_backlinks([source], [adapted], [], [])
        adapted["text"] = "B"
        with self.assertRaises(audit.AuditStop):
            audit.check_adapter_backlinks([source], [adapted], [], [])

    def test_09_first_blocker_all_failures_and_primary_access_seal(self):
        p, rows, dims = fixture()
        rows[0]["n_entries"] = 99
        rows[3]["finish_order"] = 9
        fact = derive((p, rows, dims))
        self.assertEqual(fact["independent_first_blocking_reason"], "HELD_ENTRY_COUNT_MISMATCH")
        self.assertIn("finished_ranks_complete", fact["all_evaluated_failures"])
        self.assertEqual(fact["predicates"]["finished_prefix_stopped_tail"]["state"], "UNREACHED")
        self.assertIn("finished_prefix_stopped_tail", fact["primary_unreached_predicates"])
        # A later bad date must not outrank the first row's unknown status.
        p, rows, dims = fixture()
        rows[0]["entry_status"] = "unknown"
        rows[-1]["race_date"] = "2024-12-02"
        self.assertEqual(derive((p, rows, dims))["independent_first_blocking_reason"], "HELD_UNKNOWN_ENTRY_STATUS")
        blocked = audit.BoundFiles.__new__(audit.BoundFiles)
        blocked.blocked_parse_prefix, blocked.primary_read_enabled = "synthetic-primary/", False
        with mock.patch.object(blocked, "account"), mock.patch.object(audit, "repository_path") as get_path:
            with self.assertRaises(audit.AuditStop):
                blocked.path("synthetic-primary/race-ledger.jsonl.gz")
            get_path.assert_not_called()
        with tempfile.TemporaryDirectory() as temp:
            directory, calls = Path(temp), []
            independent = derive()

            def read_primary():
                self.assertTrue((directory / "independent-facts.jsonl.gz").is_file())
                receipt = json.loads((directory / "independent-facts-sealed.json").read_text())
                self.assertEqual(receipt["facts"]["compressed_sha256"], audit.digest(directory / "independent-facts.jsonl.gz"))
                calls.append("only-after-seal")
                return [copy.deepcopy(independent["expected_primary"])]

            _, comparison = audit.sealed_then_compare([independent], directory, read_primary)
            self.assertEqual(calls, ["only-after-seal"])
            self.assertTrue(comparison[0]["same"])
            changed = copy.deepcopy(independent["expected_primary"])
            changed["flags"]["stopped_tail_internal_order_proven"] = True
            self.assertFalse(audit.compare_primary([independent], [changed])[0]["same"])

    def test_10_full840_closure_privacy_and_exclusive_outputs(self):
        slots = [{"catalog_index": d, "physical_panel_slot": s} for d in range(70) for s in range(1, 13)]
        self.assertEqual(len(audit.coverage(slots)), 840)
        for wrong in (slots[:-1], slots + [slots[0]], slots + [{"catalog_index": 70, "physical_panel_slot": 1}]):
            with self.assertRaises(audit.AuditStop):
                audit.coverage(wrong)
        p, rows, dims = fixture()
        for status, expected in (("EXCLUDED_DEAD_HEAT", "SKIP_PREVIOUS_EXPLICIT_DEAD_HEAT"), ("CANCELLED_NO_RACE", "SKIP_CANCELLED_NO_RACE")):
            p["status"] = status
            self.assertEqual(derive((p, rows, dims))["expected_primary"]["status"], expected)
        public = {"status": "PASS_INDEPENDENT_FULLFIELD_RECOMPUTE_PENDING_QA", "scheduled_panels": 840, "can_adopt": False}
        audit.public_aggregate(public)
        for extra in ({"race_id": "synthetic"}, {"rank": 1}, {"pairs": []}, {"errorclass": "private detail"}, {"can_adopt": True}, {"ROI_scores": 1}, {"scheduled_panels": True}):
            with self.assertRaises(audit.AuditStop):
                audit.public_aggregate({**public, **extra})
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            stream_path = folder / "synthetic.jsonl.gz"
            metadata = audit.write_rows(stream_path, [{"synthetic": 1}])
            files = mock.Mock()
            files.mapping = {"synthetic": metadata["compressed_sha256"]}
            files.path.return_value = stream_path
            self.assertEqual(audit.read_rows(files, "synthetic", metadata), [{"synthetic": 1}])
            with self.assertRaises(audit.AuditStop):
                audit.read_rows(files, "synthetic", {**metadata, "records": 2})
            with self.assertRaises(audit.AuditStop):
                audit.read_rows(files, "synthetic", {**metadata, "compressed_sha256": "0" * 64})
            # Separate directory keeps the closure fixture narrowly scoped.
            stream_path.unlink()
            audit.save_json(folder / "one.json", {"synthetic": True})
            with self.assertRaises(FileExistsError):
                audit.save_json(folder / "one.json", {})
            audit.save_json(folder / "files-sha256.json", {"one.json": audit.digest(folder / "one.json")})
            audit.closure(folder, {"one.json": audit.digest(folder / "one.json")})
            (folder / "unexpected.txt").write_text("synthetic")
            with self.assertRaises(audit.AuditStop):
                audit.closure(folder, {"one.json": "not-used"})

    def test_11_only_marker_region_assigns_horse_roles(self):
        def token(index, text, number=None):
            return {**character(index, text), "generated_flag": 0,
                    "signature": "synthetic-signature" if number else None,
                    "numeric_value": number, "scope_ids": [],
                    "admission": "NUMERIC_MEANING_CANDIDATE" if number else "ORDINARY_UNICODE_NOT_NUMERIC_BRIDGE",
                    "kind": "enclosed_integer" if number else None}

        records = [token(0, "[number:enclosed_integer:99]", 99),
                   token(1, "払戻金・給付金"), token(2, "単勝"),
                   token(3, "[number:enclosed_integer:1]", 1), token(4, "140円"),
                   token(5, "複勝"), token(6, "[number:enclosed_integer:1]", 1), token(7, "150円"),
                   token(8, "[number:enclosed_integer:2]", 2), token(9, "160円"),
                   token(10, "枠連"), token(11, "[number:enclosed_integer:123]", 123)]
        observed = audit.parse_observed_pairs(records, 30)
        self.assertEqual([r["index"] for r in observed["region_characters"]], list(range(2, 10)))
        self.assertEqual([r["index"] for r in observed["win"][0]["characters"]], [3, 4])
        self.assertEqual([r["index"] for r in observed["place"][1]["characters"]], [8, 9])
        inside_invalid = copy.deepcopy(records)
        inside_invalid[3].update(text="[number:enclosed_integer:99]", numeric_value=99)
        with self.assertRaisesRegex(audit.AuditStop, "payout_horse_role"):
            audit.parse_observed_pairs(inside_invalid, 30)
        split = copy.deepcopy(records)
        split[1]["text"] += "単勝"
        split.pop(2)
        with self.assertRaisesRegex(audit.AuditStop, "payout_region_split_token"):
            audit.parse_observed_pairs(split, 30)

    def test_12_exact_region_pair_trace_and_below_headcount(self):
        def token(index, text, x, y, number=None):
            return {**character(index, text, x=x), "origin": [x, y], "y": y,
                    "generated_flag": 0, "signature": "synthetic" if number else None,
                    "numeric_value": number, "scope_ids": [],
                    "admission": "NUMERIC_MEANING_CANDIDATE" if number else "ORDINARY_UNICODE_NOT_NUMERIC_BRIDGE",
                    "kind": "enclosed_integer" if number else None}

        def trace(rows):
            return [{key: row[key] for key in audit.TRACE_FIELDS} for row in rows]

        p, _, _ = fixture()
        records = [token(0, "12月1日（2024年5中山）第1日第1競走", 0, 120),
                   token(1, "1", 10, 85), token(2, "2", 10, 80), token(3, "3", 10, 75),
                   token(4, "(3頭)", 0, 60),
                   token(9, "[number:enclosed_integer:99]", 200, 50, 99),
                   token(10, "払戻金・給付金", 20, 40), token(11, "単勝", 30, 40),
                   token(12, "[number:enclosed_integer:1]", 40, 40, 1), token(13, "140円", 50, 40),
                   token(14, "複勝", 60, 40), token(15, "[number:enclosed_integer:1]", 70, 40, 1),
                   token(16, "150円", 80, 40), token(17, "[number:enclosed_integer:2]", 90, 40, 2),
                   token(18, "160円", 100, 40), token(19, "枠連", 110, 40)]
        p.update(page0=0, column=0, printed_headcount=3, field_horse_numbers=[1, 2, 3],
                 header_characters=trace(records[:1]), field_number_characters=trace(records[1:4]),
                 number_strip_x=[8, 18], number_strip_y_exclusive=[61, 89.0])
        p["positive_pairs"] = {
            "win": [{"horse_number": 1, "payout_yen": 140, "stake_yen": 100, "characters": trace(records[8:10])}],
            "place": [{"horse_number": 1, "payout_yen": 150, "stake_yen": 100, "characters": trace(records[11:13])},
                      {"horse_number": 2, "payout_yen": 160, "stake_yen": 100, "characters": trace(records[13:15])}],
            "region_characters": trace(records[7:15]),
        }
        page = {"width": 1000, "paths": [{"line_segments": [{"start": [0, 90], "end": [400, 90]}]}]}
        catalog = {"date_from_local_race_metadata": "2024-12-01", "venue_japanese": "中山", "kai": 5, "nichime": 1}
        valid = audit.pdf_panel_facts(p, page, records, catalog)
        self.assertTrue(valid["ordinary_pdf_reconstructed"])
        # References remain authentic and in the same column, but are wrong
        # for this pair: the former membership-only check would not detect it.
        substituted = copy.deepcopy(p)
        substituted["positive_pairs"]["win"][0]["characters"] = trace(records[13:15])
        with self.assertRaisesRegex(audit.AuditStop, "independent_role_pair_backlink"):
            audit.pdf_panel_facts(substituted, page, records, catalog)
        for defect in ("missing", "extra", "order"):
            changed = copy.deepcopy(p)
            region = changed["positive_pairs"]["region_characters"]
            if defect == "missing":
                region.pop()
            elif defect == "extra":
                region.append(trace(records[15:16])[0])
            else:
                region.reverse()
            with self.assertRaisesRegex(audit.AuditStop, "exact_payout_region_token_trace"):
                audit.pdf_panel_facts(changed, page, records, catalog)
        above = copy.deepcopy(records)
        above[9].update(y=62, origin=[50, 62])
        with self.assertRaisesRegex(audit.AuditStop, "payout_region_below_headcount"):
            audit.pdf_panel_facts(p, page, above, catalog)


if __name__ == "__main__":
    unittest.main()
