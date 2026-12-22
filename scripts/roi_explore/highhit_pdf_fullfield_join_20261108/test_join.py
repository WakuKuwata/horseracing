"""Synthetic fixtures only. Do not run before the coordinator's source freeze."""

from copy import deepcopy
from datetime import date, datetime, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SOURCE = Path(__file__).with_name("join.py")
SPEC = importlib.util.spec_from_file_location("private_fullfield_join_synthetic", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fixture(n=8):
    order = [3, 1, 2] + list(range(4, n + 1))
    rid = "202408050501"
    panel = {
        "catalog_index": 0, "physical_panel_slot": 1, "page0": 0, "column": 0,
        "race_id": rid, "race_date": "2024-10-19", "year": 2024,
        "venue": "京都", "kai": 5, "nichime": 5, "race": 1,
        "program_annotation_remapped": False, "program_race_number_annotation": None,
        "field_horse_numbers": order, "printed_headcount": n,
        "positive_pairs": {
            "win": [{"horse_number": 3, "payout_yen": 200, "stake_yen": 100}],
            "place": [{"horse_number": number, "payout_yen": 110, "stake_yen": 100} for number in order[:3]],
        },
    }
    entries = [
        {
            "race_id": rid, "race_date": date(2024, 10, 19),
            "horse_id": f"synthetic-horse-{number}", "horse_number": number,
            "entry_status": "started", "result_status": "finished",
            "finish_order": rank, "n_started": n, "n_entries": n,
        }
        for rank, number in enumerate(order, 1)
    ]
    dims = [{"race_id": rid, "race_date": datetime(2024, 10, 19), "venue_code": "08", "race_number": 1}]
    return panel, entries, dims


class NormalJoin(unittest.TestCase):
    def test_normal_is_pending_not_labels_or_zero(self):
        result = MODULE.reconcile(*fixture(), [])
        self.assertEqual(result["status"], "JOIN_CONSISTENT_PENDING_QA")
        self.assertFalse(result["flags"]["original_image_amount_QA_passed"])
        self.assertFalse(result["flags"]["settlement_fact_qualified"])
        self.assertFalse(result["flags"]["forecast_k_asof_known"])
        self.assertEqual(result["labels_released"], 0)
        self.assertEqual(result["zero_labels_generated"], 0)
        self.assertNotIn("y_place", result)
        self.assertNotIn("place_return_yen", result)

    def test_final_seven_observed_three_does_not_route_to_top_two(self):
        result = MODULE.reconcile(*fixture(7), [])
        self.assertEqual(result["status"], "JOIN_CONSISTENT_PENDING_QA")
        self.assertEqual(result["observed_place_positive_count"], 3)
        self.assertIsNone(result["sale_start_headcount"])

    def test_explicit_cancelled_null_number_is_entry_not_loser(self):
        panel, entries, dims = fixture()
        extra = {**entries[0], "horse_id": "synthetic-cancelled", "horse_number": None, "entry_status": "cancelled", "result_status": None, "finish_order": None}
        entries.append(extra)
        for row in entries:
            row["n_entries"] = 9
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["status"], "JOIN_CONSISTENT_PENDING_QA")
        self.assertEqual(result["raw_all_entry_count"], 9)
        self.assertEqual(result["raw_started_count"], 8)

    def test_missing_status_is_not_cancelled(self):
        panel, entries, dims = fixture()
        entries[-1].update(entry_status=None, result_status=None, finish_order=None)
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["reasons"], ["HELD_UNKNOWN_ENTRY_STATUS"])

    def test_missing_started_result_is_held(self):
        panel, entries, dims = fixture()
        entries[-1].update(result_status=None, finish_order=None)
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["reasons"], ["HELD_UNKNOWN_OR_MISSING_STARTED_RESULT"])

    def test_nonstarter_inside_strip_is_unsupported(self):
        panel, entries, dims = fixture()
        entries[-1].update(entry_status="excluded", result_status=None, finish_order=None)
        for row in entries:
            row["n_started"] = 7
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["reasons"], ["HELD_NOT_SUPPORTED_NONSTARTER_ROW"])

    def test_any_rank_tie_and_gap(self):
        panel, entries, dims = fixture()
        entries[-1]["finish_order"] = 7
        tied = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(tied["status"], "EXCLUDED_RAW_ANY_RANK_TIE_OR_DUPLICATE")
        entries[-1]["finish_order"] = 9
        gapped = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(gapped["reasons"], ["HELD_FINISHED_RANK_INVALID_OR_GAPPED"])

    def test_stopped_tail_set_does_not_claim_internal_order(self):
        panel, entries, dims = fixture()
        for row in entries[-2:]:
            row.update(result_status="stopped", finish_order=None)
        panel["field_horse_numbers"][-2:] = list(reversed(panel["field_horse_numbers"][-2:]))
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["status"], "JOIN_CONSISTENT_PENDING_QA")
        self.assertFalse(result["flags"]["stopped_tail_internal_order_proven"])

    def test_disqualified_and_wrong_order_are_held(self):
        panel, entries, dims = fixture()
        entries[-1]["result_status"] = "disqualified"
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["reasons"], ["HELD_DISQUALIFIED_NOT_SUPPORTED"])
        entries[-1]["result_status"] = "finished"
        panel["field_horse_numbers"][:2] = list(reversed(panel["field_horse_numbers"][:2]))
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["reasons"], ["HELD_ROW_ORDER_OR_STOPPED_SET_MISMATCH"])

    def test_payout_result_difference_is_not_repaired(self):
        panel, entries, dims = fixture()
        panel["positive_pairs"]["win"][0]["horse_number"] = 1
        before = deepcopy(panel)
        result = MODULE.reconcile(panel, entries, dims, [])
        self.assertEqual(result["reasons"], ["HELD_PAYOUT_RESULT_SET_DISAGREEMENT"])
        self.assertEqual(panel, before)

    def test_dimensions_are_required_and_not_remapped(self):
        panel, entries, dims = fixture()
        self.assertEqual(MODULE.reconcile(panel, entries, [], [])["reasons"], ["HELD_MISSING_RACE_DIMENSIONS"])
        dims[0]["venue_code"] = "8"
        self.assertEqual(MODULE.reconcile(panel, entries, dims, [])["reasons"], ["HELD_ID_DATE_DIMENSION_MISMATCH"])
        self.assertIsNone(MODULE.calendar_day(datetime(2024, 10, 19, tzinfo=timezone.utc)))

    def test_note_roles_held_without_interpretation(self):
        panel, entries, dims = fixture()
        result = MODULE.reconcile(panel, entries, dims, [{"literal": "取消"}])
        self.assertEqual(result["reasons"], ["HELD_PDF_NOTE_ROLE_NOT_SUPPORTED"])
        result = MODULE.reconcile(panel, entries, dims, [{"literal": "返還"}])
        self.assertEqual(result["reasons"], ["HELD_UNSUPPORTED_SPECIAL_PAYMENT"])


class PrivacyAndDurability(unittest.TestCase):
    def test_public_only_aggregates(self):
        value = {"status": "COMPLETED_PRIVATE_JOIN_LEDGER_PENDING_QA", "status_counts": {"HELD": 1}, "formal_labels_created": 0}
        self.assertEqual(MODULE.public_aggregate(value), value)
        with self.assertRaisesRegex(ValueError, "public_aggregate_forbids_details"):
            MODULE.public_aggregate({**value, "race_id": "synthetic-private"})
        with self.assertRaisesRegex(ValueError, "public_counts_no_identifiers"):
            MODULE.public_aggregate({**value, "status_counts": {"202408050501": 1}})
        with self.assertRaisesRegex(ValueError, "public_source_SHA_only"):
            MODULE.public_aggregate({**value, "source_sha256": {"private": "detail"}})

    def test_typed_integer_and_readback(self):
        self.assertIsNone(MODULE.integer(True))
        self.assertIsNone(MODULE.integer(float("nan")))
        self.assertIsNone(MODULE.integer(1.5))
        self.assertNotEqual(MODULE.canonical({"v": True}), MODULE.canonical({"v": 1}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            MODULE.save(path / "fixture.json", {"synthetic": True})
            self.assertEqual(json.loads((path / "fixture.json").read_text()), {"synthetic": True})
            metadata = MODULE.save_stream(path / "fixture.jsonl.gz", [{"synthetic": True}])
            self.assertEqual(metadata["rows"], 1)
            with self.assertRaises(FileExistsError):
                MODULE.save(path / "fixture.json", {"synthetic": True})


if __name__ == "__main__":
    unittest.main()
