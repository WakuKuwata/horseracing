"""Eight synthetic-only cases; authoring does not authorize running this file."""

import copy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SPEC = importlib.util.spec_from_file_location("qualified_settlement_labels", Path(__file__).with_name("labels.py"))
labels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(labels)


def fixture(place_count=3):
    panel = {"catalog_index": 0, "physical_panel_slot": 1, "status": "POSITIVE_CANDIDATES_ONLY", "race_id": "202406050101", "race_date": "2024-12-01", "positive_pairs": {
        "win": [{"horse_number": 1, "payout_yen": 150, "stake_yen": 100}],
        "place": [{"horse_number": n, "payout_yen": 110 + 10 * n, "stake_yen": 100} for n in range(1, place_count + 1)],
    }}
    primary = {"catalog_index": 0, "physical_panel_slot": 1, "status": labels.JOIN, "race_id": panel["race_id"], "race_date": panel["race_date"], "notes": [], "reasons": [], "flags": {"db_fullfield_verified": True, "db_rank_status_verified": True, "pdf_row_order_matched": True, "positive_pairs_complete": True}, "raw_all_entry_count": 5, "raw_started_count": 4, "pdf_field_horse_numbers": [1, 2, 3, 4], "observed_positive_winner_numbers": {"win": [1], "place": list(range(1, place_count + 1))}, "observed_place_positive_count": place_count}
    fact = {"catalog_index": 0, "physical_panel_slot": 1, "expected_primary": copy.deepcopy(primary), "predicates": {name: {"state": "PASS", "requires": [], "unmet": []} for name in labels.PREDICATES}, "additional_findings": [], "all_evaluated_failures": [], "predicate_unreached": [], "primary_unreached_predicates": [], "independent_first_blocking_reason": None, "notes": [], "pdf_stream_facts": {"ordinary_pdf_reconstructed": True, "notes": []}, "partition": {"all_entries": 5, "started": 4, "nonstarted": 1, "disjoint_and_complete": True}}
    comparison = {"catalog_index": 0, "physical_panel_slot": 1, "same": True, "different_fields": []}
    money = {"id": "synthetic-card", "status": labels.MATCH, "reasons": [], "candidate_pairs_accessed": True, "candidate_status": panel["status"]}
    entries = [{"race_id": panel["race_id"], "race_date": panel["race_date"], "horse_id": "synthetic-horse-" + str(n), "horse_number": n, "entry_status": "excluded" if n == 5 else "started", "result_status": None if n == 5 else "stopped" if n == 4 else "finished", "finish_order": None if n == 5 else 0 if n == 4 else n, "n_entries": 5, "n_started": 4} for n in range(1, 6)]
    card = {"id": "synthetic-card", "catalog_index": 0, "page0": 0, "column": 0}
    return panel, primary, fact, comparison, money, entries, card, "synthetic-provenance"


class QualifiedSettlementTests(unittest.TestCase):
    def test_01_place2_place3_stopped_and_unknown_asof_k(self):
        for count in (2, 3):
            ledger, rows = labels.qualify_one(*fixture(count))
            self.assertEqual(ledger["status"], "QUALIFIED_SETTLEMENT_STARTED_ONLY")
            self.assertEqual(len(rows), 4)
            self.assertEqual(sum(r["official_win_hit"] for r in rows), 1)
            self.assertEqual(sum(r["official_place_hit"] for r in rows), count)
            self.assertEqual(rows[0]["win_return_yen_per100"], 150)
            self.assertEqual(rows[-1]["result_status"], "stopped")
            self.assertEqual((rows[-1]["official_win_hit"], rows[-1]["official_place_hit"], rows[-1]["win_return_yen_per100"], rows[-1]["place_return_yen_per100"]), (0, 0, 0, 0))
            for row in rows:
                self.assertIsNone(row["sale_start_headcount"])
                self.assertIsNone(row["asof_place_k"])
                self.assertFalse(row["forecast_k_asof_known"])
                self.assertFalse(row["model_training_eligible"])
                self.assertTrue(row["settlement_fact_qualified"])

    def test_02_held_exception_unknown_and_unreached_never_zero_labels(self):
        for kind in ("money_held", "tie", "cancelled", "unsupported_note", "unreached", "missing_predicate", "finding", "raw_unknown"):
            parts = list(fixture())
            panel, primary, fact, _, money = parts[:5]
            if kind == "money_held":
                money.update(status="HELD", reasons=["synthetic-existing-B029-like-hold"], candidate_pairs_accessed=False)
            elif kind in {"tie", "cancelled"}:
                panel["status"] = "EXCLUDED_DEAD_HEAT" if kind == "tie" else "CANCELLED_NO_RACE"
                primary["status"] = "SKIP_PREVIOUS_EXPLICIT_DEAD_HEAT" if kind == "tie" else "SKIP_CANCELLED_NO_RACE"
                fact["predicates"] = {}
                money.update(status="PREDEFINED_EXCEPTION_STRUCTURAL_RECORD", candidate_status=panel["status"], candidate_pairs_accessed=False)
            elif kind == "unsupported_note":
                primary.update(status="HELD", notes=[{"literal": "競走中止"}], reasons=["HELD_PDF_NOTE_ROLE_NOT_SUPPORTED"])
                fact["notes"] = [{"literal": "競走中止"}]
            elif kind == "unreached":
                fact["predicates"]["finished_ranks_complete"] = {"state": "UNREACHED", "requires": ["finished_ranks_unique"], "unmet": ["finished_ranks_unique"]}
                fact["predicate_unreached"] = ["finished_ranks_complete"]
            elif kind == "missing_predicate":
                del fact["predicates"]["no_disqualified"]
            elif kind == "raw_unknown":
                primary.update(status="HELD", reasons=["HELD_MISSING_RESULT_FIELD"])
                fact["predicates"]["entries_present"]["state"] = "FAIL"
                parts[5] = []
            else:
                fact["additional_findings"] = ["synthetic-strict-stake-type"]
            fact["expected_primary"] = copy.deepcopy(primary)
            ledger, rows = labels.qualify_one(*parts)
            self.assertEqual(ledger["status"], "HELD")
            self.assertEqual(rows, [])
            self.assertFalse(ledger["settlement_fact_qualified"])
            self.assertIsNone(ledger["qualified_started_label_rows"])
            if kind in {"tie", "cancelled", "raw_unknown"}:
                self.assertEqual(ledger["raw_scan_status"], "NOT_SCANNED")
                self.assertIsNone(ledger["raw_entry_count"])
                self.assertIsNone(ledger["raw_nonstarter_count"])

    def test_03_nonstarter_exclusion_partition_and_duplicate_failure(self):
        parts = fixture()
        ledger, rows = labels.qualify_one(*parts)
        self.assertEqual(ledger["qualified_nonstarter_excluded"], 1)
        self.assertEqual(ledger["raw_nonstarter_count"], 1)
        self.assertNotIn("synthetic-horse-5", {r["horse_id"] for r in rows})
        for kind in ("duplicate_id", "duplicate_number", "nonstarter_result", "partition", "date"):
            modified = list(fixture())
            if kind == "duplicate_id":
                modified[5][1]["horse_id"] = modified[5][0]["horse_id"]
            elif kind == "duplicate_number":
                modified[5][1]["horse_number"] = 1
            elif kind == "nonstarter_result":
                modified[5][-1]["result_status"] = "finished"
            elif kind == "partition":
                modified[2]["partition"]["nonstarted"] = 0
            else:
                modified[5][0]["race_date"] = "2024-12-02"
            with self.assertRaises(labels.QualificationStop):
                labels.qualify_one(*modified)

    def test_04_integer_payment_positive_set_and_stopped_contradictions(self):
        for key, value in (("payout_yen", True), ("payout_yen", 150.0), ("payout_yen", 105), ("payout_yen", 0), ("stake_yen", 100.0), ("stake_yen", True), ("horse_number", True)):
            parts = list(fixture())
            parts[0]["positive_pairs"]["win"][0][key] = value
            with self.assertRaises(labels.QualificationStop):
                labels.qualify_one(*parts)
        for kind in ("duplicate_paid", "paid_stopped", "wrong_rank", "stopped_rank", "declared_count"):
            parts = list(fixture())
            if kind == "duplicate_paid":
                parts[0]["positive_pairs"]["place"][1]["horse_number"] = 1
            elif kind == "paid_stopped":
                parts[0]["positive_pairs"]["place"][2]["horse_number"] = 4
            elif kind == "wrong_rank":
                parts[5][0]["finish_order"] = 2
            elif kind == "stopped_rank":
                parts[5][3]["finish_order"] = 1
            else:
                parts[5][0]["n_started"] = 99
            with self.assertRaises(labels.QualificationStop):
                labels.qualify_one(*parts)

    def test_05_physical_crosskey_closure_and_changed_SHA_stop(self):
        rows = [{"catalog_index": d, "physical_panel_slot": s} for d in range(2) for s in range(1, 4)]
        self.assertEqual(len(labels.index_slots(rows, 2, 3)), 6)
        for changed in (rows[:-1], rows + [rows[0]], rows + [{"catalog_index": 2, "physical_panel_slot": 1}]):
            with self.assertRaises(labels.QualificationStop):
                labels.index_slots(changed, 2, 3)
        for kind in ("money_id", "primary_key", "fact_disagrees"):
            parts = list(fixture())
            if kind == "money_id":
                parts[4]["id"] = "different-synthetic-card"
            elif kind == "primary_key":
                parts[1]["physical_panel_slot"] = 2
            else:
                parts[2]["expected_primary"]["raw_started_count"] = 3
            with self.assertRaises(labels.QualificationStop):
                labels.qualify_one(*parts)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / labels.HELPER
            path.parent.mkdir(parents=True)
            path.write_text("synthetic changed source; never imported")
            with mock.patch.object(labels, "ROOT", root), mock.patch.object(labels.importlib.util, "spec_from_file_location") as importer:
                with self.assertRaises(labels.QualificationStop):
                    labels.infrastructure({labels.HELPER: labels.ANCHORS[labels.HELPER]})
                importer.assert_not_called()

    def test_06_parquet_readback_exclusive_and_private_public_boundary(self):
        import pyarrow
        import pyarrow.parquet

        _, rows = labels.qualify_one(*fixture())
        io = SimpleNamespace(LIMITS={"qualified_started_rows": 14778, "projected_uncompressed_bytes": 268435456, "projected_compressed_bytes": 67108864, "projected_rowgroup_rows": 1000000}, directory_sync=lambda p: None)
        packages = {"pyarrow": pyarrow, "pyarrow.parquet": pyarrow.parquet}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic.parquet"
            receipt = labels.write_parquet(io, packages, path, rows)
            self.assertEqual(receipt["rows"], 4)
            self.assertEqual(receipt["value_and_key_sha256"], labels.table_digest(rows))
            self.assertEqual(receipt["sha256"], labels.digest(path))
            schema = pyarrow.parquet.ParquetFile(path).schema_arrow
            self.assertEqual(schema.field("official_win_hit").type, pyarrow.int8())
            self.assertEqual(schema.field("win_return_yen_per100").type, pyarrow.int64())
            self.assertFalse(schema.field("official_amount_image_QA").nullable)
            with self.assertRaises(FileExistsError):
                labels.write_parquet(io, packages, path, rows)
            with self.assertRaises(labels.QualificationStop):
                labels.table_digest(rows + [rows[0]])
        public = {"status": "COMPLETED_QUALIFIED_OFFICIAL_SETTLEMENT_FACTS", "qualification_scope": "QUALIFIED_STARTED_ROWS_ONLY", "qualified_started_label_rows": 4, "settlement_fact_qualified": True, "official_amount_image_QA": True, "can_adopt": False}
        labels.public_aggregate(public)
        for extra in ({"race_id": "synthetic"}, {"amount": 150}, {"rank": 1}, {"qualified_started_label_rows": True}, {"ROI_scores": 1}, {"can_adopt": True}, {"model_training_eligible": True}, {"forecast_k_asof_known": True}, {"errorclass": "private detail"}):
            with self.assertRaises(labels.QualificationStop):
                labels.public_aggregate({**public, **extra})

    def test_07_unreached_reader_agreement_hold_without_candidate_key(self):
        parts = list(fixture())
        money = parts[4]
        del money["candidate_status"]
        money.update(status="HELD", reasons=["synthetic_reader_agreement_failure"], candidate_pairs_accessed=False)
        ledger, rows = labels.qualify_one(*parts)
        self.assertEqual(rows, [])
        self.assertEqual(ledger["status"], "HELD")
        self.assertIn("MONETARY_CANDIDATE_NOT_ACCESSED", ledger["reasons"])
        self.assertEqual(ledger["source_monetary_reasons"], ["synthetic_reader_agreement_failure"])
        self.assertFalse(ledger["settlement_fact_qualified"])
        self.assertIsNone(ledger["qualified_started_label_rows"])
        for state, accessed in ((labels.MATCH, True), ("HELD", True), ("PREDEFINED_EXCEPTION_STRUCTURAL_RECORD", False)):
            changed = list(fixture())
            del changed[4]["candidate_status"]
            changed[4].update(status=state, candidate_pairs_accessed=accessed)
            with self.assertRaisesRegex(labels.QualificationStop, "unreached_monetary_candidate_contract"):
                labels.qualify_one(*changed)
        changed = list(fixture())
        changed[4].update(status="HELD", candidate_pairs_accessed=False, candidate_status="CANCELLED_NO_RACE")
        with self.assertRaisesRegex(labels.QualificationStop, "monetary_candidate_status_crosskey"):
            labels.qualify_one(*changed)

    def test_08_fixed_monetary_output_path_with_optional_out(self):
        prefix = "artifacts/highhit-pdf-monetary-comparison-20261108/coordinator-private/"
        self.assertEqual(labels.monetary_output_path("B002", {"batch": "B002", "attempt": 1, "exit_code": 0}), prefix + "B002-first")
        self.assertEqual(labels.monetary_output_path("B001", {"out": prefix + "B001-first"}), prefix + "B001-first")
        for batch in ("B000", "B106", "b001", "B1", "B001/../B002", None, True):
            with self.assertRaises(labels.QualificationStop):
                labels.monetary_output_path(batch, {})
        for execution in ({"out": prefix + "B002-first"}, {"out": prefix + "B001-first/"}, {"out": "../different"}, {"out": None}, {"batch": "B002"}):
            with self.assertRaises(labels.QualificationStop):
                labels.monetary_output_path("B001", execution)


if __name__ == "__main__":
    unittest.main()
