"""Synthetic access-gate fixtures. Coordinator runs only after source freeze."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("monetary_comparison_synthetic", Path(__file__).with_name("compare.py"))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
IMAGE_ROOT = "artifacts/highhit-pdf-monetary-comparison-20261108/synthetic"
IMAGE_SHA = "a" * 64
ALLOWED = {IMAGE_SHA: {IMAGE_ROOT + "/image.png"}}


class CountingDict(dict):
    def __init__(self, values):
        super().__init__(values)
        self.pair_accesses = 0
        self.status_accesses = 0

    def __getitem__(self, key):
        if key == "positive_pairs":
            self.pair_accesses += 1
        if key == "status":
            self.status_accesses += 1
        return super().__getitem__(key)


def fixture():
    printed = {"year": 2024, "month": 10, "day": 19, "venue": "京都", "kai": 5, "nichime": 5, "race": 1}
    record = {"id": "synthetic-current", "printed_identity": printed, "state": "usual", "clipped_or_uncertain": False, "viewed_images_SHA": [IMAGE_SHA], "prior_exposure_disclosed": True, "extra_missing_notes": "synthetic"}
    record.update({key: True for key in MODULE.FLAGS})
    for kind, values in (("WIN", [(2, 220)]), ("PLACE", [(2, 110), (5, 130), (7, 180)])):
        record[kind + "_pairs"] = [{"horse_number_or_null": horse, "payout_yen_or_null": yen, "clarity": "clear"} for horse, yen in values]
        record["observed_" + kind + "_count"] = len(values)
    candidate = CountingDict({**printed, "status": "POSITIVE_CANDIDATES_ONLY", "positive_pairs": {kind.lower(): [{"horse_number": p["horse_number_or_null"], "payout_yen": p["payout_yen_or_null"]} for p in record[kind + "_pairs"]] for kind in ("WIN", "PLACE")}})
    return record, deepcopy(record), {"id": record["id"]}, candidate


class AccessGates(unittest.TestCase):
    def compare(self, left, right, card, candidate):
        calls = []

        def loader(current):
            calls.append(current["id"])
            return candidate

        result = MODULE.compare_one(left, right, card, ALLOWED, loader, IMAGE_ROOT)
        return result, calls

    def test_normal_match_and_metadata_shapes(self):
        left, right, card, candidate = fixture()
        left["viewed_images_SHA"] = [{"path": "image.png", "sha256": IMAGE_SHA, "stored_dimensions": [10, 10]}]
        result, calls = self.compare(left, right, card, candidate)
        self.assertEqual(result["status"], "AMOUNT_MATCH_PENDING_PIXEL_AUDIT_AND_FULLFIELD")
        self.assertEqual(len(calls), 1)
        self.assertEqual(candidate.pair_accesses, 1)

    def test_future_ID_never_loads_any_candidate(self):
        left, right, card, candidate = fixture()
        left["id"] = right["id"] = "synthetic-future"
        result, calls = self.compare(left, right, card, candidate)
        self.assertEqual(result["status"], "HELD")
        self.assertFalse(calls)
        self.assertEqual(candidate.status_accesses, 0)
        self.assertEqual(candidate.pair_accesses, 0)

    def test_first_phase_has_no_candidate_access(self):
        prepared = []
        fixtures = [fixture() for _ in range(8)]
        for left, right, card, _ in fixtures:
            prepared.append(MODULE.reader_agreement(left, right, card, ALLOWED, IMAGE_ROOT))
        self.assertEqual(len(prepared), 8)
        self.assertTrue(all(candidate.status_accesses == candidate.pair_accesses == 0 for _, _, _, candidate in fixtures))

    def test_unknown_bool_null_and_uncertain_do_not_access(self):
        mutations = [
            lambda r: r.update(state="unknown"),
            lambda r: r["WIN_pairs"][0].update(payout_yen_or_null=None),
            lambda r: r["WIN_pairs"][0].update(horse_number_or_null=True),
            lambda r: r["WIN_pairs"][0].update(clarity="uncertain"),
            lambda r: r.update(observed_WIN_count=True),
            lambda r: r["printed_identity"].update(year=None),
            lambda r: r.update(clipped_or_uncertain=True),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                left, right, card, candidate = fixture()
                mutate(left)
                mutate(right)
                result, calls = self.compare(left, right, card, candidate)
                self.assertEqual(result["status"], "HELD")
                self.assertFalse(calls)
                self.assertEqual(candidate.pair_accesses, 0)

    def test_duplicate_and_pair_order_are_not_repaired(self):
        left, right, card, candidate = fixture()
        for record in (left, right):
            record["PLACE_pairs"].append(deepcopy(record["PLACE_pairs"][0]))
            record["observed_PLACE_count"] += 1
        self.assertFalse(self.compare(left, right, card, candidate)[1])
        left, right, card, candidate = fixture()
        right["PLACE_pairs"].reverse()
        self.assertFalse(self.compare(left, right, card, candidate)[1])
        self.assertEqual(candidate.pair_accesses, 0)

    def test_free_observed_lengths_not_forced(self):
        left, right, _, _ = fixture()
        for record in (left, right):
            record["WIN_pairs"] *= 0
            record["observed_WIN_count"] = 0
            record["PLACE_pairs"] = []
            record["observed_PLACE_count"] = 0
        self.assertEqual(MODULE.reading(left, ALLOWED)["WIN"], [])

    def test_exception_never_reads_positive_pairs(self):
        left, right, card, _ = fixture()
        for record in (left, right):
            record.update(state="cancelled", WIN_pairs=[], PLACE_pairs=[], observed_WIN_count=0, observed_PLACE_count=0)
            for flag in MODULE.FLAGS[1:]:
                record[flag] = False
        candidate = CountingDict({"status": "CANCELLED_NO_RACE", "race": 1})
        result, calls = self.compare(left, right, card, candidate)
        self.assertEqual(result["status"], "PREDEFINED_EXCEPTION_STRUCTURAL_RECORD")
        self.assertIn("EXCEPTION_IDENTITY_PARTIAL", result["reasons"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(candidate.pair_accesses, 0)

    def test_identity_or_image_difference_blocks_pair_access(self):
        left, right, card, candidate = fixture()
        candidate["race"] = 2
        self.assertEqual(self.compare(left, right, card, candidate)[0]["status"], "HELD")
        self.assertEqual(candidate.pair_accesses, 0)
        left, right, card, candidate = fixture()
        left["viewed_images_SHA"] = [{"path": "future.png", "sha256": IMAGE_SHA}]
        self.assertFalse(self.compare(left, right, card, candidate)[1])
        self.assertEqual(candidate.pair_accesses, 0)


class BatchAndDurability(unittest.TestCase):
    def test_oversize_exact_single_card_image(self):
        card = {"id": "synthetic-current", "image": {"path": "image.png", "png_sha256": IMAGE_SHA, "png_dimensions": [10, 10], "png_bytes": 100}}
        item = {"ids": [card["id"]], "use_individual_card": deepcopy(card["image"])}
        self.assertEqual(MODULE.reading_image_record(item, card), card["image"])
        bad_items = [
            {**item, "ids": ["synthetic-other"]},
            {**item, "ids": [card["id"], "synthetic-extra"]},
            {**item, "use_individual_card": {**card["image"], "path": "other.png"}},
            {**item, "unexpected": True},
        ]
        for bad in bad_items:
            with self.assertRaises(ValueError):
                MODULE.reading_image_record(bad, card)
        normal = {"ids": [card["id"]], "resized": False, "source_card_SHA": {card["id"]: IMAGE_SHA}, "image": {"path": "sheet.png"}}
        self.assertEqual(MODULE.reading_image_record(normal, card), normal["image"])

    def test_metadata_aliases_and_order_extra_duplicate_rejection(self):
        ids = [f"synthetic-{i}" for i in range(8)]
        base = {"batch_id": "synthetic-batch", "records": [{"id": ident} for ident in ids]}
        MODULE.validate_reader({**base, "reader_manifest_sha256": "manifest", "reader_assignment_sha256": "assignment"}, ids, "synthetic-batch", "manifest", "assignment")
        other = {**base, "public_reader_manifest_sha256": "manifest", "teacher_reads": 0}
        MODULE.validate_reader(other, ids, "synthetic-batch", "manifest", "assignment")
        for records in (list(reversed(base["records"])), base["records"] + [{"id": "extra"}], base["records"][:-1] + [base["records"][0]]):
            with self.assertRaises(ValueError):
                MODULE.validate_reader({**other, "records": records}, ids, "synthetic-batch", "manifest", "assignment")

    def test_SHA_change_and_private_failure(self):
        parent = MODULE.ROOT / "artifacts/highhit-pdf-monetary-comparison-20261108"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            root = Path(tmp)
            data = root / "synthetic.json"
            data.write_text('{"synthetic":true}')
            frozen = MODULE.Frozen({str(data.relative_to(MODULE.ROOT)): hashlib.sha256(data.read_bytes()).hexdigest()})
            frozen.check()
            data.write_text('{"synthetic":false}')
            with self.assertRaises(ValueError):
                frozen.check()
            protocol = root / "bad-protocol.json"
            protocol.write_text('{"synthetic_private_value":"never-public",')
            out = root / "private-output"
            result = MODULE.run(protocol, out)
            self.assertEqual(result["status"], "GLOBAL_STOP_NO_AUTOMATIC_RETRY")
            self.assertNotIn("never-public", json.dumps(result))
            self.assertTrue((out / "failure.json").is_file())
            with self.assertRaises(ValueError):
                MODULE.run(protocol, out)


if __name__ == "__main__":
    unittest.main()
