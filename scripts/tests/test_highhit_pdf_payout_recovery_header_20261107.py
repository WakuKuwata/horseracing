from __future__ import annotations
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


m = module(
    "pdf_recovery_header_retry",
    ROOT / "scripts/roi_explore/highhit_pdf_payout_recovery_20261107/retry01.py",
)
fixture = module(
    "pdf_recovery_original_synthetic_fixture",
    ROOT / "scripts/tests/test_highhit_pdf_payout_recovery_20261107.py",
)


def shifted_headers(shift):
    pages = fixture.synthetic_pages()
    for page in pages:
        for column in (0, 1):
            records = sorted(
                [
                    r
                    for r in page["characters"]
                    if r["y"] == 540 and (r["x"] < page["width"] / 2) == (column == 0)
                ],
                key=lambda r: r["x"],
            )
            if not records:
                continue
            text = "".join(r["token"] for r in records)
            match = m.HEADER_RE.search(text)
            assert match is not None
            for r in records[match.start("race") : match.end("race")]:
                r["y"] -= shift
            records[0]["y"] += 0.38
    return pages


class HeaderOnlyTests(unittest.TestCase):
    def test_14point_number_baseline_shift_recovers_twelve_real_digits(self):
        pages = shifted_headers(2.28)
        with self.assertRaises(ValueError):
            fixture.m.extract_layout(pages)
        races, traces = m.extract_layout(pages)
        self.assertEqual([r["race"] for r in races], list(range(1, 13)))
        self.assertEqual(len(traces), 12)
        self.assertEqual(races[5]["program_race_number_annotation"], 7)
        self.assertFalse(races[5]["program_annotation_remapped"])

    def test_body_and_horse_tolerances_do_not_widen(self):
        self.assertEqual(m.LINE_TOL, 1.0)
        self.assertEqual(m.NUMBER_LINE_TOL, 0.1)
        rows = [fixture.char("a", 20, 100, 0), fixture.char("b", 24, 98.5, 1)]
        self.assertEqual(len(m.grouped_lines(rows, m.LINE_TOL)), 2)
        self.assertEqual(len(m.grouped_lines(rows, m.HEADER_LINE_TOL)), 1)
        digits = [
            fixture.char("1", 30, 100, 0),
            fixture.char("2", 34, 99.94, 1),
            fixture.char("3", 38, 99.88, 2),
        ]
        self.assertEqual(len(m.grouped_lines(digits, m.NUMBER_LINE_TOL)), 2)

    def test_more_than_three_points_is_split_without_tolerance_chaining(self):
        with self.assertRaises(ValueError):
            m.extract_layout(shifted_headers(3.01))
        rows = [
            fixture.char("a", 20, 100, 0),
            fixture.char("b", 24, 98, 1),
            fixture.char("c", 28, 96, 2),
        ]
        groups = m.grouped_lines(rows, m.HEADER_LINE_TOL)
        self.assertEqual(len(groups), 2)
        self.assertTrue(
            all(
                max(r["y"] for r in g["records"]) - min(r["y"] for r in g["records"])
                <= 3
                for g in groups
            )
        )


if __name__ == "__main__":
    unittest.main()
