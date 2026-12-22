"""Small synthetic scope/state/semantic fixtures only. Real70 processing stays0."""

import copy
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).with_name("bridge.py")
spec = importlib.util.spec_from_file_location("conservative_bridge", SOURCE)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)
FONT = "f" * 64


def payload(advance=600):
    return {
        "fontMatrix": [1, 0, 0, 1, 0, 0],
        "advance": advance,
        "path": [
            ["moveTo", [[0, 0]]],
            ["lineTo", [[2, 0]]],
            ["lineTo", [[2, 1]]],
            ["closePath", []],
        ],
    }


def font(resource="/A", page=0, diff=None, tounicode=False, subtype="/Type1"):
    enc = {"/Differences": diff or [9, "/a"]}
    row = {
        "page0": page,
        "resource": resource,
        "font_object": 1,
        "subtype": subtype,
        "basefont": "synthetic",
        "encoding": enc,
        "ToUnicode_present": tounicode,
        "embedded": [
            {
                "leaf_index": 0,
                "stream_kind": "/FontFile3",
                "stream_subtype": "/Type1C",
                "sha256": FONT,
                "size_bytes": 1,
                "candidate_Type1C_noToUnicode_Differences": not tounicode
                and subtype == "/Type1",
                "pilot_font_bytes_exact": False,
                "alias_mode_ambiguous_observed": False,
            }
        ],
        "ToUnicode_stream_sha256": "1" * 64 if tounicode else None,
        "ToUnicode_object": None,
        "ToUnicode_mode": {"synthetic": True} if tounicode else None,
        "Encoding_object": None,
        "Differences_code_to_glyph": {},
        "classification": "synthetic",
    }
    mapping = {}
    code = None
    for value in enc["/Differences"]:
        if type(value) is int:
            code = value
        else:
            mapping[str(code)] = value
            code += 1
    row["Differences_code_to_glyph"] = mapping
    row["alias_mode_sha256"] = bridge.signature(
        {
            "Encoding": enc,
            "ToUnicode_present": tounicode,
            "ToUnicode_stream_sha256": row["ToUnicode_stream_sha256"],
            "ToUnicode_mode": row["ToUnicode_mode"],
        }
    )
    return row


def outlines(second=None):
    one = payload()
    two = copy.deepcopy(one) if second is None else second
    return bridge.outline_index(
        [
            {
                "font_sha256": FONT,
                "glyph_name": name,
                "classification": "unknown_exact_shape",
                "signature": bridge.signature(value),
                "payload": value,
            }
            for name, value in [("a", one), ("b", two)]
        ]
    )


def tf(index=0, resource="/A"):
    return {
        "page0": 0,
        "operation_index": index,
        "operator": "Tf",
        "selected_font_resource": resource,
        "font_size": 8,
    }


def text(index=1, resource="/A", code=9):
    return {
        "page0": 0,
        "operation_index": index,
        "operator": "Tj",
        "font_resource": resource,
        "resource_resolved": True,
        "chunks": [
            {"chunk_index": 0, "raw_hex": bytes([code]).hex(), "raw_byte_length": 1}
        ],
        "prefix_numeric_operands": [],
    }


def character(font_sha=FONT, code=9):
    return {
        "font_sha256": font_sha,
        "unicode": code,
        "generated_flag": 0,
        "text_object_matrix": [1, 0, 0, 1, 0, 0],
        "text_object_handle_within_page": 1,
    }


class BridgeTests(unittest.TestCase):
    def temp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name).resolve()

    def test_unused_alias_is_included_and_different_geometry_held(self):
        scopes, pages, _, _ = bridge.build_scopes(
            [font("/A"), font("/unused", diff=[9, "/b"])], 0
        )
        _, geometry, reasons = bridge.all_scope_geometry(
            pages[0][FONT], 9, outlines(payload(601))
        )
        self.assertEqual(len(scopes), 2)
        self.assertIsNone(geometry)
        self.assertIn("all_resource_geometry_not_unanimous", reasons)
        status, number, _, _ = bridge.numeric_record(
            geometry,
            {
                "status": "NUMERIC_MEANING_CANDIDATE",
                "numeric_value": 7,
                "kind": "plain_integer",
                "use_allowed": True,
            },
            reasons,
        )
        self.assertEqual(status, "HELD")
        self.assertIsNone(number)

    def test_different_modes_same_used_exact_geometry_allowed_without_page_transfer(
        self,
    ):
        rows = [
            font("/A", diff=[9, "/a", 10, "/a"]),
            font("/B", diff=[9, "/b", 10, "/b"]),
            font("/C", page=1, diff=[9, "/a"]),
        ]
        _, pages, _, final = bridge.build_scopes(rows, 0)
        self.assertEqual(len(final[FONT]), 3)
        resolved, geometry, reasons = bridge.all_scope_geometry(
            pages[0][FONT], 9, outlines()
        )
        self.assertEqual(len(resolved), 2)
        self.assertIsNotNone(geometry)
        self.assertFalse(reasons)
        self.assertEqual(len(pages[1][FONT]), 1)
        parity = [
            {
                "scope": "whole_document_final_alias_modes",
                "font_sha256": FONT,
                "mode_sha256": final[FONT],
                "ambiguous": True,
            }
        ]
        bridge.final_alias_check(final, parity)
        parity[0]["ambiguous"] = False
        with self.assertRaisesRegex(ValueError, "whole_document_alias"):
            bridge.final_alias_check(final, parity)

    def test_missing_code_unsupported_mode_notdef_and_missing_payload_remain_held(self):
        fixtures = [
            (font(diff=[10, "/a"]), "missing_explicit_Differences_code"),
            (font(tounicode=True), "unsupported_font_mode"),
            (font(subtype="/Type0"), "unsupported_font_mode"),
            (font(diff=[9, "/.notdef"]), "notdef_not_numeric"),
            (font(diff=[9, "/missing"]), "referenced_glyph_payload_missing"),
        ]
        for record, reason in fixtures:
            with self.subTest(reason=reason):
                _, pages, _, _ = bridge.build_scopes([record], 0)
                _, geometry, reasons = bridge.all_scope_geometry(
                    pages[0][FONT], 9, outlines()
                )
                self.assertIsNone(geometry)
                self.assertIn(reason, reasons)

    def test_repeated_tuples_do_not_resolve_alias_membership(self):
        _, pages, resources, _ = bridge.build_scopes(
            [font("/A"), font("/B", diff=[9, "/b"])], 0
        )
        left = [tf(), text(), tf(2, "/B"), text(3, "/B")]
        right = [tf(0, "/B"), text(1, "/B"), tf(2, "/A"), text(3, "/A")]
        one = bridge.operation_sequences(left, resources[0], {FONT})[0]
        two = bridge.operation_sequences(right, resources[0], {FONT})[0]
        self.assertEqual(one, two)
        self.assertIsNone(
            bridge.all_scope_geometry(pages[0][FONT], 9, outlines(payload(601)))[1]
        )

    def test_control_byte9_preserved_and_global_font_interleave_detected(self):
        _, _, resources, _ = bridge.build_scopes([font()], 0)
        raw, _, uses, issues = bridge.operation_sequences(
            [tf(), text()], resources[0], {FONT}
        )
        self.assertEqual(raw, [(FONT, 9)])
        self.assertEqual(uses[0]["code"], 9)
        self.assertFalse(issues)
        self.assertTrue(
            bridge.sequence_proof(raw, [character()], {FONT})["page_global_equal"]
        )
        other = "e" * 64
        proof = bridge.sequence_proof(
            [(FONT, 9), (other, 2)], [character(other, 2), character()], {FONT, other}
        )
        self.assertTrue(proof["all_perfont_equal"])
        self.assertFalse(proof["page_global_equal"])

    def test_qQ_restore_and_corrupt_saved_font_state_is_global_failure(self):
        _, _, resources, _ = bridge.build_scopes([font("/A"), font("/B")], 0)
        rows = [
            tf(),
            {
                "page0": 0,
                "operation_index": 1,
                "operator": "q",
                "font_before_after": "/A",
                "stack_depth_after": 1,
            },
            tf(2, "/B"),
            text(3, "/B"),
            {
                "page0": 0,
                "operation_index": 4,
                "operator": "Q",
                "font_after": "/A",
                "stack_depth_after": 0,
            },
            text(5, "/A"),
        ]
        self.assertEqual(
            len(bridge.operation_sequences(rows, resources[0], {FONT})[0]), 2
        )
        rows[4]["font_after"] = "/B"
        with self.assertRaisesRegex(ValueError, "Q_state_mismatch"):
            bridge.operation_sequences(rows, resources[0], {FONT})

    def test_recorded_invalid_arity_and_chunk_gap_hold_not_false_schema_error(self):
        _, _, resources, _ = bridge.build_scopes([font()], 0)
        bad = text()
        bad.pop("prefix_numeric_operands")
        bad["chunks"] = []
        evidence = [{"operation_index": 1, "reason": "invalid_textshow_arity"}]
        result = bridge.operation_sequences([tf(), bad], resources[0], {FONT}, evidence)
        self.assertIn("invalid_textshow_arity", result[3])
        gap = text()
        gap["chunks"][0]["chunk_index"] = 2
        evidence = [{"operation_index": 1, "reason": "unpreserved_text_operand"}]
        result = bridge.operation_sequences([tf(), gap], resources[0], {FONT}, evidence)
        self.assertIn("unpreserved_text_operand", result[3])
        self.assertEqual(result[2][0]["chunk_index"], 2)
        with self.assertRaisesRegex(ValueError, "unexplained_chunk_index_gap"):
            bridge.operation_sequences([tf(), gap], resources[0], {FONT})

    def test_code_consensus_does_not_override_bad_character_context(self):
        row = character()
        self.assertIsNone(bridge.char_context(row))
        for matrix in (
            [1, 0.01, 0, 1, 0, 0],
            [-1, 0, 0, 1, 0, 0],
            [1, 0, 0, 1, float("nan"), 0],
            None,
        ):
            changed = {**row, "text_object_matrix": matrix}
            self.assertIsNotNone(bridge.char_context(changed))
        self.assertEqual(
            bridge.char_context({**row, "generated_flag": 1}), "GENERATED_NOT_AUTHENTIC"
        )
        status, value, _, _ = bridge.numeric_record(
            (bridge.signature(payload()), bridge.payload_bytes(payload()), payload()),
            {
                "status": "NON_NUMERIC",
                "numeric_value": None,
                "kind": "non_numeric",
                "use_allowed": False,
            },
            [],
        )
        self.assertEqual(status, "HELD")
        self.assertIsNone(value)

    def test_empty_target_page_is_preserved_and_bad_instance_cannot_use_code(self):
        record = font()
        mode = record["alias_mode_sha256"]
        shape = payload()
        sig = bridge.signature(shape)
        char = {
            **character(),
            "page0": 0,
            "index": 0,
            "font_id_within_page": 0,
            "x": 10,
            "y": 10,
            "token": "control-code",
            "text_object_matrix": [-1, 0, 0, 1, 0, 0],
        }

        def page(number, count):
            return {
                "page0": number,
                "character_count": count,
                "rotation": 0,
                "pypdf_rotation": 0,
                "UserUnit": 1,
                "MediaBox": [0, 0, 100, 100],
                "CropBox": [0, 0, 100, 100],
                "width": 100,
                "height": 100,
                "actual_nested_Form_coverage_complete": True,
            }

        streams = {
            "fonts": [record],
            "outlines": [
                {
                    "font_sha256": FONT,
                    "glyph_name": "a",
                    "classification": "unknown_exact_shape",
                    "signature": sig,
                    "payload": shape,
                }
            ],
            "operations": [tf(), text()],
            "characters": [char],
            "unsupported": [],
            "pages": [page(0, 1), page(1, 0)],
            "font-parity": [
                {
                    "scope": "whole_document_final_alias_modes",
                    "font_sha256": FONT,
                    "mode_sha256": [mode],
                    "ambiguous": False,
                },
                {
                    "page0": 0,
                    "font_id": 0,
                    "sha256": FONT,
                    "bytes": 1,
                    "classification": "embedded_candidate_exact_bytes",
                    "character_uses": 1,
                },
                {
                    "page0": 0,
                    "font_sha256": FONT,
                    "comparison": "candidate_noToUnicode_rawbytes_vs_PDFium_unicode",
                    "raw_count": 1,
                    "PDFium_count": 1,
                    "exact_sequence_observed": True,
                    "known_pilot_mode": False,
                    "applicable_nonempty": False,
                },
            ],
        }
        root = self.temp()
        prefix = "artifacts/highhit-pdf-bulk-inventory-20261107/run01/000/"
        directory = root / prefix
        directory.mkdir(parents=True)
        document = {
            "catalog_index": 0,
            "streams": {kind: prefix + kind + ".jsonl.gz" for kind in bridge.STREAMS},
            "stream_manifest_path": prefix + "stream-manifest.json",
        }

        def persist():
            manifest = {}
            for kind, records in streams.items():
                path = root / document["streams"][kind]
                content = b"".join(bridge.canon(row) + b"\n" for row in records)
                with gzip.open(path, "wb") as file:
                    file.write(content)
                manifest[kind + ".jsonl.gz"] = {
                    "records": len(records),
                    "uncompressed_bytes": len(content),
                    "uncompressed_sha256": bridge.hashlib.sha256(content).hexdigest(),
                    "compressed_sha256": bridge.sha(path),
                }
            (root / document["stream_manifest_path"]).write_text(json.dumps(manifest))
            (directory / "summary.json").write_text(
                json.dumps(
                    {"parser_status": "INVENTORIED", "pages": 2, "characters": 1}
                )
            )

        meanings = {
            sig: {
                "status": "NUMERIC_MEANING_CANDIDATE",
                "numeric_value": 3,
                "kind": "plain_integer",
                "use_allowed": True,
                "canonical_payload": bridge.payload_bytes(shape),
            }
        }
        char["text_object_matrix"] = [1, 0, 0, 1, 0, 0]
        persist()
        with patch.object(bridge, "ROOT", root):
            result = bridge.process_document(
                document, meanings, {"legacy_font_sha256": []}
            )
        self.assertEqual([row["page0"] for row in result["page_proofs"]], [0, 1])
        self.assertEqual(
            result["page_proofs"][1]["sequence_proof"]["raw_target_occurrences"], 0
        )
        self.assertEqual(
            result["code_consensus"][0]["classification"], "NUMERIC_MEANING_CANDIDATE"
        )
        self.assertEqual(
            result["character_admission"][0]["character_admission"],
            "NUMERIC_MEANING_CANDIDATE",
        )
        self.assertEqual(result["character_admission"][0]["numeric_value"], 3)
        char["text_object_matrix"] = [-1, 0, 0, 1, 0, 0]
        persist()
        with patch.object(bridge, "ROOT", root):
            held = bridge.process_document(
                document, meanings, {"legacy_font_sha256": []}
            )
        self.assertEqual(
            held["code_consensus"][0]["classification"], "NUMERIC_MEANING_CANDIDATE"
        )
        self.assertEqual(held["character_admission"][0]["character_admission"], "HELD")
        self.assertIsNone(held["character_admission"][0]["numeric_value"])
        streams["font-parity"][-1]["exact_sequence_observed"] = False
        persist()
        with (
            patch.object(bridge, "ROOT", root),
            self.assertRaisesRegex(
                ValueError, "saved_perfont_parity_self_contradiction"
            ),
        ):
            bridge.process_document(document, meanings, {"legacy_font_sha256": []})

    def test_output_cap_fails_without_a_success_contract(self):
        root = self.temp()
        with patch.dict(bridge.LIMITS, {"max_output_bytes_per_document": 5}):
            with self.assertRaisesRegex(ValueError, "output_size_cap"):
                bridge.write_stream(root / "partial.gz", [{"synthetic": "only"}], [0])

    def semantic_fixture(self):
        root = self.temp()
        base = "artifacts/highhit-pdf-glyph-corpus-20261107/synthetic"
        old = "artifacts/highhit-pdf-glyph-20261107/synthetic"

        def put(name, value, raw=False):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value if raw else json.dumps(value).encode())
            return name

        legacy_image = put(old + "/contact.bin", b"synthetic image identity only", True)
        image_sha = bridge.sha(root / legacy_image)
        legacy_records = []
        legacy_cells = []
        first = []
        second = []
        for n in range(1, 16):
            value = payload(600 + n)
            sig = bridge.signature(value)
            legacy_records.append(
                {"signature": sig, "font_sha256": f"{n:064x}", **value}
            )
            legacy_cells.append({"cell": n, "signature": sig})
            first.append({"cell": n, "signature": sig, "value": n})
            second.append(
                {"cell": n, "read_number": n, "ambiguous": False, "confidence": "clear"}
            )
        legacy = {
            "outline_path": put(
                old + "/outline.json",
                {
                    "input_pdf_sha256": "c932eda63ab5dc32cd2edf642658505c1e0e35050fd6d248607dad53bf86b1ef",
                    "records": legacy_records,
                    "contact_sheet_order": legacy_cells,
                },
            ),
            "parent_read_path": put(
                old + "/parent.json",
                {
                    "contact_sheet_sha256": image_sha,
                    "glyph_semantics": first,
                    "values_by_cell": list(range(1, 16)),
                },
            ),
            "independent_read_path": put(
                old + "/independent.json",
                {
                    "image_sha256": image_sha,
                    "parent_number_reading_received_before_this_record": False,
                    "cells": second,
                },
            ),
            "contact_png_path": legacy_image,
        }
        contact_protocol = put(base + "/contact-protocol.json", {"stage": "contact"})
        meaning_protocol = put(base + "/meaning-protocol.json", {"stage": "meaning"})
        cpsha = bridge.sha(root / contact_protocol)
        mpsha = bridge.sha(root / meaning_protocol)
        runroot = base + "/contact"
        sheets = []
        for n in range(1, 10):
            name = f"sheet{n}.bin"
            put(runroot + "/" + name, f"synthetic anonymous image{n}".encode(), True)
            sheets.append(
                {
                    "path": name,
                    "sha256": bridge.sha(root / runroot / name),
                    "dimensions": [900, 570],
                    "cells": 15,
                }
            )
        summary_path = put(
            base + "/summary.json", {"protocol_sha256": cpsha, "sheets": sheets}
        )
        summary_sha = bridge.sha(root / summary_path)
        parents = []
        independent = []
        bindings = []
        cells = []
        comp_rows = []
        diffs = []
        counts = {
            "non_numeric": 112,
            "unresolved": 2,
            "enclosed_integer": 19,
            "plain_integer": 2,
        }
        for n in range(1, 136):
            cell = f"cell{n:03d}"
            sheet = (n - 1) // 15
            shape = payload(1000 + n)
            sig = bridge.signature(shape)
            kind = (
                ("plain_integer" if n <= 2 else "enclosed_integer")
                if n <= 21
                else "non_numeric"
            )
            value = n - 1 if n <= 21 else None
            first = {
                "cell_id": cell,
                "sheet": sheet + 1,
                "image_sha256": sheets[sheet]["sha256"],
                "visible_reading": "synthetic spelling parent",
                "numeric_value": value,
                "kind": kind,
                "confidence": "clear",
                "ambiguous": False,
            }
            second = {k: v for k, v in first.items() if k != "sheet"}
            second.update(
                image_path=runroot + "/" + sheets[sheet]["path"],
                visible_reading="different visible string allowed",
            )
            if n >= 134:
                second["confidence"] = "uncertain"
                diffs.append(
                    {
                        "cell_id": cell,
                        "differences": {"confidence": ["clear", "uncertain"]},
                    }
                )
            agree = n < 134
            numeric = n <= 21
            outputkind = kind if agree else "unresolved"
            status = (
                "NUMERIC_MEANING_CANDIDATE"
                if numeric
                else "NON_NUMERIC"
                if agree
                else "HELD"
            )
            comp_rows.append(
                {
                    "cell_id": cell,
                    "classification_agreement": agree,
                    "numeric_value": value,
                    "kind": outputkind,
                    "numeric_candidate": numeric,
                }
            )
            bindings.append(
                {
                    "cell_id": cell,
                    "signature": sig,
                    "status": status,
                    "numeric_value": value,
                    "kind": outputkind,
                    "exact_payload": shape,
                }
            )
            cells.append({"cell_id": cell, "signature": sig})
            parents.append(first)
            independent.append(second)
        parent_path = put(
            base + "/parent.json",
            {
                "reader": "synthetic-parent",
                "status": "SYNTHETIC",
                "scope": "synthetic only",
                "protocol_sha256": cpsha,
                "summary_sha256": summary_sha,
                "records": parents,
            },
        )
        indep = {
            "status": "SYNTHETIC",
            "recorded_at_utc": "2020-01-01T00:00:00+00:00",
            "reader": "synthetic-independent",
            "protocol_sha256": cpsha,
            "summary_path": summary_path,
            "summary_sha256": summary_sha,
            "reference_scope": "synthetic",
            "all_nine_images_visually_read": True,
            "parent_or_metrics_reading_values_received_before_record": False,
            "cells_provenance_font_scopes_raw_payload_old_anchors_teacher_payout_roi_not_consulted": True,
            "caption_used_only_for_cell_identity": True,
            "numeric_range_correction_applied": False,
            "reading_is_visual_contact_only_not_original_pdf_or_code_role_certificate": True,
            "first_record_immutable": True,
            "count": 135,
            "cells": independent,
        }
        indep_path = put(base + "/independent.json", indep)
        comparison = put(
            base + "/comparison.json",
            {
                "status": "SYNTHETIC",
                "parent_sha256": bridge.sha(root / parent_path),
                "independent_sha256": bridge.sha(root / indep_path),
                "records": 135,
                "agreement_fields": list(bridge.FOUR),
                "differences": diffs,
                "counts": counts,
                "numeric_candidates": 21,
                "unicode_transcription_equality_certified": False,
                "raw_code_bridge": False,
                "payout_labels_released": 0,
                "rows": comp_rows,
                "can_adopt": False,
            },
        )
        candidate_path = put(
            base + "/candidates.json",
            {
                "status": "EXACT_PAYLOAD_CANDIDATES_ONLY",
                "records": bindings,
                "counts": {
                    "NUMERIC_MEANING_CANDIDATE": 21,
                    "NON_NUMERIC": 112,
                    "HELD": 2,
                },
                "protocol_sha256": mpsha,
                "font_code_bridge": False,
                "payout_support": False,
                "teacher_labels_released": 0,
                "ML_fits": 0,
                "ROI_scores": 0,
                "can_adopt": False,
            },
        )
        semantics = {
            "meaning_candidates_path": candidate_path,
            "parent_read_path": parent_path,
            "independent_read_path": indep_path,
            "comparison_path": comparison,
            "contact_summary_path": summary_path,
            "contact_protocol_path": contact_protocol,
            "meaning_bindings_protocol_path": meaning_protocol,
            "cells_path": put(base + "/cells.json", cells),
            "contact_run_root": runroot,
        }
        return root, {"legacy": legacy, "semantics": semantics}

    def test_complete_synthetic_semantics_recompute_two_reads_and_distinct_protocols(
        self,
    ):
        root, protocol = self.semantic_fixture()
        with patch.object(bridge, "ROOT", root):
            meanings, counts = bridge.load_semantics(protocol)
        self.assertEqual(len(meanings), 150)
        self.assertEqual(counts["new_numeric"], 21)
        self.assertEqual(
            sum(r["status"] == "NUMERIC_MEANING_CANDIDATE" for r in meanings.values()),
            36,
        )
        candidate = root / protocol["semantics"]["meaning_candidates_path"]
        obj = json.loads(candidate.read_text())
        obj["protocol_sha256"] = bridge.sha(
            root / protocol["semantics"]["contact_protocol_path"]
        )
        candidate.write_text(json.dumps(obj))
        with (
            patch.object(bridge, "ROOT", root),
            self.assertRaisesRegex(ValueError, "contact_read_binding"),
        ):
            bridge.load_semantics(protocol)

    def test_cannot_upgrade_held_or_change_payload_without_global_failure(self):
        root, protocol = self.semantic_fixture()
        path = root / protocol["semantics"]["meaning_candidates_path"]
        data = json.loads(path.read_text())
        data["records"][-1]["numeric_value"] = 7
        data["records"][-1]["status"] = "NUMERIC_MEANING_CANDIDATE"
        path.write_text(json.dumps(data))
        with patch.object(bridge, "ROOT", root), self.assertRaisesRegex(ValueError, "meaning_binding_disagrees"):
            bridge.load_semantics(protocol)

    def test_failed_verification_precedes_meaning_or_stream_read(self):
        root = self.temp()
        path = root / "protocol.json"
        path.write_text("{}")
        with (
            patch.object(
                bridge, "verify", side_effect=ValueError("frozen_input_changed")
            ),
            patch.object(bridge, "load_semantics") as meanings,
            patch.object(bridge, "process_document") as process,
        ):
            with self.assertRaisesRegex(ValueError, "frozen_input_changed"):
                bridge.run(path, root / "out")
        meanings.assert_not_called()
        process.assert_not_called()
        self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
