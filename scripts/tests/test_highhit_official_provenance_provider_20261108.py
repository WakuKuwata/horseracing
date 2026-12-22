"""Fake AST/DSN only. Never calls a real conninfo parser or driver."""

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/highhit_pdf_official_provenance_readonly_20261108/launch.py"
SPEC = importlib.util.spec_from_file_location("official_provider_under_test", SOURCE)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def fake_source(call):
    return (("\n" * 130) + call + "\n").encode()


def fields():
    return dict(host="localhost", port="15432", user="mock:@ name",
                dbname="mock/database?", password="mock @:/?#%'")


class ProviderGuards(unittest.TestCase):
    def test_only_fixed_AST_positional_literal_is_selected(self):
        raw = fake_source('psycopg.connect("fake-only", options="ignored")')
        self.assertEqual(M.select_literal(raw, hashlib.sha256(raw).hexdigest()), "fake-only")
        for text in ('other.connect("fake", options="ignored")',
                     'psycopg.connect(variable, options="ignored")',
                     'psycopg.connect("fake", "extra", options="ignored")',
                     'psycopg.connect("fake")'):
            bad = fake_source(text)
            with self.assertRaises(M.Stop):
                M.select_literal(bad, hashlib.sha256(bad).hexdigest())
        with self.assertRaises(M.Stop):
            M.select_literal(raw, "0" * 64)

    def test_fake_DSN_roundtrip_escapes_all_five_fields(self):
        original = fields()
        url = M.encoded_child_url("fake-only", lambda _value: original)
        self.assertEqual(M.url_fields(url), original)
        self.assertNotIn(original["password"], url)
        ipv6 = dict(original, host="::1", sslmode="require")
        url = M.encoded_child_url("fake-only", lambda _value: ipv6)
        self.assertEqual(M.url_fields(url), original | {"host": "::1"})

    def test_missing_ambiguous_or_extra_connection_options_fail(self):
        cases = []
        for key in M.FIELDS:
            incomplete = fields()
            incomplete.pop(key)
            cases.append(incomplete)
        cases += [dict(fields(), host="one,two"), dict(fields(), port="5432,5433"),
                  dict(fields(), service="mock"), dict(fields(), hostaddr="127.0.0.1"),
                  dict(fields(), options="unsafe"), dict(fields(), sslmode="unknown")]
        for item in cases:
            with self.assertRaises(M.Stop):
                M.encoded_child_url("fake-only", lambda _value: item)

    def test_child_environment_copy_has_no_parent_mutation(self):
        parent = {"PATH": "/mock"}
        child = M.child_environment(parent, "fake-child-value")
        self.assertEqual(parent, {"PATH": "/mock"})
        self.assertEqual(child["DATABASE_URL"], "fake-child-value")
        for parent in ({"DATABASE_URL": "fake"}, {"PGHOST": "fake"}):
            with self.assertRaises(M.Stop):
                M.child_environment(parent, "fake-child-value")

    def test_output_and_errors_never_persist_free_text(self):
        clean = dict(status="PRESENCE_DIAGNOSTIC_ONLY_NOT_AUTHENTICATED_SETTLEMENT",
                     target_races=2995, provenance_present=1, unique_jobs=1, jobs_present=1)
        self.assertEqual(M.clean_child_result(0, json.dumps(clean).encode(), b""), clean)
        for code, stdout, stderr in ((1, b"fake-secret", b""),
                                     (0, json.dumps(clean).encode(), b"fake-secret"),
                                     (0, b'{"fake-secret":1}', b"")):
            with self.assertRaises(M.Stop):
                M.clean_child_result(code, stdout, stderr)

        class SensitiveError(Exception):
            def __str__(self):
                raise AssertionError("must not stringify")

        result = M.safe_failure("mock_phase", SensitiveError("fake-secret"))
        self.assertNotIn("fake-secret", json.dumps(result))
        self.assertEqual(result["code"], "non_guard_exception")


if __name__ == "__main__":
    unittest.main()
