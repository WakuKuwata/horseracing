"""Six mocked guard cases; no environment getter or driver is invoked."""

import datetime as dt
import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "roi_explore/highhit_pdf_official_provenance_readonly_20261108/run.py"
SPEC = importlib.util.spec_from_file_location("provenance_presence_under_test", SOURCE)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
NOW = dt.datetime(2026, 11, 8, tzinfo=dt.timezone.utc)
JOB = "00000000-0000-0000-0000-000000000001"


def race(rid="202501010101", job=None):
    return dict(race_id=rid, present=True, source="netkeiba", official_at=None,
                observed_at=NOW, ingestion_job_id=job, created_at=NOW,
                updated_at=NOW, ro="on", isolation="repeatable read",
                timeout="5s", snapshot_at=NOW)


class Cursor:
    def __init__(self, rows):
        self.rows = rows
        self.closed = False

    def fetchmany(self, count):
        return self.rows[:count]

    def close(self):
        self.closed = True


class Connection:
    def __init__(self, races, jobs=None, fail_q1=False, fail_q2=False,
                 fail_rollback=False, fail_close=False):
        self.races, self.jobs = races, jobs or []
        self.fail_q1, self.closed = fail_q1, False
        self.fail_q2, self.fail_rollback, self.fail_close = fail_q2, fail_rollback, fail_close
        self.commands = []
        self.cursors = []

    def execute(self, sql, params=None):
        kind = "q1" if sql == M.Q1 else "q2" if sql == M.Q2 else "begin" if sql == M.BEGIN else "rollback"
        self.commands.append(kind)
        if kind == "q1" and self.fail_q1:
            raise ValueError("mock sensitive driver detail must not be rendered")
        if kind == "q2" and self.fail_q2:
            raise ValueError("mock sensitive driver detail must not be rendered")
        if kind == "rollback" and self.fail_rollback:
            raise ValueError("mock sensitive rollback detail must not be rendered")
        cursor = Cursor(self.races if kind == "q1" else self.jobs if kind == "q2" else [])
        self.cursors.append(cursor)
        return cursor

    def close(self):
        if self.fail_close:
            raise ValueError("mock sensitive close detail must not be rendered")
        self.closed = True


class Guards(unittest.TestCase):
    def test_normal_missing_job_one_select_and_explicit_cleanup(self):
        connection = Connection([race()])
        rows, jobs, cleanup = M.collect(connection, ["202501010101"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(jobs, [])
        self.assertEqual(connection.commands, ["begin", "q1", "rollback"])
        self.assertEqual(cleanup, {"rollback": True, "closed": True})
        self.assertTrue(all(c.closed for c in connection.cursors))
        job = dict(job_id=JOB, present=True, source="netkeiba", status="completed",
                   job_type_present=True, started_at=NOW, completed_at=NOW,
                   created_at=NOW, updated_at=NOW, summary_type="object", summary_bytes=10,
                   key_metadata=[dict(key=k, present=False, type=None, hash=None, complete=None) for k in M.KEYS])
        connection = Connection([race(job=JOB)], [job])
        rows, jobs, cleanup = M.collect(connection, ["202501010101"])
        self.assertEqual(connection.commands, ["begin", "q1", "q2", "rollback"])
        self.assertEqual(len(jobs), 1)
        self.assertTrue(cleanup["closed"])

    def test_sentinel_duplicate_and_wrong_ID_fail(self):
        for rows in ([race(), race()], [race("202501010102")]):
            connection = Connection(rows)
            with self.assertRaises(M.Stop):
                M.collect(connection, ["202501010101"])
            self.assertEqual(connection.commands[-1], "rollback")
            self.assertTrue(connection.closed)
        with self.assertRaises(M.Stop):
            M.closure([{"k": "a"}, {"k": "a"}], ["a", "b"], "k")

    def test_bad_transaction_prevents_second_select(self):
        for key, value in (("ro", "off"), ("isolation", "read committed"), ("timeout", "0")):
            row = race(job=JOB)
            row[key] = value
            connection = Connection([row])
            with self.assertRaises(M.Stop):
                M.collect(connection, [row["race_id"]])
            self.assertNotIn("q2", connection.commands)
            self.assertTrue(connection.closed)

    def test_job_closure_and_summary_reject_unclassified_values(self):
        connection = Connection([race(job=JOB)], jobs=[])
        with self.assertRaises(M.Stop):
            M.collect(connection, ["202501010101"])
        metadata = [dict(key=k, present=False, type=None, hash=None, complete=None) for k in M.KEYS]
        self.assertEqual(len(M.clean_key_metadata(metadata)), 10)
        metadata[0]["hash"] = "not-a-hash"
        with self.assertRaises(M.Stop):
            M.clean_key_metadata(metadata)

    def test_driver_failure_still_rolls_back_and_closes(self):
        connection = Connection([], fail_q1=True)
        with self.assertRaises(ValueError):
            M.collect(connection, ["202501010101"])
        self.assertEqual(connection.commands, ["begin", "q1", "rollback"])
        self.assertTrue(connection.closed)

    def test_connection_options_forced_and_unsafe_options_rejected(self):
        kwargs = M.connection_kwargs("postgresql://mock:mock@localhost:15432/mock")
        self.assertTrue(kwargs["autocommit"])
        self.assertEqual(kwargs["connect_timeout"], 5)
        self.assertEqual(kwargs["options"], M.OPTIONS)
        self.assertEqual(kwargs["passfile"], M.os.devnull)
        for value in ("", "postgresql://mock@localhost/mock", "postgresql://mock@localhost:15432/mock?options=unsafe"):
            with self.assertRaises(M.Stop):
                M.connection_kwargs(value)

        class MockEnvironment:
            calls = 0

            def getenv(self, _name):
                self.calls += 1
                return "postgresql://mock:mock@localhost:15432/mock"

        environment = MockEnvironment()
        helper = SOURCE.parents[3] / "db/src/horseracing_db/session.py"
        getter = M.connection_getter(helper, environment, M.file_sha(helper))
        self.assertEqual(environment.calls, 0)
        M.connection_kwargs(getter())
        self.assertEqual(environment.calls, 1)

    def test_fixed_diagnostics_survive_query_and_cleanup_failures(self):
        cases = (
            (dict(fail_q1=True), "q1", None, True, True),
            (dict(fail_q2=True), "q2", 1, True, True),
            (dict(fail_q1=True, fail_rollback=True), "q1", None, False, True),
            (dict(fail_q1=True, fail_close=True), "q1", None, True, False),
            (dict(fail_q2=True, fail_rollback=True, fail_close=True), "q2", 1, False, False),
            (dict(fail_rollback=True), None, 1, False, True),
            (dict(fail_close=True), None, 1, True, False),
        )
        for flags, primary_phase, returned, rollback, closed in cases:
            connection = Connection([race(job=JOB if flags.get("fail_q2") else None)], **flags)
            diagnostics = M.new_diagnostics()
            with self.assertRaises((ValueError, M.Stop)):
                M.collect(connection, ["202501010101"], diagnostics)
            self.assertEqual(diagnostics["primary_failure_phase"], primary_phase)
            self.assertEqual(diagnostics["q1_returned"], returned)
            self.assertTrue(diagnostics["rollback_attempted"])
            self.assertEqual(diagnostics["rollback_succeeded"], rollback)
            self.assertTrue(diagnostics["connection_close_attempted"])
            self.assertEqual(diagnostics["connection_close_succeeded"], closed)
            self.assertEqual(diagnostics["q1_cursor_close_succeeded"], returned is not None)
            self.assertEqual(diagnostics["q2_attempted"], bool(flags.get("fail_q2")))
            if flags.get("fail_rollback") or flags.get("fail_close"):
                self.assertTrue(diagnostics["cleanup_failures"])


if __name__ == "__main__":
    unittest.main()
