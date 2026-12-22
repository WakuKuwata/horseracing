"""179 export issues an explicit read-only transaction before its bounded SELECT."""

from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
import pytest

from horseracing_training.jrdb_feature_cycle179 import datasets


def test_export_scopes_snapshot_and_never_commits_writes(monkeypatch):
    calls = []

    class Connection:
        def execution_options(self, **kw):
            calls.append(("options", kw))
            return self

        @contextmanager
        def begin(self):
            calls.append(("begin", None))
            yield

        def execute(self, stmt, params=None):
            calls.append((str(stmt), params))

        def rollback(self):
            calls.append(("rollback", None))

    class Engine:
        @contextmanager
        def connect(self):
            yield Connection()

    def read_sql(stmt, conn, params):
        calls.append((str(stmt), params))
        return pd.DataFrame({"race_id": ["201905010101"]})

    monkeypatch.setattr(pd, "read_sql", read_sql)
    frame = datasets.export_rows(
        Engine(), since="2019-01-01", through="2019-01-05", race_ids=["201905010101"]
    )
    assert frame.attrs["read_only"] is True
    sql = "\n".join(x[0] for x in calls)
    assert "SET TRANSACTION READ ONLY" in sql
    assert calls[0][1]["isolation_level"] == "REPEATABLE READ"
    params = calls[-1][1]
    assert str(params["since"]) == "2019-01-01"
    assert params["race_ids"] == ["201905010101"]
    assert "entry_status = 'started'" in sql and "race_id IN" in sql
    with pytest.raises(ValueError):
        datasets.export_rows(Engine(), since="2006-01-01", through="2019-01-05")


def test_incomplete_result_never_becomes_a_loser_label():
    rows = pd.DataFrame(
        {
            "race_id": ["201905010101"] * 2 + ["201905010102"] * 2,
            "horse_id": ["A", "B", "C", "D"],
            "horse_number": [1, 2, 1, 2],
            "entry_status": ["started"] * 4,
            "result_status": ["finished", None, "finished", "stopped"],
            "finish_order": [1.0, None, 1.0, 0.0],
        }
    )
    labels, funnel = datasets.classify_population(rows)
    assert labels.loc[labels.race_id == "201905010101", "complete_results"].eq(False).all()
    assert labels.loc[labels.horse_id == "B", "won"].isna().all()
    assert labels.loc[labels.horse_id == "D", "won"].iloc[0] == 0
    assert funnel["incomplete_results"] == 1


@pytest.mark.integration
def test_postgres_export_enforces_readonly_repeatable_transaction(engine):
    from sqlalchemy import event

    observed = []

    def check_transaction(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().lower().startswith("select rh.race_id"):
            cursor.execute("SHOW transaction_read_only")
            observed.append(cursor.fetchone()[0])
            cursor.execute("SHOW transaction_isolation")
            observed.append(cursor.fetchone()[0])

    event.listen(engine, "before_cursor_execute", check_transaction)
    try:
        frame = datasets.export_rows(engine, since="2019-01-01", through="2019-01-05")
        assert frame.empty
        assert observed == ["on", "repeatable read"]
    finally:
        event.remove(engine, "before_cursor_execute", check_transaction)
