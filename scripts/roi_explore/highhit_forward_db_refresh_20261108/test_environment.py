"""Only the new temporary connection-environment boundary, without any connection."""

import importlib.util
import os
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "db_refresh_environment_test_subject", Path(__file__).with_name("run.py")
)
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


@pytest.mark.parametrize("initial", [None, "existing-value", ""])
def test_original_environment_restored_after_success_and_failed_fetch(
    monkeypatch, initial
):
    if initial is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", initial)
    for fail in (False, True):
        try:
            with R.temporary_database_url("temporary-test-value-not-a-connection"):
                assert (
                    os.environ["DATABASE_URL"]
                    == "temporary-test-value-not-a-connection"
                )
                if fail:
                    raise RuntimeError("synthetic-fetch-failure")
        except RuntimeError:
            assert fail
        if initial is None:
            assert "DATABASE_URL" not in os.environ
        else:
            assert os.environ["DATABASE_URL"] == initial
