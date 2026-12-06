"""The API calendar contract must stay usable without ML or repository CLI imports."""

import subprocess
import sys


def test_calendar_contract_import_is_stdlib_only():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import horseracing_eval.source_calendar180; "
            "assert not {'numpy','pandas','lightgbm','sqlalchemy','scripts'}.intersection(sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
