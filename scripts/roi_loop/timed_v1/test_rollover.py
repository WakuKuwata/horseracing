"""rollover.py の部品のテスト(実データは使わない)。  training/.venv/bin/python -m pytest scripts/roi_loop/timed_v1/test_rollover.py -q"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollover as RO  # noqa: E402


def test_same_nan_positions_and_values():
    assert RO.same(np.array([1.0, np.nan]), np.array([1.0, np.nan]))
    assert not RO.same(np.array([1.0, np.nan]), np.array([np.nan, 1.0]))
    assert not RO.same(np.array([1.0, 2.0]), np.array([1.0, 2.0 + 1e-15]))
    assert not RO.same(np.array([1.0]), np.array([1.0, 1.0]))
    assert RO.same(np.array(["a", None], dtype=object), np.array(["a", None], dtype=object))
    assert not RO.same(np.array(["a", None], dtype=object), np.array(["a", "b"], dtype=object))


def test_context_managers_restore_constants():
    before = (RO.O.OUT, RO.R.LAST, list(RO.R.W), RO.r6.F.TABLE, RO.r6.F.OUT_NW, RO.r6.END)
    with RO.table_at(Path("/x"), 2030), RO.frames_at(Path("/t"), Path("/f"), "2030-12-31"):
        assert (RO.O.OUT, RO.R.LAST, RO.R.W) == (Path("/x"), 2030, [])
        assert (RO.r6.F.TABLE, RO.r6.F.OUT_NW, RO.r6.END) == (Path("/t"), Path("/f"), "2030-12-31")
    assert (RO.O.OUT, RO.R.LAST, list(RO.R.W), RO.r6.F.TABLE, RO.r6.F.OUT_NW, RO.r6.END) == before


def test_context_restores_on_error():
    before = (RO.r6.F.TABLE, RO.r6.END)
    with pytest.raises(RuntimeError), RO.frames_at(Path("/t"), Path("/f"), "2030-12-31"):
        raise RuntimeError
    assert (RO.r6.F.TABLE, RO.r6.END) == before


def test_limited_years_by_path():
    assert RO.require_years
    assert Path(RO.Y.__file__).parent.name == "limited"
    assert RO.Ctx(2027, RO.ROOT).table.name == "table-2026"


def test_main_refuses_2026_and_bad_command(tmp_path):
    with pytest.raises(SystemExit, match="YEAR_FROM_2027"):
        RO.main(["check", "2026", "--root", str(tmp_path)])
    with pytest.raises(SystemExit):
        RO.main(["nope", "2027", "--root", str(tmp_path)])


def test_sha_frame_order_sensitive():
    a = pd.DataFrame({"x": [1, 2]})
    assert RO.sha_frame(a) == RO.sha_frame(a.copy())
    assert RO.sha_frame(a) != RO.sha_frame(a.iloc[::-1])
