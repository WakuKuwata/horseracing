import json

import pytest

from scripts.stable_base2007 import stage2_chain as sc


def test_freeze_seals_a_draft_once(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"schema": sc.SCHEMA, "frozen": False, "frozen_on": None, "x": 1}))
    sha = sc.freeze(path)
    sealed = json.loads(path.read_text())
    assert sealed["frozen"] is True and sealed["protocol_sha"] == sha
    with pytest.raises(Exception, match="STAGE2_CHAIN_NOT_A_DRAFT"):
        sc.freeze(path)


def test_code_pins_cover_the_graph_and_the_scorer():
    for needed in ("stage2_chain.py", "stage2.py", "stable_goal_annual_turf_v16.py",
                   "stable_goal_batch100_turf_latest.py", "validation_ledger.py"):
        assert any(p.endswith(needed) for p in sc.CODE)
    assert all((sc.ROOT / p).exists() for p in sc.CODE)
