import datetime as dt
import json

import pytest

from scripts import validation_ledger as vl
from scripts.stable_obstacle2007 import confirm


def _ledger(tmp_path):
    """The ledger as it was before the 2011-2012 reservation and its confirmation (2026-12-19)."""
    path = tmp_path / "ledger.json"
    state = vl.read()
    state["reservations"] = [r for r in state["reservations"]
                             if r["id"] not in ("stable-obstacle-2011-2012", "stable-obstacle-2007-2010")]
    state["entries"] = [e for e in state["entries"]
                        if not e["id"].startswith(("confirm-stable-obstacle-", "stage2-obstacle-"))]
    vl.write(state, path)
    return path


def _rows(tmp_path):
    rows = tmp_path / "rows"
    rows.mkdir()
    (rows / "receipt.json").write_text(json.dumps({"receipt_sha": "r" * 64}))
    return rows


def test_reserve_takes_only_a_never_scored_obstacle_period(tmp_path):
    ledger = _ledger(tmp_path)
    with pytest.raises(ValueError, match="PERIOD_USED"):
        confirm.reserve("2019-01-01", "2021-01-01", "test", ledger=ledger)
    with pytest.raises(ValueError, match="PERIOD_USED"):  # overlaps the 2013-2014 reservation
        confirm.reserve("2012-01-01", "2014-01-01", "test", ledger=ledger)
    rid = confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)
    assert rid == "stable-obstacle-2011-2012"
    with pytest.raises(ValueError, match="EXISTS"):
        confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)


def test_draft_joins_contiguous_reservations_into_one_window(tmp_path):
    ledger = _ledger(tmp_path)
    confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)
    out = tmp_path / "p.json"
    draft = confirm.draft("k", ["stable-obstacle-2013-2014", "stable-obstacle-2011-2012"], out,
                          rows_dir=_rows(tmp_path), ledger=ledger)
    assert draft["window"]["from"] == "2011-01-01" and draft["window"]["until"] == "2015-01-01"
    assert len(draft["anchors"]) == 8 and draft["anchors"][0] == "2011-01-01" and draft["anchors"][-1] == "2014-07-01"
    assert [c["name"] for c in draft["candidates"]] == ["k"] and draft["comparisons"] == 1
    assert set(draft["materials"]) == {"K"}
    confirm.freeze(out)
    confirm.check(json.loads(out.read_text()))


def test_draft_refuses_a_gap_between_reservations(tmp_path):
    ledger = _ledger(tmp_path)
    confirm.reserve("2009-01-01", "2011-01-01", "test", ledger=ledger)
    with pytest.raises(ValueError, match="NOT_CONTIGUOUS"):
        confirm.draft("k", ["stable-obstacle-2009-2010", "stable-obstacle-2013-2014"], tmp_path / "p.json",
                      rows_dir=_rows(tmp_path), ledger=ledger)


def test_run_registers_a_confirmation_once_and_uses_both_reservations(tmp_path):
    ledger = _ledger(tmp_path)
    confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger, today=dt.date(2026, 12, 19))
    out = tmp_path / "p.json"
    confirm.draft("k", ["stable-obstacle-2011-2012", "stable-obstacle-2013-2014"], out, rows_dir=_rows(tmp_path),
                  ledger=ledger)
    with pytest.raises(ValueError, match="NOT_FROZEN"):
        confirm.run(out, tmp_path / "o", ledger=ledger)
    confirm.freeze(out)
    vl.register(confirm._entry(json.loads(out.read_text()), "2026-12-19", "x"), ledger)
    state = vl.read(ledger)
    for rid in ("stable-obstacle-2011-2012", "stable-obstacle-2013-2014"):
        (item,) = (r for r in state["reservations"] if r["id"] == rid)
        assert len(vl.reservation_uses(state, item)) == 1
    with pytest.raises(ValueError, match="ALREADY_USED"):
        confirm.run(out, tmp_path / "o", ledger=ledger)
