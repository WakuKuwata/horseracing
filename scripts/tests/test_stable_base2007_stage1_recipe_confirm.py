import datetime as dt
import json

import pytest

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import seal
from scripts.stable_base2007 import build, stage1_recipe, stage1_recipe_confirm

CHOSEN = "split-winner_first_trees400_bag5-bag5_trees400"


def _ledger(tmp_path):
    """The ledger as it was before the 2011-2012 reservation and its confirmation (2026-12-18)."""
    path = tmp_path / "ledger.json"
    state = vl.read()
    state["reservations"] = [r for r in state["reservations"] if r["id"] != "stable-flat-2011-2012"]
    state["entries"] = [e for e in state["entries"] if not e["id"].startswith("confirm-stable-flat-2011-2012-")]
    vl.write(state, path)
    return path


def _stage1(tmp_path):
    rows = tmp_path / "rows"
    rows.mkdir()
    (rows / "receipt.json").write_text(json.dumps({"receipt_sha": "r" * 64}))
    protocol = tmp_path / "stage1.json"
    stage1_recipe.draft("stable-flat-2016-2018", ["split=winner_first_trees400_bag5+bag5_trees400", "bag5_trees400"],
                        protocol, rows_dir=rows)
    sha = stage1_recipe.freeze(protocol)
    report = tmp_path / "report.json"
    report.write_text(json.dumps(seal({"protocol_sha": sha, "stage2_candidate": CHOSEN}, "report_sha")))
    return rows, protocol, report


def test_reserve_takes_only_a_never_scored_period(tmp_path):
    ledger = _ledger(tmp_path)
    rid = stage1_recipe_confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)
    assert rid == "stable-flat-2011-2012"
    with pytest.raises(build.BuildError, match="EXISTS"):
        stage1_recipe_confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)
    with pytest.raises(build.BuildError, match="PERIOD_USED"):
        stage1_recipe_confirm.reserve("2019-01-01", "2021-01-01", "test", ledger=ledger)


def test_draft_confirms_only_the_candidate_stage1_chose(tmp_path):
    ledger = _ledger(tmp_path)
    stage1_recipe_confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)
    rows, protocol, report = _stage1(tmp_path)
    out = tmp_path / "confirm.json"
    draft = stage1_recipe_confirm.draft("stable-flat-2011-2012", protocol, report, out, rows_dir=rows, ledger=ledger)
    assert draft["anchors"] == ["2011-01-01", "2011-07-01", "2012-01-01", "2012-07-01"]
    assert [c["name"] for c in draft["candidates"]] == [CHOSEN] and draft["comparisons"] == 1
    assert draft["interval"]["two_sided_level"] == 0.95 and draft["role"] == "confirmation"
    stage1_recipe_confirm.freeze(out)
    stage1_recipe_confirm.check(json.loads(out.read_text()))


def test_draft_refuses_a_report_from_another_protocol(tmp_path):
    ledger = _ledger(tmp_path)
    stage1_recipe_confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)
    rows, protocol, report = _stage1(tmp_path)
    report.write_text(json.dumps(seal({"protocol_sha": "0" * 64, "stage2_candidate": CHOSEN}, "report_sha")))
    with pytest.raises(build.BuildError, match="PROTOCOL_MISMATCH"):
        stage1_recipe_confirm.draft("stable-flat-2011-2012", protocol, report, tmp_path / "c.json", rows_dir=rows,
                                     ledger=ledger)


def test_run_registers_a_confirmation_once(tmp_path):
    ledger = _ledger(tmp_path)
    stage1_recipe_confirm.reserve("2011-01-01", "2013-01-01", "test", ledger=ledger)
    rows, protocol, report = _stage1(tmp_path)
    out = tmp_path / "confirm.json"
    stage1_recipe_confirm.draft("stable-flat-2011-2012", protocol, report, out, rows_dir=rows, ledger=ledger)
    with pytest.raises(build.BuildError, match="NOT_FROZEN"):
        stage1_recipe_confirm.run(out, tmp_path / "o", ledger=ledger)
    stage1_recipe_confirm.freeze(out)
    frozen = json.loads(out.read_text())
    vl.register(stage1_recipe_confirm._entry(frozen, dt.date.today().isoformat(), "x"), ledger)
    with pytest.raises(build.BuildError, match="ALREADY_USED"):
        stage1_recipe_confirm.run(out, tmp_path / "o", ledger=ledger)
