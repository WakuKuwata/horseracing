import json

import pytest

from scripts import validation_ledger as vl
from scripts.stable_base2007 import build, develop_recipe, stage1_recipe
from scripts.tests.test_stable_base2007_develop import _probs, _rows

BUNDLE = ("split=winner_first_trees240_bag5+bag5_trees240", "bag5_trees240", "sub_trees240")


def _protocol(tmp_path, texts=BUNDLE, reservation="stable-flat-2016-2018"):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    (rows_dir / "receipt.json").write_text(json.dumps({"receipt_sha": "r" * 64}))
    path = tmp_path / "protocol.json"
    stage1_recipe.draft(reservation, list(texts), path, rows_dir=rows_dir)
    return path


def test_parse_reads_one_recipe_or_a_split():
    assert stage1_recipe.parse("trees240") == {"name": "trees240", "win": "trees240", "place": "trees240"}
    assert stage1_recipe.parse("split=a+b") == {"name": "split-a-b", "win": "a", "place": "b"}
    with pytest.raises(build.BuildError, match="BAD_SPLIT"):
        stage1_recipe.parse("split=a+a")


def test_draft_fixes_window_b_anchors_bonferroni_and_definitions(tmp_path):
    protocol = json.loads(_protocol(tmp_path).read_text())
    assert protocol["frozen"] is False and protocol["comparisons"] == 3
    assert protocol["anchors"] == ["2016-01-01", "2016-07-01", "2017-01-01", "2017-07-01", "2018-01-01", "2018-07-01"]
    assert protocol["interval"]["two_sided_level"] == pytest.approx(1 - 0.05 / 3)
    split = protocol["candidates"][0]
    assert split["win"] == "winner_first_trees240_bag5" and split["place"] == "bag5_trees240"
    assert set(split["variants"]) == {"winner_first_trees240_bag5", "bag5_trees240"}
    assert protocol["base"]["definition"] == {}


def test_draft_refuses_unknown_variant_and_more_than_four(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(build.BuildError, match="UNKNOWN_VARIANT"):
        _protocol(tmp_path / "a", ("no_such_recipe",))
    with pytest.raises(build.BuildError, match="BUNDLE"):
        _protocol(tmp_path / "b", ("trees160", "trees240", "trees320", "bag5", "bag5_trees240"))


def test_freeze_seals_and_detects_a_changed_recipe(tmp_path, monkeypatch):
    path = _protocol(tmp_path)
    sha = stage1_recipe.freeze(path)
    protocol = json.loads(path.read_text())
    assert protocol["protocol_sha"] == sha
    stage1_recipe.check(protocol)
    with pytest.raises(build.BuildError, match="NOT_A_DRAFT"):
        stage1_recipe.freeze(path)
    monkeypatch.setitem(develop_recipe.VARIANTS, "bag5_trees240", {"recipe": {"trees": 250}})
    with pytest.raises(build.BuildError, match="CANDIDATE_CHANGED"):
        stage1_recipe.check(protocol)


def test_run_refuses_unfrozen_and_a_used_window(tmp_path):
    path = _protocol(tmp_path)
    with pytest.raises(build.BuildError, match="NOT_FROZEN"):
        stage1_recipe.run(path, tmp_path / "out")
    stage1_recipe.freeze(path)
    protocol = json.loads(path.read_text())
    ledger = tmp_path / "ledger.json"
    state = vl.read()
    state["entries"] = [e for e in state["entries"] if not e["id"].startswith(("stage1-", "stage2-"))]
    vl.write(state, ledger)
    for entry in stage1_recipe._entries(protocol, "2026-12-20"):
        vl.register({**entry, "source": "x"}, ledger)
    with pytest.raises(build.BuildError, match="ALREADY_USED"):
        stage1_recipe.run(path, tmp_path / "out", ledger=ledger)


def test_combine_takes_win_from_one_and_counts_crossings():
    rows = _rows(days=4)
    place = _probs(rows)
    win = place.assign(win_probability=place.top2_probability.to_numpy() * 0.5)
    combined, crossed, total = stage1_recipe._combine({"h": (win, {})}, {"h": (place, {})})
    assert crossed == 0 and total == len(place)
    assert (combined["h"].win_probability.to_numpy() == win.win_probability.to_numpy()).all()
    assert (combined["h"].top3_probability.to_numpy() == place.top3_probability.to_numpy()).all()
    over = place.assign(win_probability=place.top2_probability.to_numpy() + 0.01)
    assert stage1_recipe._combine({"h": (over, {})}, {"h": (place, {})})[1] == len(place)
