import hashlib

import pytest

from scripts.stable_base2007 import j6_release as j6
from scripts.stable_obstacle2007 import j7_release as j7
from scripts.stable_obstacle2007 import j7_wiring_edits as edits
from scripts.stable_obstacle2007 import o10_release, o10_training
from scripts.stable_rollover221 import j3_release as j3


def test_patch_base_is_the_j6_after_list_and_after_matches_the_sources():
    assert j7.BASE_SHAS == j6.AFTER_SHAS
    if j7.tree() not in ("base", "j5", "j6"):
        pytest.skip("the tree is already patched")
    text = j7.sources()
    assert {n: hashlib.sha256(text[n].encode()).hexdigest() for n in j7.NAMES} == j3._shas(j7.AFTER_SHAS)
    for name in j7.NAMES:
        compile(text[name], name, "exec")


def test_edits_refuse_a_missing_anchor():
    with pytest.raises(ValueError, match="J7_EDIT_ANCHOR"):
        edits.apply_edits("nothing here", edits.SERVING)


def test_o10_routing_checks_the_parent_and_refuses_o9_and_v8_on_the_same_day():
    text = j7.sources()[j3.SERVING_FILE]
    assert f'OBSTACLE_K_2027H1_MODEL = "{o10_release.MODEL}"' in text
    block = text[text.index("        if use_k_2027h1:\n"):]
    block = block[: block.index("        if use_2027h1:\n")]
    assert 'k_2027h1["obstacle_collateral_release_sha"] == collateral["release_sha"]' in block
    assert "not use_2027h1" in block and 'halfyear["valid_until"]' in block
    assert "STABLE_OBSTACLE_K_2027H1_GENERATIONS_OVERLAP" in block
    assert 'require(not use_k_2027h1, "STABLE_OBSTACLE_K_2027H1_PARENT_RELEASE_MISSING")' in text


def test_generation_writes_v7_first_and_passes_the_morning_kyi_to_o10():
    text = j7.sources()[j3.FORECAST_FILE]
    head = text[text.index("    if version in (serving.OBSTACLE_HALFYEAR_MODEL"):]
    head = head[: head.index("version_paths = {")]
    assert "serving.OBSTACLE_K_2027H1_MODEL" in head and "selected=previous" in head
    branch = text[text.index("    if version == serving.OBSTACLE_K_2027H1_MODEL:\n"):]
    branch = branch[: branch.index("    elif version == serving.OBSTACLE_HALFYEAR_2027H1_MODEL:\n")]
    assert "o10_release.predict(" in branch and 'kyi_member=members.get("KYI")' in branch
    assert "serving.obstacle_k_2027h1_release_path(ROOT).parent" in branch


def test_o10_uses_the_serving_k_columns_and_only_the_two_kyi_odds_names():
    assert o10_training.K_COLUMNS and len(o10_training.K_COLUMNS) == len(set(o10_training.K_COLUMNS)) == 57
    named_odds = {c for c in o10_training.K_COLUMNS if "odds" in c}
    assert named_odds <= set(o10_release.JRDB_FORECAST_ODDS)
