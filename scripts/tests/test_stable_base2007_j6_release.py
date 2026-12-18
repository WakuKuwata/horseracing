import hashlib

import pytest

from scripts.stable_base2007 import j6_release as j6
from scripts.stable_base2007 import j6_wiring_edits as edits
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import j5_release as j5


def test_patch_base_is_the_j5_after_list_and_after_matches_the_sources():
    assert j6.BASE_SHAS == j5.AFTER_SHAS
    if j6.tree() not in ("base", "j5"):
        pytest.skip("the tree is already patched")
    text = j6.sources()
    assert {n: hashlib.sha256(text[n].encode()).hexdigest() for n in j6.NAMES} == j3._shas(j6.AFTER_SHAS)
    for name in j6.NAMES:
        compile(text[name], name, "exec")


def test_edits_refuse_a_missing_anchor():
    with pytest.raises(ValueError, match="J6_EDIT_ANCHOR"):
        edits.apply_edits("nothing here", edits.SERVING)


def test_x27_routing_refuses_overlap_with_x26_and_h25():
    text = j6.sources()[j3.SERVING_FILE]
    block = text[text.index("    if use_sk_2027h1:\n"):]
    block = block[: block.index("    if use_identity:\n")]
    assert "not (use_halfyear_2027h1 or use_extended_2027h1)" in block
    assert "STABLE_FLAT_SK_2027H1_PARENT_RELEASE_CHANGED" in block


def test_generation_passes_the_form_sources_to_x27():
    text = j6.sources()[j3.FORECAST_FILE]
    branch = text[text.index('annual["model"] == serving.FLAT_SK_2027H1_MODEL'):]
    branch = branch[: branch.index("elif")]
    for needed in ('kyi_member=members.get("KYI")', "_recent(day - dt.timedelta(days=ability.LAG), cutoff)",
                   "member.day > HISTORY_END", "parent=serving.turf_clock_profile_activation(ROOT, now=now)"):
        assert needed in branch
