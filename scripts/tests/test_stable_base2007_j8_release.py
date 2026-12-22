import hashlib

import pytest

from scripts.stable_base2007 import j6_release as j6
from scripts.stable_base2007 import j8_release as j8
from scripts.stable_base2007 import j8_wiring_edits as edits
from scripts.stable_base2007 import x28_release
from scripts.stable_rollover221 import j3_release as j3


def _sources():
    if j8.tree() not in ("base", "j5", "j6"):
        pytest.skip("the tree is already patched")
    return j8.sources()


def test_patch_base_is_the_j6_after_list_and_after_matches_the_sources():
    assert j8.BASE_SHAS == j6.AFTER_SHAS
    text = _sources()
    assert {n: hashlib.sha256(text[n].encode()).hexdigest() for n in j8.NAMES} == j3._shas(j8.AFTER_SHAS)
    for name in j8.NAMES:
        compile(text[name], name, "exec")


def test_edits_refuse_a_missing_anchor():
    with pytest.raises(ValueError, match="J8_EDIT_ANCHOR"):
        edits.apply_edits("nothing here", edits.SERVING)


def test_the_model_name_is_the_release_s_own():
    text = _sources()[j3.SERVING_FILE]
    assert f'FLAT_SK_STAGE_2027H1_MODEL = "{x28_release.MODEL}"\n' in text
    assert f'"{j8.PARENT_FIELD}", now=now,' in text


def test_x28_is_used_only_on_a_day_x27_is_used_and_is_chosen_before_it():
    text = _sources()[j3.SERVING_FILE]
    assert "    use_sk_stage_2027h1 = use_sk_stage_2027h1 and use_sk_2027h1\n" in text
    block = text[text.index("    if use_sk_stage_2027h1:\n"):]
    block = block[: block.index("    if use_identity:\n")]
    assert 'sk_stage_2027h1["flat_sk_2027h1_release_sha"] == sk_2027h1["release_sha"]' in block
    assert "STABLE_FLAT_SK_STAGE_2027H1_PARENT_RELEASE_CHANGED" in block
    assert text.index("return sk_stage_2027h1\n") < text.index("return sk_2027h1\n")
    # the stop goes back to X27: X27's own records are read exactly as before
    assert text.count("sk_2027h1, use_sk_2027h1 = flat_sk_2027h1_in_use(root, day, now=now)\n") == 1


def test_generation_runs_the_j6_path_first_and_x28_on_top():
    text = _sources()[j3.FORECAST_FILE]
    start = text.index('selected["model_version"] == serving.FLAT_SK_STAGE_2027H1_MODEL')
    end = text.index("serving.FLAT_HALFYEAR_2027H1_MODEL, serving.FLAT_EXTENDED_2027H1_MODEL, serving.FLAT_SK_2027H1_MODEL")
    assert start < end
    branch = text[start:end]
    for needed in ("x28_release.publish_through(", "selected_override=sk_parent",
                   'selected["flat_sk_2027h1_release_sha"] == sk_parent["release_sha"]',
                   "folder=serving.flat_sk_stage_2027h1_release_path(ROOT).parent",
                   "parent_folder=serving.flat_sk_2027h1_release_path(ROOT).parent"):
        assert needed in branch
    assert j6.sources()[j3.FORECAST_FILE] == text[:text.index("    if selected and selected[\"model_version\"] == serving.FLAT_SK_STAGE")] + text[text.index("    if selected and selected[\"model_version\"] in (\n        serving.FLAT_HALFYEAR_2027H1_MODEL"):]


def test_the_runtime_pins_add_the_two_x28_modules():
    assert set(j8.RUNTIME_PINS) - set(j6.RUNTIME_PINS) == {j8.HERE / "x28_release.py", j8.HERE / "second_stage.py"}
    assert {str(j8.ROOT / p) for p in x28_release.CODE} == {str(p) for p in set(j8.RUNTIME_PINS) - set(j6.RUNTIME_PINS)}
