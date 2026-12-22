"""229 J9 / O11:パッチの土台と中身、段の式、本番の関数で第 2 段の値が出ること(照合 1)。"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.stable_obstacle2007 import j7_release as j7
from scripts.stable_obstacle2007 import j9_release as j9
from scripts.stable_obstacle2007 import j9_wiring_edits as edits
from scripts.stable_obstacle2007 import o11_release, o11_stage
from scripts.stable_rollover221 import j3_release as j3


def test_patch_base_is_the_j7_after_list_and_after_matches_the_sources():
    assert j9.BASE_SHAS == j7.AFTER_SHAS
    if j9.tree() not in ("base", "j5", "j6", "j7"):
        pytest.skip("the tree is already patched")
    text = j9.sources()
    assert {n: hashlib.sha256(text[n].encode()).hexdigest() for n in j9.NAMES} == j3._shas(j9.AFTER_SHAS)
    for name in j9.NAMES:
        compile(text[name], name, "exec")


def test_the_patch_only_adds_to_j7():
    before, after = j7.sources(), j9.sources()
    for name in j9.NAMES:
        removed = [line for line in j9.PATCH.read_text().splitlines()
                   if line.startswith("-") and not line.startswith("---")]
        assert len(after[name]) > len(before[name])
    # the only line J9 takes out is the O10 branch's `if` (it becomes `elif` after the O11 branch)
    assert all("OBSTACLE_" in line for line in removed)


def test_edits_refuse_a_missing_anchor():
    with pytest.raises(ValueError, match="J9_EDIT_ANCHOR"):
        edits.apply_edits("nothing here", edits.SERVING)


def test_o11_is_routed_only_inside_the_o10_branch_with_its_parent_checked():
    text = j9.sources()[j3.SERVING_FILE]
    assert f'OBSTACLE_K_STAGE_2027H1_MODEL = "{o11_release.MODEL}"' in text
    assert "OBSTACLE_K_2027H1_MODEL, OBSTACLE_K_STAGE_2027H1_MODEL}" in text
    block = text[text.index("        if use_k_2027h1:\n"):]
    block = block[: block.index("        if use_2027h1:\n")]
    assert block.index("STABLE_OBSTACLE_K_2027H1_GENERATIONS_OVERLAP") < block.index("if use_k_stage_2027h1:")
    assert 'k_stage_2027h1["obstacle_k_2027h1_release_sha"] == k_2027h1["release_sha"]' in block
    assert "return k_stage_2027h1" in block
    assert text.count("use_k_stage_2027h1") == 2  # set once, read once: nowhere outside the O10 branch
    assert '"obstacle_k_2027h1_release_sha", now=now, track_code=OBSTACLE_TRACK_CODE' in text


def test_generation_writes_o10_first_and_passes_both_folders_to_o11():
    text = j9.sources()[j3.FORECAST_FILE]
    head = text[text.index("    if version == serving.OBSTACLE_K_STAGE_2027H1_MODEL:\n        previous"):]
    head = head[: head.index("    elif version in (serving.OBSTACLE_HALFYEAR_MODEL")]
    assert "serving.obstacle_k_2027h1_activation(ROOT, now=now)" in head
    assert 'active["obstacle_k_2027h1_release_sha"] == previous["release_sha"]' in head
    assert head.index("morning.require(") < head.index("selected=previous") < head.index("version_paths = {")
    branch = text[text.index("    if version == serving.OBSTACLE_K_STAGE_2027H1_MODEL:\n        # 229 J9"):]
    branch = branch[: branch.index("    elif version == serving.OBSTACLE_K_2027H1_MODEL:\n")]
    assert "o11_release.predict(" in branch and 'kyi_member=members.get("KYI")' in branch
    assert "directory=serving.obstacle_k_stage_2027h1_release_path(ROOT).parent" in branch
    assert "parent_directory=serving.obstacle_k_2027h1_release_path(ROOT).parent" in branch


def test_the_runtime_pins_cover_what_o11_loads_and_no_research_module():
    code = (
        "import sys, scripts.stable_obstacle2007.o11_release\n"
        "print('\\n'.join(m.__file__ for n, m in list(sys.modules.items())"
        " if n.startswith(('scripts.stable_obstacle2007', 'scripts.stable_base2007', 'scripts.stable_base1999'))"
        " and getattr(m, '__file__', None)))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=j9.ROOT, capture_output=True, text=True, check=True)
    loaded = {Path(line).resolve() for line in out.stdout.split()}
    assert loaded and loaded <= set(j9.RUNTIME_PINS)
    assert {p.name for p in loaded} >= {"o11_release.py", "o11_stage.py", "o10_release.py", "second_stage.py"}
    assert not any("stable_base1999" in str(p) for p in loaded)
    assert len(j9.RUNTIME_PINS) == len(set(j9.RUNTIME_PINS))


# ---- 段の式 ----

def _toy(seed=0, races=6, size=8):
    rng = np.random.default_rng(seed)
    race = np.repeat([f"r{i}" for i in range(races)], size)
    win = rng.dirichlet(np.ones(size), races).ravel()
    top2 = np.minimum(0.95, win * 1.7 + 0.05)
    top3 = np.minimum(0.97, top2 * 1.3 + 0.02)
    score = {h: rng.normal(0, 0.1, races * size) for h in o11_stage.HEADS}
    score[o11_stage.HEADS[0]] = pd.Series(score[o11_stage.HEADS[0]]).groupby(race).transform(
        lambda s: s - s.mean()).to_numpy()
    return np.stack([win, top2, top3], axis=1), race, score


def test_weight_zero_gives_the_foundation_back_bit_for_bit():
    values, race, score = _toy()
    out, counts = o11_stage.apply(values, race, score, dict.fromkeys(o11_stage.HEADS, 0.0))
    assert np.array_equal(out.view(np.uint64), values.view(np.uint64)) and counts["lifted_runners"] == 0


def test_apply_keeps_the_race_sums_and_the_order():
    values, race, score = _toy(1)
    out, counts = o11_stage.apply(values, race, score)
    sums = pd.DataFrame(out).groupby(race).sum().to_numpy()
    before = pd.DataFrame(values).groupby(race).sum().to_numpy()
    assert not np.allclose(out, values)
    assert np.allclose(sums[:, 0], 1, atol=1e-12)
    assert counts["lifted_runners"] == 0  # the toy has no crossing, so the place sums are what keep_sum left
    assert np.abs(sums[:, 1:] - before[:, 1:]).max() < 1e-9
    assert (out[:, 0] <= out[:, 1]).all() and (out[:, 1] <= out[:, 2]).all()


def test_apply_refuses_values_outside_zero_one():
    values, race, score = _toy()
    values[0, 1] = 1.5
    with pytest.raises(Exception, match="O11_STAGE_APPLY_INPUT"):
        o11_stage.apply(values, race, score)


def test_production_functions_give_the_stage2_values():
    """照合 1:the half-by-half fit with o11_stage on the 2007 material gives foundation-v1 (2019-2020) bit for bit."""
    from scripts.stable_base1999 import obstacle_stage_display as display

    if not (display.FOUNDATION / "receipt.json").exists() or not (o11_release.MATERIAL_FOLDERS[1] / "report.json").exists():
        pytest.skip("needs the stage-2 artifacts")
    result = o11_release.check1()
    assert result["accepted"], result
