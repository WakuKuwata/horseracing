"""229 J9 の適用の予行(砂場):J5 → J6 → J7 → J9 を 206 の張り替えの仕組みで当て、逆の順で戻す。
設置・有効化・停止の命令は、一時の置き場(本番の採用記録の写し)で、一式の検査だけを差し替えて確かめる。

砂場の作り方は J8 の予行(`test_stable_base2007_j8_apply`)と同じ。本番の設定と置き場には触らない。
"""

import contextlib
import datetime as dt
from unittest.mock import patch

import pytest
from horseracing_eval import stable_forecast as serving

from scripts.jrdb_morning184 import common as C
from scripts.native_refresh206 import release as X
from scripts.stable_base2007 import j6_release as j6
from scripts.stable_obstacle2007 import j7_release as j7
from scripts.stable_obstacle2007 import j9_release as j9
from scripts.stable_obstacle2007 import o11_release
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import j5_release as j5
from scripts.tests.test_stable_base2007_j8_apply import MEETING, WEEKDAY, pins, sandbox, sha  # noqa: F401

REAL = j9.ROOT


@pytest.fixture
def box(sandbox, monkeypatch):  # noqa: F811
    root, state, as_a_new_process = sandbox
    for module in (j7, j9):
        monkeypatch.setattr(module, "ROOT", root)
    return root, state, as_a_new_process


def through_j7(root):
    j5.apply(root / "out/j5", today=WEEKDAY)
    j6.apply(root / "out/j6", today=WEEKDAY)
    j7.apply(root / "out/j7", today=WEEKDAY)


def test_the_four_patches_go_in_in_order_and_come_out_in_reverse(box):
    root, state, as_a_new_process = box
    base = state()
    j5.apply(root / "out/j5", today=WEEKDAY)
    after_j5 = state()
    j6.apply(root / "out/j6", today=WEEKDAY)
    after_j6 = state()
    j7.apply(root / "out/j7", today=WEEKDAY)
    after_j7 = state()
    assert j9.tree() == "j7"
    result = j9.apply(root / "out/j9", today=WEEKDAY)
    after_j9 = state()

    assert j9.tree() == "j9" and result["kind"] == j9.KIND
    assert {n: sha(root / n) for n in j9.NAMES} == j3._shas(j9.AFTER_SHAS)
    now = pins(root)
    assert all(now[str(root / n)] == sha(root / n) for n in j9.NAMES)
    assert all(now[str(p)] == sha(p) for p in j9.RUNTIME_PINS)
    assert {str(j9.HERE / n) for n in ("o11_release.py", "o11_stage.py", "develop.py", "materials.py")} <= set(now)
    plan = X.check(today=WEEKDAY)
    assert plan["tree"] == "patched" and plan["stale_pins"] == []
    assert after_j9[X.MODEL] == base[X.MODEL]

    as_a_new_process()
    with pytest.raises(C.AutomationNotReady, match="J7_ROLLBACK_AFTER_ACTIVATION|RELEASE206_CHANGED_SINCE_APPLY"):
        j7.rollback(root / "out/j7", today=WEEKDAY)
    assert state() == after_j9

    assert j9.rollback(root / "out/j9", today=WEEKDAY) == {"status": "ROLLED_BACK"}
    assert state() == after_j7 and j9.tree() == "j7"
    as_a_new_process()
    j7.rollback(root / "out/j7", today=WEEKDAY)
    assert state() == after_j6
    as_a_new_process()
    j6.rollback(root / "out/j6", today=WEEKDAY)
    assert state() == after_j5
    as_a_new_process()
    j5.rollback(root / "out/j5", today=WEEKDAY)
    assert state() == base and j9.tree() == "base"


@pytest.mark.parametrize("steps", [0, 2])
def test_j9_needs_j7_in_the_tree(box, steps):
    root, state, _ = box
    if steps:
        j5.apply(root / "out/j5", today=WEEKDAY)
        j6.apply(root / "out/j6", today=WEEKDAY)
    before = state()
    with pytest.raises(C.AutomationNotReady, match="J9_NEEDS_J7_APPLIED"):
        j9.apply(root / "out/j9", today=WEEKDAY)
    assert state() == before and not (root / "out/j9").exists()


def test_a_meeting_day_is_refused_untouched(box):
    root, state, _ = box
    through_j7(root)
    before = state()
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        j9.apply(root / "out/j9", today=MEETING)
    assert state() == before


@pytest.mark.parametrize("broken", ["_verify_fresh", "_repin", "_move_day_state"])
def test_a_failure_anywhere_in_the_step_leaves_j7_as_it_was(box, monkeypatch, broken):
    root, state, _ = box
    through_j7(root)
    before = state()

    def fail(*args, **kwargs):
        raise RuntimeError("stopped in the middle")

    monkeypatch.setattr(X, broken, fail)
    with pytest.raises(RuntimeError, match="stopped in the middle"):
        j9.apply(root / "out/j9", today=WEEKDAY)
    assert state() == before and j9.tree() == "j7"


def test_rollback_is_refused_once_an_o11_activation_exists(box):
    root, state, as_a_new_process = box
    through_j7(root)
    j9.apply(root / "out/j9", today=WEEKDAY)
    as_a_new_process()
    record = serving.obstacle_k_stage_2027h1_activation_path(root)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("{}")
    before = state()
    with pytest.raises(C.AutomationNotReady, match="J9_ROLLBACK_AFTER_ACTIVATION"):
        j9.rollback(root / "out/j9", today=WEEKDAY)
    assert state() == before
    record.unlink()
    j9.rollback(root / "out/j9", today=WEEKDAY)
    assert j9.tree() == "j7"


# ---- 設置・有効化・停止(一時の置き場・採用記録は本番の写し・一式の検査は差し替え) ----

JST = serving.JST


def at(text):
    return dt.datetime.fromisoformat(text).replace(tzinfo=JST)


def obstacle(day, now):
    return j3._route(dt.date.fromisoformat(day), at(now))[1]


@pytest.fixture
def ops(tmp_path, monkeypatch):
    """J9's sources live in this process, O10 switched in from 2027-01-19 (as after the January training)."""
    real = serving.artifact_root(REAL)
    if j9.tree() != "base" or not (real / "obstacle-collateral-active.json").exists():
        pytest.skip("needs the unpatched tree and the production activation records")
    for path in real.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    o10 = {"release_sha": "a" * 64}
    o11 = {"model": j9.O11, "release_sha": "b" * 64, "parent_release_sha": o10["release_sha"]}
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "manifest.json").write_text("{}")
    with j9.live_patch(), patch.object(serving, "artifact_root", lambda root: tmp_path), \
            patch.object(j9, "tree", lambda: "j9"), patch.object(j3, "_activation_locks", contextlib.nullcontext), \
            patch.object(C, "sealed", lambda value, field: o11 if value == {} else value), \
            patch.object(o11_release, "verify", lambda *a, **k: None):
        v7 = serving.obstacle_collateral_activation(REAL, now=at("2027-01-04T12:00"))
        o10 |= {"parent_release_sha": v7["release_sha"], "base_release_sha": v7["base_release_sha"]}
        o11["base_release_sha"] = v7["base_release_sha"]
        active = j3.activation_record(j9.O10, o10, v7, j3.OBSTACLE_PARENT_FIELD, now=at("2027-01-18T12:00"),
                                      effective="2027-01-19", valid_until="2027-07-01",
                                      track_code=serving.OBSTACLE_TRACK_CODE)
        j3._write_new(serving.obstacle_k_2027h1_activation_path(REAL), active)
        (tmp_path / "releases" / j9.O11).mkdir(parents=True)
        (tmp_path / "releases" / j9.O11 / "manifest.json").write_text("{}")
        yield tmp_path, active


def test_activate_and_stop(ops):
    _, parent = ops
    assert obstacle("2027-01-19", "2027-01-26T12:00") == j9.O10
    value = j9.activate("2027-01-27", now=at("2027-01-26T12:00"))
    assert value["model_version"] == j9.O11 and value[j9.O11_PARENT_FIELD] == parent["release_sha"]
    assert value["valid_until"] == parent["valid_until"] == "2027-07-01"
    assert obstacle("2027-01-26", "2027-01-27T07:00") == j9.O10 and obstacle("2027-01-27", "2027-01-27T07:00") == j9.O11
    assert obstacle("2027-07-01", "2027-01-27T07:00") == serving.OBSTACLE_COLLATERAL_MODEL
    with pytest.raises(C.AutomationNotReady, match="J9_ACTIVATION_EXISTS"):
        j9.activate("2027-01-28", now=at("2027-01-27T12:00"))
    j9.stop("2027-02-10", now=at("2027-02-09T12:00"))
    assert obstacle("2027-02-09", "2027-02-10T07:00") == j9.O11 and obstacle("2027-02-10", "2027-02-10T07:00") == j9.O10
    with pytest.raises(C.AutomationNotReady, match="J9_STOP_PRECONDITION"):
        j9.stop("2027-02-11", now=at("2027-02-10T12:00"))


@pytest.mark.parametrize("effective, code", [
    ("2027-01-26", "J3_ACTIVATION_RECORD"),  # today: the morning may already have run
    ("2027-01-18", "J9_PARENT_NOT_ROUTED"),  # before O10
    ("2027-07-01", "J9_PARENT_NOT_ROUTED"),  # after the half-year
])
def test_activate_refuses_and_writes_nothing(ops, effective, code):
    with pytest.raises(C.AutomationNotReady, match=code):
        j9.activate(effective, now=at("2027-01-26T12:00"))
    assert not serving.obstacle_k_stage_2027h1_activation_path(REAL).exists()


def test_stopping_o10_takes_o11_out_with_it(ops):
    _, parent = ops
    j9.activate("2027-01-27", now=at("2027-01-26T12:00"))
    j3._write_new(serving.obstacle_k_2027h1_stop_path(REAL),
                  j3.stop_record(parent, now=at("2027-02-02T12:00"), stop_from="2027-02-03"))
    assert obstacle("2027-02-02", "2027-02-03T07:00") == j9.O11
    assert obstacle("2027-02-03", "2027-02-03T07:00") == serving.OBSTACLE_COLLATERAL_MODEL


def test_an_o11_record_naming_another_o10_stops_the_route(ops):
    _, parent = ops
    value = j9.activate("2027-01-27", now=at("2027-01-26T12:00"))
    path = serving.obstacle_k_stage_2027h1_activation_path(REAL)
    path.unlink()
    wrong = {k: v for k, v in value.items() if k != "active_sha"} | {j9.O11_PARENT_FIELD: "c" * 64}
    j3._write_new(path, C.seal(wrong, "active_sha"))
    with pytest.raises(Exception, match="STABLE_OBSTACLE_K_STAGE_2027H1_PARENT_RELEASE_CHANGED"):
        obstacle("2027-01-27", "2027-01-27T07:00")
