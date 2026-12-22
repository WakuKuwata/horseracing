"""228 J8 の適用の予行(砂場):J5 → J6 → J8 を 206 の張り替えの仕組みで当て、逆の順で戻す。

本物を使うもの:束縛された 2 ファイルの今のバイト、3 本のパッチと sha の一覧、`j5/j6/j8_release` の apply・rollback、
206 の `_patch_release`・`rollback`・`check`・`_repin`。
砂場に向けるもの:木の場所(ROOT)、方針・モデル・朝の設定の 3 ファイル、置き場とロック。本番の設定と置き場には触らない。
代わりを置くもの:206 の phase 0 の対象(1 ファイル)、起動時の検査(`verify` の中の契約の検査)。
"""

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from horseracing_eval import stable_forecast as serving

from scripts.jrdb_morning184 import common as C
from scripts.native_refresh206 import release as X
from scripts.stable_base2007 import j6_release as j6
from scripts.stable_base2007 import j8_release as j8
from scripts.stable_base2007 import x28_release
from scripts.stable_rollover221 import j3_release as j3
from scripts.stable_rollover221 import j5_release as j5

REAL = j8.ROOT
WEEKDAY, MEETING = dt.date(2027, 1, 20), dt.date(2027, 1, 16)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    if j8.tree() != "base":
        pytest.skip("the working tree is already patched")
    root = tmp_path / "repo"
    for name in j8.NAMES:
        target = root / name
        target.parent.mkdir(parents=True)
        target.write_bytes((REAL / name).read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    phase0 = root / "phase0.py"  # stands for the files of 206's phase 0, which production has applied
    phase0.write_text("INTERVAL_FLOOR = 5\n")
    (root / "spec").mkdir()
    (root / "spec/base.txt").write_text(f"{'0' * 64}  phase0.py\n")
    (root / "spec/after.txt").write_text(f"{sha(phase0)}  phase0.py\n")
    (root / "config").mkdir()
    policy = root / "config/policy.json"
    policy.write_text(json.dumps({X.INTERVAL_KEY: X.AFTER_INTERVAL, "capture_only_dates": []}))
    model = C.seal({
        "code_hashes": {str(phase0): sha(phase0)},
        "official_calendar": {"venues_by_day": {MEETING.isoformat(): ["06"]}},
        "entry_receipts": {"2027-01-11": {}}, "quality_path": str(policy), "quality_file_sha": "unused",
    }, "activation_sha")
    model_path = C.write(root / "config/model.json", model)
    other = root / "other.py"  # stands for any other file the morning settings pin
    other.write_text("x = 1\n")
    pinned = [phase0, other, *(root / name for name in j8.NAMES)]  # production pins the two files in these settings
    settings_path = C.write(root / "config/settings.json", C.seal({
        "artifact_root": str(root / "runs"), "code_hashes": {str(p): sha(p) for p in pinned},
        "inference_code_hashes": model["code_hashes"], "policy_file_sha": sha(policy),
    }, "settings_sha"))
    for name, value in {
        "ROOT": root, "BASE_SHAS": root / "spec/base.txt", "AFTER_SHAS": root / "spec/after.txt", "POLICY": policy,
        "MODEL": model_path, "SETTINGS": settings_path, "MODEL_LOCK": root / "config/model.lock",
        "TEN_AM_RELEASE": root / "tenam/release.json", "PLIST": tmp_path / "absent.plist",
        "SERVER_PLIST": tmp_path / "absent-server.plist", "_patch_set": X._patch_set,  # the wrappers are undone
    }.items():
        monkeypatch.setattr(X, name, value)
    monkeypatch.setattr(X.contract, "load_policy", lambda p: json.loads(Path(p).read_text()))
    monkeypatch.setattr(X.contract, "validate_activation", lambda *a, **k: None)
    monkeypatch.setattr(X.C, "load_settings", lambda p: C.sealed(C.read(p), "settings_sha"))
    monkeypatch.setattr(X, "_verify_fresh", lambda today: X.verify(today))
    monkeypatch.setattr(X, "_load_production", lambda model: None)
    monkeypatch.setattr(X, "_validate_serving", lambda policy: None)
    for module in (j3, j5, j6, j8):
        monkeypatch.setattr(module, "ROOT", root)

    def state():
        return {p: p.read_bytes() for p in (*(root / n for n in j8.NAMES), policy, model_path, settings_path)}

    def as_a_new_process():
        """What a process started after the step sees: the routing module is the file on disk."""
        text = (root / j3.SERVING_FILE).read_text()
        exec(compile(text, str(root / j3.SERVING_FILE), "exec"), serving.__dict__)  # noqa: S102

    try:
        yield root, state, as_a_new_process
    finally:
        text = (REAL / j3.SERVING_FILE).read_text()
        exec(compile(text, str(REAL / j3.SERVING_FILE), "exec"), serving.__dict__)  # noqa: S102


def pins(root):
    return C.sealed(C.read(X.SETTINGS), "settings_sha")["code_hashes"]


def apply_through_j6(root):
    j5.apply(root / "out/j5", today=WEEKDAY)
    j6.apply(root / "out/j6", today=WEEKDAY)


def test_the_three_patches_go_in_in_order_and_come_out_in_reverse(sandbox):
    root, state, as_a_new_process = sandbox
    base = state()
    j5.apply(root / "out/j5", today=WEEKDAY)
    after_j5 = state()
    assert j5.tree() == "patched" and set(map(str, j5.RUNTIME_PINS)) <= set(pins(root))
    j6.apply(root / "out/j6", today=WEEKDAY)
    after_j6 = state()
    assert j6.tree() == "j6" and set(map(str, j6.RUNTIME_PINS)) <= set(pins(root))
    result = j8.apply(root / "out/j8", today=WEEKDAY)
    after_j8 = state()

    # the tree: exactly the bytes the J8 after list names (the bytes the replays ran)
    assert j8.tree() == "j8" and result["kind"] == j8.KIND
    assert {n: sha(root / n) for n in j8.NAMES} == j3._shas(j8.AFTER_SHAS)
    # the pins: the two files and every runtime module, X28's two among them, at the bytes on disk; nothing stale
    now = pins(root)
    assert all(now[str(root / n)] == sha(root / n) for n in j8.NAMES)
    assert all(now[str(p)] == sha(p) for p in j8.RUNTIME_PINS)
    assert {str(REAL / p) for p in x28_release.CODE} <= set(now)
    assert set(now) - set(C.read(root / "out/j8/settings.before.json")["code_hashes"]) == {
        str(REAL / p) for p in x28_release.CODE}
    plan = X.check(today=WEEKDAY)
    assert plan["tree"] == "patched" and plan["stale_pins"] == []
    settings = C.sealed(C.read(X.SETTINGS), "settings_sha")
    assert settings["inference_code_hashes"] == C.sealed(C.read(X.MODEL), "activation_sha")["code_hashes"]
    assert settings["settings_sha"] == result["settings_sha_after"] != result["settings_sha"]
    # the model record is not touched by J8 (its pins do not hold these files)
    assert after_j8[X.MODEL] == after_j6[X.MODEL] == base[X.MODEL]

    # an earlier step cannot be taken out from under a later one
    as_a_new_process()
    with pytest.raises(C.AutomationNotReady, match="J6_ROLLBACK_AFTER_ACTIVATION"):
        j6.rollback(root / "out/j6", today=WEEKDAY)
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "out/j6", today=WEEKDAY)
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_CHANGED_SINCE_APPLY"):
        X.rollback(root / "out/j5", today=WEEKDAY)
    assert state() == after_j8

    # out again in reverse: every step gives back the bytes of the step before
    assert j8.rollback(root / "out/j8", today=WEEKDAY) == {"status": "ROLLED_BACK"}
    assert state() == after_j6 and j8.tree() == "j6"
    as_a_new_process()
    j6.rollback(root / "out/j6", today=WEEKDAY)
    assert state() == after_j5
    as_a_new_process()
    j5.rollback(root / "out/j5", today=WEEKDAY)
    assert state() == base and j8.tree() == "base"


def test_j8_goes_in_again_after_it_was_taken_out(sandbox):
    root, state, _ = sandbox
    apply_through_j6(root)
    j8.apply(root / "out/j8", today=WEEKDAY)
    first = state()
    j8.rollback(root / "out/j8", today=WEEKDAY)
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_OUTPUT_EXISTS"):
        j8.apply(root / "out/j8", today=WEEKDAY)
    j8.apply(root / "out/j8-again", today=WEEKDAY)
    assert state() == first


@pytest.mark.parametrize("steps", [0, 1])
def test_j8_needs_j6_in_the_tree(sandbox, steps):
    root, state, _ = sandbox
    if steps:
        j5.apply(root / "out/j5", today=WEEKDAY)
    before = state()
    with pytest.raises(C.AutomationNotReady, match="J8_NEEDS_J6_APPLIED"):
        j8.apply(root / "out/j8", today=WEEKDAY)
    assert state() == before and not (root / "out/j8").exists()


def test_a_meeting_day_is_refused_untouched(sandbox):
    root, state, _ = sandbox
    apply_through_j6(root)
    before = state()
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        j8.apply(root / "out/j8", today=MEETING)
    assert state() == before
    j8.apply(root / "out/j8", today=WEEKDAY)
    after = state()
    with pytest.raises(C.AutomationNotReady, match="RELEASE206_MEETING_DAY"):
        j8.rollback(root / "out/j8", today=MEETING)
    assert state() == after


@pytest.mark.parametrize("broken", ["_verify_fresh", "_repin", "_move_day_state"])
def test_a_failure_anywhere_in_the_step_leaves_j6_as_it_was(sandbox, monkeypatch, broken):
    root, state, _ = sandbox
    apply_through_j6(root)
    before = state()

    def fail(*args, **kwargs):
        raise RuntimeError("stopped in the middle")

    monkeypatch.setattr(X, broken, fail)
    with pytest.raises(RuntimeError, match="stopped in the middle"):
        j8.apply(root / "out/j8", today=WEEKDAY)
    assert state() == before and j8.tree() == "j6" and not (root / "out/j8/release.json").exists()


@pytest.mark.parametrize("name, code", [
    (j3.FORECAST_FILE, "J8_NEEDS_J6_APPLIED"),  # one of the two files is no longer the J6 bytes
    ("other.py", "RELEASE206_UNRELATED_PINNED_CODE_CHANGED"),  # another pinned file changed without a re-pin
])
def test_a_pinned_file_edited_before_the_step_stops_it(sandbox, name, code):
    root, state, _ = sandbox
    apply_through_j6(root)
    edited = root / name
    edited.write_text(edited.read_text() + "\n# edited by hand\n")
    before = state()
    with pytest.raises(C.AutomationNotReady, match=code):
        j8.apply(root / "out/j8", today=WEEKDAY)
    assert state() == before and not (root / "out/j8/release.json").exists()


def test_rollback_is_refused_once_an_x28_activation_exists(sandbox):
    root, state, as_a_new_process = sandbox
    apply_through_j6(root)
    j8.apply(root / "out/j8", today=WEEKDAY)
    as_a_new_process()
    record = serving.flat_sk_stage_2027h1_activation_path(root)
    assert record == root / "artifacts/source-exclusive180/stable-forecast/flat-sk-stage-2027h1-active.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    before = state()
    with pytest.raises(C.AutomationNotReady, match="J8_ROLLBACK_AFTER_ACTIVATION"):
        j8.rollback(root / "out/j8", today=WEEKDAY)
    assert state() == before
    record.unlink()
    j8.rollback(root / "out/j8", today=WEEKDAY)
    assert j8.tree() == "j6"


def test_the_runtime_pins_cover_the_package_modules_x28_loads():
    """In a fresh process: every module of this package that X27 and X28 load is pinned with the patch,
    and loading them does not pull in the research tools."""
    code = (
        "import sys, scripts.stable_base2007.x27_release, scripts.stable_base2007.x28_release\n"
        "print('\\n'.join(m.__file__ for n, m in list(sys.modules.items())"
        " if n.startswith('scripts.stable_base2007') and getattr(m, '__file__', None)))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REAL, capture_output=True, text=True, check=True)
    loaded = {Path(line).resolve() for line in out.stdout.split()}
    assert loaded and loaded <= set(j8.RUNTIME_PINS)
    assert {p.name for p in loaded} >= {"x28_release.py", "second_stage.py", "x27_release.py"}


# ---- 設置・切り替え・停止の命令(本番用の一式そのもの・一時の置き場・採用記録は本番の写し) ----

X27_STAGED = REAL / "artifacts/stable-base2007/x27/x27-staging-v4"
X28_STAGED = REAL / "artifacts/stable-base2007/x28/x28-staging-v2"
JST = serving.JST


def at(text):
    return dt.datetime.fromisoformat(text).replace(tzinfo=JST)


def flat(day, now):
    return j3._route(dt.date.fromisoformat(day), at(now))[0]


@pytest.fixture
def ops(tmp_path):
    """J6 in place and X27 switched in from 2027-01-19 (X26 before it), as on the day J8 is applied."""
    import contextlib
    import shutil
    from unittest.mock import patch

    real = serving.artifact_root(REAL)
    if j8.tree() != "base" or not (real / "turf-clock-profile-active.json").exists() \
            or not (X27_STAGED / "manifest.json").exists() or not (X28_STAGED / "manifest.json").exists():
        pytest.skip("needs the unpatched tree, the production activation records and the two staged releases")
    for path in real.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with j8.live_patch(), patch.object(serving, "artifact_root", lambda root: tmp_path), \
            patch.object(j8, "tree", lambda: "j8"), patch.object(j6, "tree", lambda: "j6"), \
            patch.object(j3, "_activation_locks", contextlib.nullcontext):
        v16 = serving.turf_clock_profile_activation(REAL, now=at("2027-01-04T12:00"))
        x27 = C.sealed(C.read(X27_STAGED / "manifest.json"), "release_sha")
        x26 = {"release_sha": x27["x26_release_sha"], "parent_release_sha": v16["release_sha"],
               "base_release_sha": v16["base_release_sha"]}
        x26_active = j3.activation_record(j8.X26, x26, v16, j6.FLAT_PARENT_FIELD, now=at("2027-01-04T12:00"),
                                          effective="2027-01-05", valid_until="2027-07-01")
        j3._write_new(serving.flat_extended_2027h1_activation_path(REAL), x26_active)
        j3._write_new(serving.flat_extended_2027h1_stop_path(REAL),
                      j3.stop_record(x26_active, now=at("2027-01-18T12:00"), stop_from="2027-01-19"))
        j3._write_new(serving.flat_sk_2027h1_activation_path(REAL), j3.activation_record(
            j8.X27, x27, v16, j6.FLAT_PARENT_FIELD, now=at("2027-01-18T12:00"), effective="2027-01-19",
            valid_until="2027-07-01"))
        shutil.copytree(X27_STAGED, tmp_path / "releases" / j8.X27)
        yield tmp_path


def test_install_switch_and_stop_with_the_staged_releases(ops):
    assert flat("2027-01-18", "2027-01-26T12:00") == j8.X26 and flat("2027-01-27", "2027-01-26T12:00") == j8.X27
    installed = j8.install(X28_STAGED)
    record = C.sealed(C.read(X28_STAGED / "manifest.json"), "release_sha")
    assert installed["release_sha"] == record["release_sha"]
    folder = ops / "releases" / j8.X28
    assert {p.name: sha(p) for p in folder.iterdir()} == {p.name: sha(p) for p in X28_STAGED.iterdir()}
    assert flat("2027-01-27", "2027-01-26T12:00") == j8.X27  # installed is not yet switched in
    with pytest.raises(C.AutomationNotReady, match="J8_RELEASE_ALREADY_INSTALLED"):
        j8.install(X28_STAGED)

    value = j8.switch("2027-01-27", now=at("2027-01-26T12:00"))["x28_activation"]
    assert value["model_version"] == j8.X28 and value["release_sha"] == record["release_sha"]
    assert value[j8.PARENT_FIELD] == record["parent_release_sha"] and value["valid_until"] == "2027-07-01"
    assert flat("2027-01-26", "2027-01-27T07:00") == j8.X27 and flat("2027-01-27", "2027-01-27T07:00") == j8.X28
    assert flat("2027-06-30", "2027-01-27T07:00") == j8.X28
    assert flat("2027-07-01", "2027-01-27T07:00") == serving.TURF_CLOCK_PROFILE_MODEL
    with pytest.raises(C.AutomationNotReady, match="J8_SWITCH_RECORD_EXISTS"):
        j8.switch("2027-01-28", now=at("2027-01-27T12:00"))

    j8.stop("2027-02-10", now=at("2027-02-09T12:00"))
    assert flat("2027-02-09", "2027-02-10T07:00") == j8.X28 and flat("2027-02-10", "2027-02-10T07:00") == j8.X27
    with pytest.raises(C.AutomationNotReady, match="J8_STOP_PRECONDITION"):
        j8.stop("2027-02-11", now=at("2027-02-10T12:00"))


@pytest.mark.parametrize("effective, now, code", [
    ("2027-01-26", "2027-01-26T12:00", "J3_ACTIVATION_RECORD"),  # today: the morning may already have run
    ("2027-07-01", "2027-01-26T12:00", "J8_X27_NOT_ROUTED"),  # after the half-year
])
def test_switch_refuses_and_writes_nothing(ops, effective, now, code):
    j8.install(X28_STAGED)
    with pytest.raises(C.AutomationNotReady, match=code):
        j8.switch(effective, now=at(now))
    assert not serving.flat_sk_stage_2027h1_activation_path(REAL).exists()


def test_switch_refuses_a_day_x27_is_stopped(ops):
    j8.install(X28_STAGED)
    j6.stop("2027-02-03", now=at("2027-02-02T12:00"))
    with pytest.raises(C.AutomationNotReady, match="J8_X27_NOT_ROUTED"):
        j8.switch("2027-02-04", now=at("2027-02-03T12:00"))
    assert not serving.flat_sk_stage_2027h1_activation_path(REAL).exists()


def test_stopping_x27_takes_x28_out_with_it(ops):
    j8.install(X28_STAGED)
    j8.switch("2027-01-27", now=at("2027-01-26T12:00"))
    j6.stop("2027-02-03", now=at("2027-02-02T12:00"))
    assert flat("2027-02-02", "2027-02-03T07:00") == j8.X28
    assert flat("2027-02-03", "2027-02-03T07:00") == serving.TURF_CLOCK_PROFILE_MODEL


def test_install_refuses_a_release_that_stands_on_another_x27(ops, tmp_path_factory):
    import shutil

    other = tmp_path_factory.mktemp("other") / "x28"
    shutil.copytree(X28_STAGED, other)
    manifest = C.read(other / "manifest.json")
    manifest["parent_release_sha"] = "f" * 64
    (other / "manifest.json").write_text(json.dumps(C.seal(
        {k: v for k, v in manifest.items() if k != "release_sha"}, "release_sha")))
    with pytest.raises(C.AutomationNotReady, match="X28_RELEASE_BINDING"):
        j8.install(other)
    assert not (ops / "releases" / j8.X28).exists()
