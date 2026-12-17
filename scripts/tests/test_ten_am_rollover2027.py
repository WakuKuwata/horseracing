"""223: the 10 o'clock release carried into 2027 on 219's sandbox. No real config."""

import datetime as dt
import json

import pytest

pytest.importorskip("horseracing_eval.vintage_extension219")  # exists once 219 stage 1 is applied

from scripts import ten_am_rollover2027 as T  # noqa: E402
from scripts.jrdb_morning184 import common as C  # noqa: E402
from scripts.native_refresh206 import release as X  # noqa: E402
from scripts.rollover219 import release as Z  # noqa: E402
from scripts.tests.test_rollover219_release import (  # noqa: E402, F401
    AFTER_SEASON,
    EXPIRES,
    arguments,
    sha,
    tree,
)

AFTERNOON = dt.datetime(2026, 12, 30, 14, 0, tzinfo=T.JST)
TEN_AM = dt.datetime(2026, 12, 30, 10, 0, tzinfo=T.JST)


@pytest.fixture
def tenam(tree, monkeypatch):  # noqa: F811
    root = tree[0]
    code = root / "tenam/job.py"
    code.parent.mkdir(parents=True)
    code.write_text("RULE = 'stable slot'\n")
    release = C.seal({
        "status": "ACTIVE", "first_day": "2026-11-28", "last_day": "2026-12-31",
        "purchase_rule": dict(T.PURCHASE_RULE),
        "source_policy": {"path": str(X.POLICY), "sha256": sha(X.POLICY)},
        "implementation": {"path": str(code), "sha256": sha(code)},
        "model": {"path": "/unused-since-stable-slots", "sha256": "0" * 64},
    }, "release_sha")
    path = C.write(root / "tenam/release.json", release)
    settings = C.read(X.SETTINGS)
    settings["enabled"] = True
    C.write(X.SETTINGS, C.seal(settings, "settings_sha"))
    for name, value in {"RELEASE": path, "POLICY": X.POLICY, "MODEL": X.MODEL, "SETTINGS": X.SETTINGS}.items():
        monkeypatch.setattr(T, name, value)
    monkeypatch.setattr("horseracing_eval.stable_forecast.release_for",
                        lambda root, day, *, now, post=None: {"model_version": "v16"})
    return root, path


def stage1(root):
    Z.apply(root / "stage1-out", **arguments(root))
    return root / "stage1-out"


def run_apply(root, out="t-out", **kw):
    return T.apply(root / out, stage1=root / "stage1-out", today=kw.pop("today", AFTER_SEASON),
                   now=kw.pop("now", AFTERNOON))


def test_before_stage1_the_pin_is_current_and_apply_refuses(tenam):
    root, _ = tenam
    assert T.plan()["pin"] == "current" and T.plan()["stage1_applied"] is False
    with pytest.raises(ValueError, match="TEN_AM2027_PIN_ALREADY_CURRENT"):
        run_apply(root)


def test_stage1_breaks_the_pin_and_apply_moves_only_the_two_fields(tenam):
    root, path = tenam
    before = C.read(path)
    stage1(root)
    assert T._pin() == "stale"
    planned = T.plan(stage1=root / "stage1-out", today=AFTER_SEASON)
    assert planned["after"]["last_day"] == EXPIRES.isoformat() and C.read(path) == before  # plan writes nothing
    result = run_apply(root)
    after = C.sealed(C.read(path), "release_sha")
    assert T._pin() == "current" and after["last_day"] == EXPIRES.isoformat() == result["last_day_after"]
    unchanged = {k for k in before if k not in {"release_sha", "last_day", "source_policy"}}
    assert all(after[k] == before[k] for k in unchanged)
    assert set(after) - set(before) == {"previous_release", "previous_implementation", "year_extension"}
    proof = after["year_extension"]
    assert proof["capture_days_added"] == ["2027-01-04", "2027-02-28"] and proof["expires"] == EXPIRES.isoformat()
    archived = path.parent / "revisions" / before["release_sha"] / "release.json"
    assert C.read(archived) == before
    assert T.verify()["status"] == "VERIFIED"
    assert set(T.verify()["days"]) == {"2027-01-04", "2027-02-28"}


def test_a_rerun_with_the_same_out_finishes_or_repeats_without_change(tenam):
    root, path = tenam
    stage1(root)
    first = run_apply(root)
    raw = path.read_bytes()
    assert run_apply(root) == first and path.read_bytes() == raw
    # Interrupted after the plan, before the switch: the same out finishes it.
    T.remove(root / "t-out", today=AFTER_SEASON, now=AFTERNOON)
    assert run_apply(root)["after_file_sha"] == first["after_file_sha"] and path.read_bytes() == raw


def test_remove_restores_the_2026_bytes(tenam):
    root, path = tenam
    original = path.read_bytes()
    stage1(root)
    run_apply(root)
    result = T.remove(root / "t-out", today=AFTER_SEASON, now=AFTERNOON)
    assert path.read_bytes() == original and result["last_day"] == "2026-12-31" and result["pin"] == "stale"
    assert T.verify()["status"] == "NOT_VERIFIED"


def test_remove_refuses_a_release_changed_since(tenam):
    root, path = tenam
    stage1(root)
    run_apply(root)
    value = C.read(path)
    value["status"] = "PAUSED"
    C.write(path, C.seal({k: v for k, v in value.items() if k != "release_sha"}, "release_sha"))
    with pytest.raises(ValueError, match="TEN_AM2027_CHANGED_SINCE_APPLY"):
        T.remove(root / "t-out", today=AFTER_SEASON, now=AFTERNOON)


def test_a_policy_change_beyond_the_stage1_days_is_refused(tenam):
    root, path = tenam
    stage1(root)
    policy = json.loads(X.POLICY.read_text())
    policy["jra_official_interval_seconds"] = 6
    X.POLICY.write_text(json.dumps(policy, ensure_ascii=False, indent=2) + "\n")
    raw = path.read_bytes()
    with pytest.raises(ValueError, match="TEN_AM2027_POLICY_DIFFERS_BEYOND_STAGE1_DAYS"):
        run_apply(root)
    assert path.read_bytes() == raw


def test_a_pin_that_is_not_the_policy_219_replaced_is_refused(tenam):
    root, path = tenam
    value = C.read(path)
    value["source_policy"] = {"path": str(X.POLICY), "sha256": "1" * 64}
    C.write(path, C.seal({k: v for k, v in value.items() if k != "release_sha"}, "release_sha"))
    stage1(root)
    with pytest.raises(ValueError, match="TEN_AM2027_PIN_IS_NOT_THE_POLICY_BEFORE_STAGE1"):
        run_apply(root)


def test_a_revoked_extension_is_refused(tenam):
    root, _ = tenam
    stage1(root)
    Z.revoke(root / "revoke", today=AFTER_SEASON)
    with pytest.raises(ValueError, match="TEN_AM2027_STAGE1_NOT_APPLIED"):
        run_apply(root)


def test_the_job_window_and_meeting_days_are_refused(tenam):
    root, path = tenam
    stage1(root)
    raw = path.read_bytes()
    with pytest.raises(ValueError, match="TEN_AM2027_JOB_WINDOW"):
        run_apply(root, now=TEN_AM)
    with pytest.raises(ValueError, match="RELEASE206_MEETING_DAY"):
        run_apply(root, out="t-meeting", today=dt.date(2027, 1, 4))
    assert path.read_bytes() == raw and not (root / "t-out").exists()


def test_changed_job_code_is_refused(tenam):
    root, path = tenam
    stage1(root)
    (root / "tenam/job.py").write_text("RULE = 'changed'\n")
    with pytest.raises(ValueError, match="TEN_AM2027_CODE_CHANGED"):
        run_apply(root)


def test_a_second_extension_is_refused(tenam):
    root, _ = tenam
    stage1(root)
    run_apply(root)
    with pytest.raises(ValueError, match="TEN_AM2027_RELEASE_UNEXPECTED"):
        run_apply(root, out="t-again")


def test_verify_needs_a_stable_route_for_every_day(tenam, monkeypatch):
    root, _ = tenam
    stage1(root)
    run_apply(root)
    monkeypatch.setattr("horseracing_eval.stable_forecast.release_for",
                        lambda root, day, *, now, post=None: None if day.month == 2 else {"model_version": "v16"})
    result = T.verify()
    assert result["status"] == "NOT_VERIFIED" and result["days"]["2027-02-28"]["stable_route"] is None
