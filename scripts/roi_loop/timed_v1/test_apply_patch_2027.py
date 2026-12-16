"""apply_patch_2027.py の単体テスト(表示の比べ方と、原本への戻し方)。

  training/.venv/bin/python -m pytest scripts/roi_loop/timed_v1/test_apply_patch_2027.py -q
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("apply_patch_2027", Path(__file__).resolve().parent / "apply_patch_2027.py")
AP = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = AP
_spec.loader.exec_module(AP)

PRE = {"status": "available", "heartbeat": "a", "notes": ["x"], "day": {"races": [{"race_id": "r1", "pick": {"horse": 3}, "settlement": None}]}}


def test_same_display_with_new_fields_is_accepted():
    post = json.loads(json.dumps(PRE))
    post["heartbeat"] = "b"
    post["predict_year"], post["rule"] = 2026, {"thr": 0.9}
    post["day"]["races"][0]["picks"] = [{"horse": 3, "settlement": None}]
    post["day"]["races"][0]["pick"]["settlement"] = None
    assert AP.contained(PRE, post) == []


def test_changed_or_dropped_or_unknown_fields_are_rejected():
    post = json.loads(json.dumps(PRE))
    post["day"]["races"][0]["pick"]["horse"] = 4
    post["notes"] = []
    del post["status"]
    post["extra"] = 1
    bad = AP.contained(PRE, post)
    assert any("/day/races[0]/pick/horse" in b for b in bad) and any("/notes:len" in b for b in bad)
    assert "/status:missing" in bad and "/extra:added" in bad


def _setup(tmp_path):
    env = AP.Env(root=tmp_path)
    old = tmp_path / AP.FILES[0]
    old.parent.mkdir(parents=True)
    old.write_bytes(b"old")
    (tmp_path / AP.LOCK).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / AP.LOCK).write_bytes(b"lock-old")
    w = tmp_path / "w"
    w.mkdir()
    new = "scripts/roi_loop/timed_v1/register_year.py"
    plan = {"original": {f: None for f in AP.FILES} | {AP.FILES[0]: AP.sha_bytes(b"old"), AP.LOCK: AP.sha_bytes(b"lock-old"), AP.STATE: None},
            "expected": {f: "x" for f in AP.FILES} | {AP.FILES[0]: AP.sha_bytes(b"new"), new: AP.sha_bytes(b"patched")}}
    AP._backup(env, w, plan)
    old.write_bytes(b"new")
    (tmp_path / AP.LOCK).write_bytes(b"lock-new")
    AP._stage(w, "lock_written", lock_sha256=AP.sha_bytes(b"lock-new"))
    (tmp_path / new).write_bytes(b"patched")
    return env, w, plan, old, tmp_path / new


def test_restore_puts_back_bytes_and_removes_patched_new_files(tmp_path):
    env, w, plan, old, new = _setup(tmp_path)
    assert AP._restore(env, w, plan) == []
    assert old.read_bytes() == b"old" and (tmp_path / AP.LOCK).read_bytes() == b"lock-old" and not new.exists()


def test_restore_refuses_when_a_later_change_is_present(tmp_path):
    env, w, plan, old, new = _setup(tmp_path)
    (tmp_path / AP.LOCK).write_bytes(b"lock-after-2027-registration")  # 後の正当な変更
    with pytest.raises(AP.Refused, match="REVERT_UNKNOWN_STATE"):
        AP._restore(env, w, plan)
    assert old.read_bytes() == b"new" and new.exists()  # 何も書いていない


def test_display_new_fields_are_checked_by_value():
    pre = {"races": [{"race_id": "r1", "pick": {"horse_number": 3, "O": 5.0}, "settlement": {"hit": True}},
                     {"race_id": "r2", "pick": None, "settlement": None}]}
    rule = {"thr": 0.9}
    good = {"predict_year": 2026, "rule": rule,
            "races": [{"race_id": "r1", "pick": {"horse_number": 3, "O": 5.0, "settlement": {"hit": True}},
                       "picks": [{"horse_number": 3, "O": 5.0, "settlement": {"hit": True}}]},
                      {"race_id": "r2", "pick": None, "picks": []}]}
    assert AP.expected_display(pre, good, rule) == []
    empty = json.loads(json.dumps(good))
    empty["races"][0]["picks"] = []  # 比較の包含だけなら通るが、画面では選んだ馬が消える
    assert AP.expected_display(pre, empty, rule)
    assert AP.expected_display(pre, {**good, "rule": {"thr": 1.0}}, rule)
    old_api = {k: v for k, v in good.items() if k != "predict_year"}
    assert AP.expected_display(pre, old_api, rule) == ["/predict_year:missing(old API still serving?)"]


def test_guard_dates_and_window():
    class E(AP.Env):
        def __init__(self, now):
            super().__init__()
            self._now = now

        def now(self):
            return self._now

        def race_day(self, day):
            return False
    AP._guard(E(dt.datetime(2026, 12, 22, 12, 0, tzinfo=AP.JST)))
    for t in (dt.datetime(2026, 12, 20, 12, 0, tzinfo=AP.JST), dt.datetime(2026, 12, 22, 17, 31, tzinfo=AP.JST),
              dt.datetime(2026, 12, 25, 12, 0, tzinfo=AP.JST)):
        with pytest.raises(AP.Refused):
            AP._guard(E(t))


def test_patch_sha_matches_file():
    assert AP.sha_bytes((AP.ROOT / AP.PATCH).read_bytes()) == AP.PATCH_SHA
