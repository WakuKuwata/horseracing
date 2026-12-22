"""合同の登録(register_year.py)の単体テスト。外の命令(limited の登録・run.py の lock-to・check・history-check・cycle・台帳)は
偽物に差し替え、ファイルの書き換え・戻し・段階の記録・台帳の行だけを本物の一時の置き場で確かめる。
本物のコードと本番の複製での予行は specs/211-timed-reference-display/rollover-2027.md §6.1。

  training/.venv/bin/python -m pytest scripts/roi_loop/timed_v1/test_register_year.py -q
"""
from __future__ import annotations

import datetime as dt
import fcntl
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("timed_v1_register_year", Path(__file__).resolve().parent / "register_year.py")
RY = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = RY  # dataclass が自分のモジュールを引く
_spec.loader.exec_module(RY)
JST = RY.JST
DAY1 = dt.date(2027, 1, 4)
R26 = {"thr": 0.9, "cap": 20, "payout_adjust": True, "per_race": "top1"}
R27 = {"thr": 1.0, "cap": None, "payout_adjust": False, "per_race": "all"}
YREL = "scripts/roi_loop/limited/years.py"
L27 = "artifacts/roi_loop/limited/v1-2027/model.txt"
YEARS_SRC = '"""limited の年"""\nACTIVE = (2026,)  # 本番が使う予測年\nFIRST = 2026\n'


class Fake(RY.Env):
    """偽の本番。limited の lock は years.py の sha と(登録後は)2027 年の成果物を持ち、整合はそれとの一致。timed の lock は本物と同じ形。"""

    def __init__(self, root: Path, **kw):
        super().__init__(root=root, py="python")
        self.at = kw.get("at", dt.datetime(2027, 1, 2, 12, 0, tzinfo=JST))
        self.raceday = kw.get("raceday", False)
        self.limited_mode = kw.get("limited_mode", "ok")  # ok・fail_clean・fail_dirty・odd_format・years_only
        self.fail_years = set(kw.get("fail_years", ()))  # この年の組み合わせの本番の lock の check を落とす
        self.history_ok = kw.get("history_ok", True)
        self.ledger_mode = kw.get("ledger_mode", "ok")  # ok・fail・commit_only(手元に書いて push だけ失敗)
        self.lines, self.calls, self.local_ledger, self.pushed = [], [], [], []
        for p in (self.timed, self.limited, self.root / "artifacts/roi_loop/limited/v1-2027", self.state.parent):
            p.mkdir(parents=True, exist_ok=True)
        (self.root / "data26.bin").write_bytes(b"26")
        (self.root / "data27.bin").write_bytes(b"27")
        (self.root / L27).write_bytes(b"limited27")
        self.l_years.write_text(YEARS_SRC)
        self._limited_lock()
        self.t_lock.write_bytes(RY.lock_bytes(self.make_lock([2026])))

    def _limited_lock(self):
        files = {YREL: RY.sha(self.l_years)}
        if 2027 in RY.limited_active(self.l_years.read_text()):
            files[L27] = RY.sha(self.root / L27)
        self.l_lock.write_text(json.dumps({"files": files}))

    def make_lock(self, years):
        files = {YREL: RY.sha(self.l_years), "data26.bin": RY.sha(self.root / "data26.bin")}
        reg = {"2026": {"manifest_sha256": "a" * 64, "rule": R26}}
        if 2027 in years:
            files["data27.bin"] = RY.sha(self.root / "data27.bin")
            reg["2027"] = {"manifest_sha256": "b" * 64, "rule": R27}
        return {"version": "timed-v1", "years": reg, "sex_codes": {"牡": 2}, "modules": ["scripts/x.py"], "files": files}

    def now(self):
        return self.at

    def race_day(self, day):
        return self.raceday

    def limited_check(self, year):
        self.calls.append("limited_check")
        return {"ok": True, "problems": []}

    def limited_apply(self, year, timeout):
        self.calls.append("limited_apply")
        assert timeout >= 60
        if self.limited_mode == "fail_clean":
            return False, "RESTORED:tests"
        src = self.l_years.read_text()
        if self.limited_mode == "odd_format":
            self.l_years.write_text(src.replace("ACTIVE = (2026,)", "ACTIVE = (2026, 2027)"))
        else:
            self.l_years.write_text(RY.limited_years_after(src, year))
        if self.limited_mode != "years_only":
            self._limited_lock()
        return self.limited_mode not in ("fail_dirty", "years_only"), "x"

    def limited_integrity(self):
        files = json.loads(self.l_lock.read_text())["files"]
        return [f"SHA:{k}" for k, v in files.items() if RY.sha(self.root / k) != v]

    def limited_year_files(self, year):
        return [L27]

    def lock_to(self, path, years):
        self.calls.append(("lock_to", tuple(years)))
        path.write_bytes(RY.lock_bytes(self.make_lock(years)))

    def check(self, lock, golden):
        self.calls.append(("check", None if lock is None else lock.name, tuple(golden)))
        doc = json.loads((lock or self.t_lock).read_bytes())
        bad = [f"SHA:{k}" for k, v in doc["files"].items() if not (self.root / k).exists() or RY.sha(self.root / k) != v]
        ys = tuple(sorted(int(y) for y in doc["years"]))
        if lock is None and ys in self.fail_years:
            bad.append("GOLDEN_MISMATCH")
        return {"ok": not bad, "integrity": bad}

    def history_check(self, day, broot):
        self.calls.append(("history", day))
        return {"ok": self.history_ok, "day": day.isoformat(), "reasons": [] if self.history_ok else ["HISTORY_SED_MISSING:2026-12-27"]}

    def cycle(self):
        self.calls.append("cycle")
        self.state.write_text(json.dumps({"lock_sha256": RY.sha(self.t_lock)}))
        return 0

    def ledger(self, line):
        self.lines.append(line)
        if self.ledger_mode == "fail":
            return False
        if line["op_id"] not in [x["op_id"] for x in self.local_ledger]:
            self.local_ledger.append(line)
        if self.ledger_mode == "commit_only":
            return False
        self.pushed = list(self.local_ledger)
        return True


def snap(env: Fake) -> tuple[bytes, bytes, bytes]:
    return env.t_lock.read_bytes(), env.l_lock.read_bytes(), env.l_years.read_bytes()


def free(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False


def stages(env: Fake) -> list[str]:
    w = sorted(env.work(2027).glob("*/stage.jsonl"))[-1]
    return [json.loads(x)["stage"] for x in w.read_text().splitlines()]


def test_registers_both(tmp_path):
    env = Fake(tmp_path)
    res = RY.apply(2027, env, DAY1)
    assert res == {"outcome": "registered", "ledger": True, "state_refreshed": True, "timed_years": [2026, 2027],
                   "limited_active": [2026, 2027]}
    doc = json.loads(env.t_lock.read_bytes())
    assert sorted(doc["years"]) == ["2026", "2027"] and doc["files"][YREL] == RY.sha(env.l_years)
    assert env.check(None, [2026, 2027])["ok"] and env.limited_integrity() == []
    assert env.t_lock.read_bytes() == RY.lock_bytes(env.make_lock([2026, 2027]))  # run.py lock 2026,2027 と同じバイト
    ln = env.lines[-1]
    assert ln["kind"] == "timed_v1_register_year" and ln["year"] == 2027 and ln["rule"] == R27 and "reason" not in ln
    assert ln["op_id"].endswith(":registered")
    assert ("history", DAY1) in env.calls and env.calls.index("limited_apply") < env.calls.index("cycle")
    assert stages(env) == ["journaled", "limited_applying", "limited_done", "timed_new_written", "decided", "done"]
    assert free(env.run_lock) and free(env.limited_run_lock)


def test_history_check_is_a_condition(tmp_path):
    env = Fake(tmp_path, history_ok=False)
    before = snap(env)
    with pytest.raises(RY.Refused, match="HISTORY_CHECK"):
        RY.apply(2027, env, DAY1)
    assert snap(env) == before and "limited_apply" not in env.calls and env.lines == []


@pytest.mark.parametrize("day", [dt.date(2026, 12, 28), dt.date(2027, 2, 1)])
def test_first_day_must_be_january_of_the_year(tmp_path, day):
    with pytest.raises(RY.Refused, match="FIRST_DAY"):
        RY.check(2027, Fake(tmp_path), day)


def test_limited_already_registered_is_resumed(tmp_path):
    """limited だけ先に登録し終えた(timed は years.py だけ外れて止まっている)状態から、timed を追いつかせる。"""
    env = Fake(tmp_path)
    env.limited_apply(2027, 60)
    env.calls.clear()
    assert env.check(None, [2026])["integrity"] == [f"SHA:{YREL}"]
    assert RY.apply(2027, env, DAY1)["outcome"] == "registered"
    assert "limited_apply" not in env.calls and "limited_check" not in env.calls
    assert env.check(None, [2026, 2027])["ok"]


def test_partial_limited_is_not_resumed(tmp_path):
    """limited が years.py だけ書いて止まった(lock は前のまま)なら、再開せず restore を求める。"""
    env = Fake(tmp_path, limited_mode="years_only")
    env.limited_apply(2027, 60)
    with pytest.raises(RY.Refused, match="LIMITED_PARTIAL"):
        RY.check(2027, env, DAY1)


def test_resume_refuses_other_mismatch(tmp_path):
    env = Fake(tmp_path)
    env.limited_apply(2027, 60)
    (tmp_path / "data26.bin").write_bytes(b"changed")  # years.py のほかにも外れている
    with pytest.raises(RY.Refused, match="CURRENT_DEPLOY_NOT_OK"):
        RY.check(2027, env, DAY1)


@pytest.mark.parametrize("mode", ["fail_clean", "fail_dirty"])
def test_limited_failure_leaves_everything_as_before_and_records(tmp_path, mode):
    env = Fake(tmp_path, limited_mode=mode)
    before = snap(env)
    with pytest.raises(RY.Refused, match="LIMITED_NOT_REGISTERED"):
        RY.apply(2027, env, DAY1)
    assert snap(env) == before and free(env.run_lock) and free(env.limited_run_lock)
    ln = env.lines[-1]  # limited が自分の台帳に書いた行の後始末として、配備が前のままであることを残す
    assert ln["kind"] == "timed_v1_register_year_refused" and ln["limited_lock_sha256"] == ln["previous_limited_lock_sha256"]


def test_limited_killed_midway_is_restored(tmp_path):
    env = Fake(tmp_path)
    before = snap(env)

    def killed(year, timeout):
        env.l_years.write_text(RY.limited_years_after(env.l_years.read_text(), year))  # years.py だけ書いたところで止まった
        raise TimeoutError("limited apply killed")
    env.limited_apply = killed
    with pytest.raises(RY.Refused, match="LIMITED_NOT_REGISTERED:TimeoutError"):
        RY.apply(2027, env, DAY1)
    assert snap(env) == before and free(env.limited_run_lock)


def test_new_lock_failure_falls_back_to_limited_new_timed_same(tmp_path):
    env = Fake(tmp_path, fail_years={(2026, 2027)})
    with pytest.raises(RY.Failed, match="fallback"):
        RY.apply(2027, env, DAY1)
    doc = json.loads(env.t_lock.read_bytes())
    assert sorted(doc["years"]) == ["2026"] and doc["files"][YREL] == RY.sha(env.l_years)  # limited の新しい years.py に合わせた今の年
    assert "ACTIVE = (2026, 2027,)" in env.l_years.read_text() and env.check(None, [2026])["ok"]
    assert env.lines[-1]["kind"] == "timed_v1_register_year_fallback" and "NEW_LOCK_CHECK" in env.lines[-1]["reason"]
    assert "fallback_written" in stages(env)


def test_rerun_after_fallback_registers(tmp_path):
    env = Fake(tmp_path, fail_years={(2026, 2027)})
    with pytest.raises(RY.Failed, match="fallback"):
        RY.apply(2027, env, DAY1)
    env.fail_years = set()  # 原因を直した
    env.calls.clear()
    assert RY.apply(2027, env, DAY1)["outcome"] == "registered" and "limited_apply" not in env.calls


def test_check_crash_after_limited_goes_to_fallback(tmp_path):
    env = Fake(tmp_path)
    orig = env.check

    def check(lock, golden):
        if lock is None and 2027 in golden:
            raise TimeoutError("check took too long")
        return orig(lock, golden)
    env.check = check
    with pytest.raises(RY.Failed, match="fallback"):
        RY.apply(2027, env, DAY1)
    assert sorted(json.loads(env.t_lock.read_bytes())["years"]) == ["2026"] and orig(None, [2026])["ok"]
    assert "TimeoutError" in env.lines[-1]["reason"]


@pytest.mark.parametrize("how", ["fail", "raise"])
def test_both_fail_rolls_back_bytes(tmp_path, how):
    env = Fake(tmp_path)
    before = snap(env)
    orig = env.check

    def check(lock, golden):  # limited を登録した後は、登録の前と同じバイトに戻るまで本番の lock の検査が通らない
        if lock is None and "limited_apply" in env.calls and snap(env) != before:
            if how == "raise":
                raise TimeoutError("check took too long")
            return {"ok": False, "integrity": ["GOLDEN_MISMATCH"]}
        return orig(lock, golden)
    env.check = check
    with pytest.raises(RY.Failed, match="rollback"):
        RY.apply(2027, env, DAY1)
    ln = env.lines[-1]
    assert snap(env) == before and ln["kind"] == "timed_v1_register_year_rollback"
    assert ln["reverted_limited_lock_sha256"] != ln["limited_lock_sha256"]  # limited の台帳の登録の行を打ち消す相手
    assert free(env.limited_run_lock)


def test_rollback_not_clean_stops_for_a_human(tmp_path):
    env = Fake(tmp_path)
    orig = env.check

    def check(lock, golden):
        if lock is None and "limited_apply" in env.calls:
            return {"ok": False, "integrity": ["GOLDEN_MISMATCH"]}
        return orig(lock, golden)
    env.check = check
    with pytest.raises(SystemExit, match="ROLLBACK_NOT_CLEAN"):
        RY.apply(2027, env, DAY1)
    assert stages(env)[-1] == "rollback_not_clean" and free(env.run_lock)


def test_unexpected_limited_years_content_rolls_back(tmp_path):
    env = Fake(tmp_path, limited_mode="odd_format")
    before = snap(env)
    with pytest.raises(RY.Failed, match="rollback"):
        RY.apply(2027, env, DAY1)
    assert snap(env) == before and "LIMITED_YEARS_NOT_AS_PREDICTED" in env.lines[-1]["reason"]


def test_restore_after_power_loss(tmp_path):
    """limited を登録し timed の lock を書いた直後に止まった(電源断)。原本の控えから restore で戻せる。"""
    env = Fake(tmp_path)
    before = snap(env)
    orig = env.check

    def check(lock, golden):
        if lock is None and 2027 in golden:
            raise KeyboardInterrupt  # 例外の処理も通らない停止の代わり
        return orig(lock, golden)
    env.check = check
    with pytest.raises(KeyboardInterrupt):
        RY.apply(2027, env, DAY1)
    assert snap(env) != before and stages(env)[-1] == "timed_new_written" and free(env.run_lock)
    env.check = orig
    w = sorted(env.work(2027).glob("*/stage.jsonl"))[-1].parent
    out = RY.restore(w, env)
    assert snap(env) == before and out == {"restored": str(w), "timed_check": True, "limited_integrity": [], "ledger": True}
    ln = env.lines[-1]  # limited が台帳に書いた登録の行を打ち消す
    assert ln["kind"] == "timed_v1_register_year_restored" and ln["reverted_limited_lock_sha256"] != ln["limited_lock_sha256"]
    assert ln["stages"][-1] == "timed_new_written"
    assert RY.apply(2027, env, DAY1)["outcome"] == "registered"  # 戻した後はやり直せる


def test_restore_refuses_decided_run(tmp_path):
    env = Fake(tmp_path)
    RY.apply(2027, env, DAY1)
    w = sorted(env.work(2027).glob("*/stage.jsonl"))[-1].parent
    with pytest.raises(RY.Refused, match="ALREADY_DECIDED"):
        RY.restore(w, env)


def test_ledger_failure_keeps_deploy_and_retries(tmp_path):
    env = Fake(tmp_path, ledger_mode="fail")
    res = RY.apply(2027, env, DAY1)
    assert res["outcome"] == "registered" and res["ledger"] is False
    assert len(list(env.work(2027).glob("*/pending_ledger.json"))) == 1
    assert sorted(json.loads(env.t_lock.read_bytes())["years"]) == ["2026", "2027"]
    env.ledger_mode = "ok"
    assert len(RY.ledger_retry(2027, env)) == 1 and not list(env.work(2027).glob("*/pending_ledger.json"))
    assert RY.ledger_retry(2027, env) == []  # 2 回目は何もしない


def test_ledger_retry_after_commit_without_push_does_not_duplicate(tmp_path):
    env = Fake(tmp_path, ledger_mode="commit_only")
    RY.apply(2027, env, DAY1)
    env.ledger_mode = "ok"
    RY.ledger_retry(2027, env)
    RY.ledger_retry(2027, env)
    assert len(env.local_ledger) == 1 and len(env.pushed) == 1


def test_real_ledger_pushes_only_when_line_is_already_local(tmp_path, monkeypatch):
    env = RY.Env(root=tmp_path, py=sys.executable)
    seen = []
    monkeypatch.setattr(env, "_git", lambda *a: seen.append(a) or subprocess.CompletedProcess(
        a, 0, json.dumps({"op_id": "abc:registered"}) + "\n" if a[0] == "show" else "", ""))
    monkeypatch.setattr(env, "_run", lambda *a, **k: pytest.fail("must not append twice"))
    assert env.ledger({"op_id": "abc:registered"}) is True
    assert seen[-1][:2] == ("push", "origin")


def test_pending_ledger_written_before_cycle(tmp_path):
    """監視の回や台帳で止まっても、送るべき行は置き場に残る(再送できる)。"""
    env = Fake(tmp_path)

    def cycle():
        assert list(env.work(2027).glob("*/pending_ledger.json"))
        raise RuntimeError("cycle crashed")
    env.cycle = cycle
    res = RY.apply(2027, env, DAY1)
    assert res["outcome"] == "registered" and res["state_refreshed"] is False and res["ledger"] is True


@pytest.mark.parametrize(("kw", "code"), [
    ({"at": dt.datetime(2027, 1, 3, 19, 30, tzinfo=JST)}, "OUTSIDE_WINDOW"),
    ({"at": dt.datetime(2027, 1, 3, 9, 0, tzinfo=JST)}, "OUTSIDE_WINDOW"),
    ({"raceday": True}, "RACE_DAY"),
])
def test_guards_refuse_without_changes(tmp_path, kw, code):
    env = Fake(tmp_path, **kw)
    before = snap(env)
    with pytest.raises(RY.Refused, match=code):
        RY.apply(2027, env, DAY1)
    assert snap(env) == before and env.calls == []


def test_window_rechecked_before_changes(tmp_path, monkeypatch):
    """事前の検査やロックの待ちで 18:30 を越えたら、変更に入らない。"""
    env = Fake(tmp_path, at=dt.datetime(2027, 1, 2, 18, 25, tzinfo=JST))
    before = snap(env)
    hold = RY._hold

    def slow_hold(e):
        f = hold(e)
        e.at = dt.datetime(2027, 1, 2, 18, 35, tzinfo=JST)
        return f
    monkeypatch.setattr(RY, "_hold", slow_hold)
    with pytest.raises(RY.Refused, match="OUTSIDE_WINDOW"):
        RY.apply(2027, env, DAY1)
    assert snap(env) == before and "limited_apply" not in env.calls and free(env.run_lock)


def test_budget_ends_before_eve_fetch(tmp_path):
    env = Fake(tmp_path, at=dt.datetime(2027, 1, 2, 18, 20, tzinfo=JST))
    assert RY._budget(env) == 30 * 60
    env.at = dt.datetime(2027, 1, 2, 18, 49, 30, tzinfo=JST)
    assert RY._budget(env) == 60


def test_refuses_registered_or_skipped_years(tmp_path):
    env = Fake(tmp_path)
    with pytest.raises(RY.Refused, match="NOT_NEXT_YEAR"):
        RY.check(2028, env, dt.date(2028, 1, 5))
    RY.apply(2027, env, DAY1)
    with pytest.raises(RY.Refused, match="ALREADY_REGISTERED"):
        RY.check(2027, env, DAY1)


def test_refuses_when_live_lock_would_change(tmp_path):
    env = Fake(tmp_path)
    (tmp_path / "data26.bin").write_bytes(b"changed")  # 今の lock を作り直すと別物になる(誰かが束縛のファイルを変えた)
    with pytest.raises(RY.Refused, match="CURRENT_DEPLOY_NOT_OK|LIVE_LOCK_DRIFT"):
        RY.check(2027, env, DAY1)


def test_refuses_when_deploy_changes_after_check(tmp_path, monkeypatch):
    env = Fake(tmp_path)
    before = snap(env)
    hold = RY._hold

    def hold_and_change(e):
        f = hold(e)
        e.l_lock.write_text(json.dumps({"files": {}}))  # 事前の検査の後に別の作業が limited の lock を変えた
        return f
    monkeypatch.setattr(RY, "_hold", hold_and_change)
    with pytest.raises(RY.Refused, match="DEPLOY_CHANGED_SINCE_CHECK"):
        RY.apply(2027, env, DAY1)
    assert env.t_lock.read_bytes() == before[0] and env.l_years.read_bytes() == before[2] and free(env.run_lock)


def test_busy_run_lock_refuses(tmp_path, monkeypatch):
    env = Fake(tmp_path)
    monkeypatch.setattr(RY, "LOCK_WAIT", dt.timedelta(seconds=0))
    env.run_lock.parent.mkdir(parents=True, exist_ok=True)
    with env.run_lock.open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with pytest.raises(RY.Refused, match="RUN_LOCK_BUSY"):
            RY.apply(2027, env, DAY1)
    assert "limited_apply" not in env.calls


def test_real_env_kills_process_group_on_timeout(tmp_path):
    """時間切れでは子だけでなく孫も止める(孫が後から lock を書き戻さない)。"""
    env = RY.Env(root=tmp_path, py=sys.executable)
    mark = tmp_path / "late.txt"
    (tmp_path / "grandchild.py").write_text(f"import time\ntime.sleep(3)\nopen({json.dumps(str(mark))}, 'w').write('x')\n")
    (tmp_path / "child.py").write_text("import subprocess, sys, time\n"
                                       f"subprocess.Popen([sys.executable, {json.dumps(str(tmp_path / 'grandchild.py'))}])\n"
                                       "time.sleep(30)\n")
    with pytest.raises(subprocess.TimeoutExpired):
        env._run([str(tmp_path / "child.py")], timeout=1)
    time.sleep(4)
    assert not mark.exists()


def test_limited_rewrite_matches_limited_tool():
    """limited の register_year.py の書き換えの式と同じであること(違えば予測した years.py の sha が外れる)。"""
    src = (RY.ROOT / "scripts/roi_loop/limited/register_year.py").read_text()
    assert 'f"ACTIVE = ({\', \'.join(map(str, years))},)"' in src
    assert r'r"^ACTIVE = \(([0-9, ]*)\)"' in src and "| {year})" in src
    assert RY.limited_years_after(YEARS_SRC, 2027) == YEARS_SRC.replace("ACTIVE = (2026,)", "ACTIVE = (2026, 2027,)")
    assert RY.limited_active(RY.limited_years_after(YEARS_SRC, 2027)) == [2026, 2027]


def test_limited_year_files_follow_limited_bundle():
    files = RY.Env().limited_year_files(2027)
    assert "docs/roi-loop-20261211/limited-v1-2027.json" in files
    assert any(f.startswith("artifacts/roi_loop/limited/v1-2027/models/") for f in files)
