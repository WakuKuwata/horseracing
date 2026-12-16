"""timed-v1 と limited-v1 の予測年を一緒に本番へ登録する(specs/211-timed-reference-display/rollover-2027.md §6)。

  training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py check 2027 --first-day 2027-01-04   # 事前の検査(配備は変えない)
  training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py apply 2027 --first-day 2027-01-04   # 登録
  training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py ledger 2027     # 送れていない台帳の行を送る(配備は変えない)
  training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py restore <作業の置き場>   # 途中で止まった回を登録の前のバイトに戻す

なぜ一緒か: limited の years.py は timed の lock に入っている。limited だけ年を足すと timed の整合が外れて表示が止まる。
手順(apply):
  1. 事前の検査(check): 今の配備が整合と golden に合格。limited の登録の条件(limited の register_year.py check)。
     新しい年の最初の判断日の過去走の検査(run.py history-check・設計 §4。年末の確定版 SED がそろっていること)。
     候補の lock を 2 つ作業の置き場に作る(新しい年を足したもの・今と同じ年のもの)。今と同じ年の候補は本番の lock と同じ、
     新しい年の候補は新しい年のファイルが増えるだけ、両方の候補で整合と golden が合格。limited が書き換える years.py の中身を
     同じ式で先に作り、その sha に置き換えた「登録の後の形」(after_new・after_same)を用意する。
     limited だけ先に登録済み(再開)のときは、limited の整合の合格と、limited の lock に新しい年の成果物が入っていることを求める。
  2. 時間の窓(11:00 に始まり 18:30 までに変更に入る・開催日でない日)だけ。timed の run.lock を握る(監視の回を止める)。
     事前の検査から配備が変わっていないこと。変更の前に 3 ファイルの原本と段階を作業の置き場に同期して書く(電源断の後に restore で戻せる)。
  3. limited の登録(limited 自身の register_year.py apply を別のプロセス群で・limited の run.lock・テスト・lock・台帳・失敗したら自分で戻す)。
     時間切れはプロセス群ごと止め、limited の run.lock を握って limited の 2 ファイルを原本に戻す。years.py が予測どおりの中身になったこと。
  4. 「登録の後の形」の候補を timed の lock にする → 整合と golden(全登録年)の合格。
  5. 4 が通らなければ(例外を含む)、limited は新しい年・timed は今の年のままの候補(事前に検査済み)にする(fallback)。
     それも通らなければ、limited の run.lock を握って 3 ファイルを登録の前のバイトに戻す(rollback)。どちらも台帳に残す。
  6. 台帳の行を先に作業の置き場へ書く(pending)。run.lock を放してから監視を 1 回回し、state の lock の世代が今の lock と同じか記録する。
     台帳は操作 ID で重複を避けて送る(手元にあれば push だけ)。失敗しても配備は戻さない(ledger で送り直す)。
lock の順は timed → limited(limited の子プロセスが limited の run.lock を自分で取るので、親は子の実行中に limited の lock を持たない)。
API は run.lock を取らない。途中の形は state の lock の世代の照合で弾かれる。既存の判断・精算の行は書き換えない。
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
WINDOW = (dt.time(11, 0), dt.time(18, 30))  # 朝の取得・予測の窓と、前日の取得(19:00〜)・判断(23:30〜)を避ける
DEADLINE = dt.time(18, 50)  # 変更の後の子プロセスの時間切れの上限(19:00 の前日の取得の前に終える)
LOCK_WAIT = dt.timedelta(minutes=15)
FIRST_YEAR = 2026
LEDGER_REF = "refs/heads/forward-v1-ledger"
KINDS = {"registered": "timed_v1_register_year", "fallback": "timed_v1_register_year_fallback",
         "rollback": "timed_v1_register_year_rollback", "refused_limited": "timed_v1_register_year_refused",
         "restored": "timed_v1_register_year_restored"}


class Refused(Exception):
    """登録しない(配備は登録の前のまま)。"""


class Failed(Exception):
    """登録の途中で失敗した(fallback か rollback をした後)。"""


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha(p: Path) -> str:
    return sha_bytes(p.read_bytes())


def lock_bytes(doc: dict) -> bytes:
    """run.py の _write_atomic と同じ書き方(同じ中身なら同じ sha)。"""
    return json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True, default=str).encode()


ACTIVE_RE = re.compile(r"^ACTIVE = \(([0-9, ]*)\)", flags=re.M)


def limited_active(src: str) -> list[int]:
    m = ACTIVE_RE.search(src)
    if m is None:
        raise Refused("LIMITED_ACTIVE_NOT_FOUND")
    return sorted(int(x) for x in m.group(1).replace(" ", "").split(",") if x)


def limited_years_after(src: str, year: int) -> str:
    """limited の register_year.py apply と同じ書き換え(登録の後の years.py)。実際の結果とバイトで照合する。"""
    m = ACTIVE_RE.search(src)
    years = sorted(set(limited_active(src)) | {year})
    return src[:m.start()] + f"ACTIVE = ({', '.join(map(str, years))},)" + src[m.end():]


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _put(path: Path, body: bytes) -> None:
    """原子的に置き換えて、ファイルと置き場を同期する。"""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _flock(path: Path, wait: dt.timedelta, code: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w")
    end = time.monotonic() + wait.total_seconds()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            if time.monotonic() > end:
                f.close()
                raise Refused(code) from None
            time.sleep(5)


def _unflock(f) -> None:
    fcntl.flock(f, fcntl.LOCK_UN)
    f.close()


@dataclass
class Env:
    """本番の場所と、外の命令の呼び方。テストは差し替える。"""
    root: Path = ROOT
    py: str = str(ROOT / "training/.venv/bin/python")
    log: list = field(default_factory=list)

    @property
    def timed(self) -> Path:
        return self.root / "scripts/roi_loop/timed_v1"

    @property
    def limited(self) -> Path:
        return self.root / "scripts/roi_loop/limited"

    @property
    def t_lock(self) -> Path:
        return self.timed / "lock.json"

    @property
    def l_lock(self) -> Path:
        return self.limited / "lock.json"

    @property
    def l_years(self) -> Path:
        return self.limited / "years.py"

    @property
    def run_lock(self) -> Path:
        return self.root / "artifacts/roi_loop/timed-v1/live/run.lock"

    @property
    def limited_run_lock(self) -> Path:
        return self.root / "artifacts/roi_loop/limited/run.lock"

    @property
    def state(self) -> Path:
        return self.root / "artifacts/roi_loop/timed-v1/live/state.json"

    def work(self, year: int) -> Path:
        return self.root / "artifacts/roi_loop/timed-v1/register" / str(year)

    def now(self) -> dt.datetime:
        return dt.datetime.now(JST)

    def _run(self, args: list[str], timeout: float = 3600) -> subprocess.CompletedProcess:
        """別のプロセス群で走らせ、時間切れなら群ごと止める(孫のプロセスが後から書くのを防ぐ)。"""
        p = subprocess.Popen([self.py, *args], cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        try:
            out, err = p.communicate(timeout=max(timeout, 1))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            self.log.append({"cmd": args[:3], "rc": "timeout"})
            raise
        self.log.append({"cmd": args[:3], "rc": p.returncode, "out": out[-400:], "err": err[-400:]})
        return subprocess.CompletedProcess(args, p.returncode, out, err)

    @staticmethod
    def _last_json(r: subprocess.CompletedProcess, code: str) -> dict:
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"ok": False, "integrity": [f"{code}:{r.stderr[-200:]}"], "problems": [f"{code}:{r.stderr[-200:]}"]}

    # --- 外の命令 ---
    def limited_check(self, year: int) -> dict:
        return self._last_json(self._run([str(self.limited / "register_year.py"), "check", str(year)]), "LIMITED_CHECK_OUTPUT")

    def limited_apply(self, year: int, timeout: float) -> tuple[bool, str]:
        r = self._run([str(self.limited / "register_year.py"), "apply", str(year)], timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr)[-500:]

    def limited_integrity(self) -> list[str]:
        r = self._run(["-c", "import sys; sys.path.insert(0, 'scripts/roi_loop/limited'); import run, json; "
                             "print(json.dumps(run.integrity()))"])
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return [f"LIMITED_INTEGRITY_OUTPUT:{r.stderr[-200:]}"]

    def limited_year_files(self, year: int) -> list[str]:
        """limited の lock に入るはずの、その年の成果物(years.py の Bundle の定義から)。"""
        spec = importlib.util.spec_from_file_location("_limited_years_for_register", self.limited / "years.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        return sorted(str(p.relative_to(self.root)) for p in m.Bundle(year, self.root).runtime_files())

    def lock_to(self, path: Path, years: list[int]) -> None:
        r = self._run([str(self.timed / "run.py"), "lock-to", str(path), ",".join(map(str, years))])
        if r.returncode:
            raise Refused(f"LOCK_TO_FAILED:{years}:{r.stderr[-300:]}")

    def check(self, lock: Path | None, golden: list[int]) -> dict:
        args = [str(self.timed / "run.py"), "check"] + ([str(lock)] if lock else []) + ["--golden", ",".join(map(str, golden))]
        return self._last_json(self._run(args), "CHECK_OUTPUT")

    def history_check(self, day: dt.date, broot: Path) -> dict:
        r = self._run([str(self.timed / "run.py"), "history-check", day.isoformat(), str(broot)])
        out = self._last_json(r, "HISTORY_CHECK_OUTPUT")
        return {**out, "ok": bool(out.get("ok")) and r.returncode == 0}

    def cycle(self) -> int:
        return self._run([str(self.timed / "run.py"), "cycle"], timeout=900).returncode

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, timeout=300)

    def ledger(self, line: dict) -> bool:
        """操作 ID で重複を避ける: 手元の台帳の枝に同じ ID があれば push だけ、無ければ追記して push。"""
        have = self._git("show", f"{LEDGER_REF}:ledger.jsonl")
        if have.returncode == 0 and any(json.loads(x).get("op_id") == line["op_id"] for x in have.stdout.splitlines() if x.strip()):
            return self._git("push", "origin", f"{LEDGER_REF}:{LEDGER_REF}").returncode == 0
        r = self._run(["scripts/roi_loop/forward/ledger.py", "append", "ledger.jsonl", json.dumps(line, ensure_ascii=False), "--push"])
        return r.returncode == 0

    def race_day(self, day: dt.date) -> bool:
        """DB にその日のレースがあるか。読めなければ開催日とみなす(登録しない)。"""
        try:
            import psycopg
            sys.path.insert(0, str(self.root / "scripts/roi_loop/forward"))
            import settle as ST
            with psycopg.connect(ST.DSN) as con, con.cursor() as cur:
                cur.execute("select count(*) from races where race_date = %s", (day,))
                return cur.fetchone()[0] > 0
        except Exception:  # noqa: BLE001
            return True


def timed_years(doc: dict) -> list[int]:
    return sorted(int(y) for y in doc["years"])


def _changed(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def _new_work(env: Env, year: int) -> Path:
    env.work(year).mkdir(parents=True, exist_ok=True)
    stamp, n = env.now().strftime("%Y%m%dT%H%M%S"), 0
    while True:  # 回ごとに別の置き場(前の回の候補・結果は残す)
        w = env.work(year) / f"{stamp}-{n}"
        try:
            w.mkdir()
            return w
        except FileExistsError:
            n += 1


def _stage(w: Path, env: Env, name: str, **info) -> None:
    """段階を同期して追記する(電源断の後に、どこまで進んだかを restore と人が読む)。"""
    with (w / "stage.jsonl").open("a") as f:
        f.write(json.dumps({"at": env.now().isoformat(timespec="seconds"), "stage": name, **info}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir(w)


# ---------- 事前の検査 ----------
def check(year: int, env: Env, first_day: dt.date) -> dict:
    """配備は変えない。作業の置き場(artifacts/roi_loop/timed-v1/register/<年>/)に候補の lock と計画を書く。"""
    if year <= FIRST_YEAR:
        raise Refused(f"YEAR:{year}")
    if first_day.year != year or first_day.month != 1:
        raise Refused(f"FIRST_DAY:{first_day}")
    t0, l0, y0 = env.t_lock.read_bytes(), env.l_lock.read_bytes(), env.l_years.read_bytes()
    live = json.loads(t0)
    t_years = timed_years(live)
    l_active = limited_active(y0.decode())
    if year in t_years:
        raise Refused(f"ALREADY_REGISTERED:{year}")
    if max(t_years) != year - 1:
        raise Refused(f"NOT_NEXT_YEAR:{t_years}")
    plan = {"year": year, "first_day": first_day.isoformat(), "planned_at": env.now().isoformat(timespec="seconds"),
            "timed_years": t_years, "limited_active": l_active,
            "live": {"timed_lock_sha256": sha_bytes(t0), "limited_lock_sha256": sha_bytes(l0), "limited_years_sha256": sha_bytes(y0)}}
    yrel = str(env.l_years.relative_to(env.root))
    resume = year in l_active  # limited だけ先に登録された(timed は years.py の sha だけ外れて止まっている)
    cur = env.check(None, t_years)
    if resume:
        if not cur.get("ok") and cur.get("integrity") != [f"SHA:{yrel}"]:
            raise Refused(f"CURRENT_DEPLOY_NOT_OK:{cur}")
        li = env.limited_integrity()
        files = json.loads(l0).get("files", {})
        missing = [f for f in env.limited_year_files(year) if f not in files]
        if li or missing:  # years.py だけ書いて止まった等。restore で戻してからやり直す
            raise Refused(f"LIMITED_PARTIAL:integrity={li[:3]}:missing={missing[:3]}")
    elif not cur.get("ok"):
        raise Refused(f"CURRENT_DEPLOY_NOT_OK:{cur}")
    if not resume:
        lc = env.limited_check(year)
        if not lc.get("ok"):
            raise Refused(f"LIMITED_CHECK:{lc.get('problems')}")
        y_after = limited_years_after(y0.decode(), year).encode()
    else:
        y_after = y0
    plan["limited_needs_register"] = not resume
    plan["limited_years_after_sha256"] = sha_bytes(y_after)
    w = _new_work(env, year)
    hc = env.history_check(first_day, w / "history")  # 設計 §4: 年末の確定版 SED がそろい、DB の出走馬と馬単位で一致
    plan["history_check"] = {k: hc.get(k) for k in ("ok", "day", "sed_day", "reasons", "db_sha256")}
    if not hc.get("ok"):
        raise Refused(f"HISTORY_CHECK:{hc.get('reasons')}")
    new, same = w / "candidate_new.json", w / "candidate_same.json"
    env.lock_to(new, t_years + [year])
    env.lock_to(same, t_years)
    dn, ds = json.loads(new.read_bytes()), json.loads(same.read_bytes())
    drift = _changed(ds["files"], live["files"])
    if drift not in ([], [yrel] if resume else []) or {k: v for k, v in ds.items() if k != "files"} != {k: v for k, v in live.items() if k != "files"}:
        raise Refused(f"LIVE_LOCK_DRIFT:{drift[:5]}")  # 今の lock を作り直すと別物になる(登録の後の years.py の sha のほかは)
    if dn["modules"] != ds["modules"] or dn["sex_codes"] != ds["sex_codes"]:
        raise Refused("CANDIDATE_MODULES_DIFFER")
    if {k: v for k, v in dn["years"].items() if k != str(year)} != ds["years"] or str(year) not in dn["years"]:
        raise Refused("CANDIDATE_YEARS")
    extra = _changed(ds["files"], dn["files"])
    if any(k in ds["files"] for k in extra):  # 新しい年は足すだけ(既存のファイルの sha は変わらない)
        raise Refused(f"CANDIDATE_CHANGES_EXISTING:{[k for k in extra if k in ds['files']][:5]}")
    for name, path, years in (("new", new, t_years + [year]), ("same", same, t_years)):
        c = env.check(path, years)
        if not c.get("ok"):
            raise Refused(f"CANDIDATE_CHECK:{name}:{c}")
    if yrel not in dn["files"]:
        raise Refused("LIMITED_YEARS_NOT_IN_TIMED_LOCK")
    after_new = {**dn, "files": {**dn["files"], yrel: plan["limited_years_after_sha256"]}}
    after_same = {**ds, "files": {**ds["files"], yrel: plan["limited_years_after_sha256"]}}
    (w / "after_new.json").write_bytes(lock_bytes(after_new))
    (w / "after_same.json").write_bytes(lock_bytes(after_same))
    (w / "limited_years_after.py").write_bytes(y_after)
    plan.update(work=str(w.relative_to(env.root)), added_files=extra, new_year=dn["years"][str(year)],
                after_new_sha256=sha(w / "after_new.json"), after_same_sha256=sha(w / "after_same.json"))
    (w / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return plan


# ---------- 登録 ----------
def _hold(env: Env):
    return _flock(env.run_lock, LOCK_WAIT, "RUN_LOCK_BUSY")


def _guard(env: Env) -> None:
    now = env.now()
    if not (WINDOW[0] <= now.time() < WINDOW[1]):
        raise Refused(f"OUTSIDE_WINDOW:{now.time().isoformat(timespec='minutes')}")
    if env.race_day(now.date()):
        raise Refused(f"RACE_DAY:{now.date()}")


def _budget(env: Env) -> float:
    now = env.now()
    return max(60.0, (dt.datetime.combine(now.date(), DEADLINE, JST) - now).total_seconds())


def _journal(w: Path, env: Env, t0: bytes, l0: bytes, y0: bytes) -> None:
    """変更の前に原本を同期して残す(restore の元)。"""
    j = w / "journal"
    j.mkdir()
    for name, body in (("timed_lock.json", t0), ("limited_lock.json", l0), ("limited_years.py", y0)):
        _put(j / name, body)
    _fsync_dir(w)
    _stage(w, env, "journaled")


def _restore_limited(env: Env, l0: bytes, y0: bytes) -> None:
    """limited の run.lock を握って limited の 2 ファイルを原本に戻す(limited の回が途中の形を読まないように)。"""
    f = _flock(env.limited_run_lock, LOCK_WAIT, "LIMITED_RUN_LOCK_BUSY")
    try:
        if env.l_years.read_bytes() != y0:
            _put(env.l_years, y0)
        if env.l_lock.read_bytes() != l0:
            _put(env.l_lock, l0)
    finally:
        _unflock(f)


def apply(year: int, env: Env, first_day: dt.date) -> dict:
    _guard(env)
    plan = check(year, env, first_day)
    w = env.root / plan["work"]
    f = _hold(env)
    outcome, why, extra = None, None, {}
    try:
        t0, l0, y0 = env.t_lock.read_bytes(), env.l_lock.read_bytes(), env.l_years.read_bytes()
        live = {"timed_lock_sha256": sha_bytes(t0), "limited_lock_sha256": sha_bytes(l0), "limited_years_sha256": sha_bytes(y0)}
        if live != plan["live"]:
            raise Refused(f"DEPLOY_CHANGED_SINCE_CHECK:{_changed(live, plan['live'])}")
        _guard(env)  # 検査やロックの待ちで窓を越えていないか(変更に入る直前)
        _journal(w, env, t0, l0, y0)
        if plan["limited_needs_register"]:
            _stage(w, env, "limited_applying")
            try:
                ok, out = env.limited_apply(year, _budget(env))
            except Exception as e:  # noqa: BLE001  時間切れで止めた等(limited が途中で書いたものは戻す)
                ok, out = False, f"{type(e).__name__}:{e}"
            if not ok:
                if env.l_years.read_bytes() != y0 or env.l_lock.read_bytes() != l0:
                    _restore_limited(env, l0, y0)
                _stage(w, env, "limited_refused", reason=out[-300:])
                outcome, why = "refused_limited", f"LIMITED_NOT_REGISTERED:{out[-300:]}"
        if outcome is None:
            _stage(w, env, "limited_done")
            try:
                if sha(env.l_years) != plan["limited_years_after_sha256"]:
                    raise Failed("LIMITED_YEARS_NOT_AS_PREDICTED")
                _put(env.t_lock, (w / "after_new.json").read_bytes())
                _stage(w, env, "timed_new_written")
                c = env.check(None, plan["timed_years"] + [year])
                if not c.get("ok"):
                    raise Failed(f"NEW_LOCK_CHECK:{c}")
                outcome = "registered"
            except Exception as e:  # noqa: BLE001  検査の時間切れなども、limited を登録した後なら戻し先へ
                why = str(e) if isinstance(e, Failed) else f"{type(e).__name__}:{e}"
                outcome, extra = _fallback(year, env, plan, w, t0, l0, y0)
    finally:
        _unflock(f)
    return _finish(year, env, plan, w, outcome, why, extra)


def _fallback(year: int, env: Env, plan: dict, w: Path, t0: bytes, l0: bytes, y0: bytes) -> tuple[str, dict]:
    """新しい年の timed の lock が通らなかった: limited は新しい年のまま、timed は今の年(検査済みの候補)。
    それも通らなければ(例外を含む) 3 ファイルを登録の前のバイトに戻す。"""
    try:
        if sha(env.l_years) == plan["limited_years_after_sha256"]:
            _put(env.t_lock, (w / "after_same.json").read_bytes())
            _stage(w, env, "fallback_written")
            if env.check(None, plan["timed_years"]).get("ok"):
                return "fallback", {}
    except Exception as e:  # noqa: BLE001
        _stage(w, env, "fallback_error", reason=f"{type(e).__name__}:{e}"[:300])
    reverted = sha(env.l_lock) if env.l_lock.read_bytes() != l0 else None  # limited が登録して台帳に書いた lock の世代
    _restore_limited(env, l0, y0)
    _put(env.t_lock, t0)
    _stage(w, env, "rolled_back")
    try:
        c, li = env.check(None, plan["timed_years"]), env.limited_integrity()
    except Exception as e:  # noqa: BLE001
        c, li = {"ok": False, "integrity": [f"{type(e).__name__}"]}, ["NOT_CHECKED"]
    if not c.get("ok") or li:
        _stage(w, env, "rollback_not_clean", timed=c, limited=li)
        raise SystemExit(f"ROLLBACK_NOT_CLEAN:timed={c}:limited={li}:work={w}")  # 人が見る(表示は整合で止まったまま)
    return "rollback", {"reverted_limited_lock_sha256": reverted}


def _finish(year: int, env: Env, plan: dict, w: Path, outcome: str, why: str | None, extra: dict) -> dict:
    """台帳の行を先に置き場へ書き(pending)、監視を 1 回回してから送る。"""
    line = {"at": env.now().isoformat(timespec="seconds"), "kind": KINDS[outcome], "op_id": f"{sha(w / 'plan.json')[:16]}:{outcome}",
            "year": year, "timed_lock_sha256": sha(env.t_lock), "previous_timed_lock_sha256": plan["live"]["timed_lock_sha256"],
            "limited_lock_sha256": sha(env.l_lock), "previous_limited_lock_sha256": plan["live"]["limited_lock_sha256"],
            "timed_years": timed_years(json.loads(env.t_lock.read_bytes())), "limited_active": limited_active(env.l_years.read_text()),
            "manifest_sha256": plan["new_year"]["manifest_sha256"], "rule": plan["new_year"]["rule"], "stop_rule": "integrity_only",
            "plan_sha256": sha(w / "plan.json"), **{k: v for k, v in extra.items() if v is not None}}
    if why:
        line["reason"] = why[:300]
    _put(w / "pending_ledger.json", (json.dumps(line, ensure_ascii=False) + "\n").encode())
    _stage(w, env, "decided", outcome=outcome)
    try:
        rc = env.cycle()  # state に今の lock の世代を入れる(それまで API は lock_changed)
    except Exception as e:  # noqa: BLE001
        rc = f"{type(e).__name__}"
    try:
        st = json.loads(env.state.read_text()).get("lock_sha256")
    except (OSError, ValueError):
        st = None
    refreshed = st == line["timed_lock_sha256"]
    try:
        pushed = env.ledger(line)
    except Exception:  # noqa: BLE001
        pushed = False
    if pushed:
        os.replace(w / "pending_ledger.json", w / "ledger_done.json")
    _stage(w, env, "done", cycle_rc=rc, state_refreshed=refreshed, ledger=pushed)
    (w / "result.json").write_text(json.dumps({**line, "cycle_rc": rc, "state_refreshed": refreshed, "ledger": pushed, "log": env.log},
                                              ensure_ascii=False, indent=1, default=str) + "\n")
    res = {"outcome": outcome, "ledger": pushed, "state_refreshed": refreshed, **{k: line[k] for k in ("timed_years", "limited_active")}}
    if outcome == "refused_limited":
        raise Refused(f"{why} {json.dumps(res, ensure_ascii=False)}")
    if outcome != "registered":
        raise Failed(json.dumps(res, ensure_ascii=False) + f" reason={why}")
    return res


def ledger_retry(year: int, env: Env) -> list[str]:
    """送れていない行を送る(操作 ID で重複を避けるので、何度呼んでもよい)。"""
    done = []
    for p in sorted(env.work(year).glob("*/pending_ledger.json")):
        if env.ledger(json.loads(p.read_text())):
            os.replace(p, p.with_name("ledger_done.json"))
            done.append(str(p.parent.name))
    return done


def restore(w: Path, env: Env, force: bool = False) -> dict:
    """途中で止まった回(電源断・強制終了)を登録の前のバイトに戻す。両方の run.lock を timed → limited の順で握る。
    登録・戻し先で終わった回(decided)は force のときだけ。"""
    stages = [json.loads(x)["stage"] for x in (w / "stage.jsonl").read_text().splitlines() if x.strip()]
    if "decided" in stages and not force:
        raise Refused(f"ALREADY_DECIDED:{stages[-1]}")
    j = w / "journal"
    t0, l0, y0 = (j / "timed_lock.json").read_bytes(), (j / "limited_lock.json").read_bytes(), (j / "limited_years.py").read_bytes()
    f = _hold(env)
    try:
        reverted = {"reverted_limited_lock_sha256": sha(env.l_lock) if env.l_lock.read_bytes() != l0 else None,
                    "reverted_timed_lock_sha256": sha(env.t_lock) if env.t_lock.read_bytes() != t0 else None}
        _restore_limited(env, l0, y0)
        _put(env.t_lock, t0)
        _stage(w, env, "restored")
    finally:
        _unflock(f)
    c, li = env.check(None, timed_years(json.loads(t0))), env.limited_integrity()
    plan = json.loads((w / "plan.json").read_text())
    line = {"at": env.now().isoformat(timespec="seconds"), "kind": KINDS["restored"], "op_id": f"{sha(w / 'plan.json')[:16]}:restored",
            "year": plan["year"], "timed_lock_sha256": sha(env.t_lock), "limited_lock_sha256": sha(env.l_lock),
            "stages": stages, "plan_sha256": sha(w / "plan.json"), **{k: v for k, v in reverted.items() if v is not None}}
    _put(w / "pending_ledger.json", (json.dumps(line, ensure_ascii=False) + "\n").encode())  # limited の台帳に残った登録の行を打ち消す
    try:
        pushed = env.ledger(line)
    except Exception:  # noqa: BLE001
        pushed = False
    if pushed:
        os.replace(w / "pending_ledger.json", w / "ledger_done.json")
    return {"restored": str(w), "timed_check": c.get("ok"), "limited_integrity": li, "ledger": pushed}


def _first_day(argv: list[str]) -> dt.date:
    if "--first-day" not in argv:
        raise SystemExit("--first-day YYYY-MM-DD が要る(新しい年の最初の判断日・過去走の検査に使う)")
    return dt.date.fromisoformat(argv[argv.index("--first-day") + 1])


if __name__ == "__main__":
    cmd = sys.argv[1]
    e = Env()
    try:
        if cmd == "check":
            print(json.dumps(check(int(sys.argv[2]), e, _first_day(sys.argv)), ensure_ascii=False, default=str))
        elif cmd == "apply":
            print(json.dumps(apply(int(sys.argv[2]), e, _first_day(sys.argv)), ensure_ascii=False, default=str))
        elif cmd == "ledger":
            print(json.dumps({"appended": ledger_retry(int(sys.argv[2]), e)}))
        elif cmd == "restore":
            print(json.dumps(restore(Path(sys.argv[2]).resolve(), e, force="--force" in sys.argv), ensure_ascii=False))
        else:
            raise SystemExit(__doc__)
    except Refused as ex:
        raise SystemExit(f"REFUSED:{ex}") from None
    except Failed as ex:
        raise SystemExit(f"FAILED:{ex}") from None
