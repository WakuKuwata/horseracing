"""timed-v1 の年替わりのパッチ(specs/211-timed-reference-display/rollover-2027-code.patch)を本番に当てる(2026-12-15 作成)。

  training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py check     # 条件と今の表示の控え(何も変えない)
  training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py apply     # 当てる(12-21〜24・11:00〜18:30・非開催日)
  training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py revert <作業の置き場>   # 当てる前のバイトに戻す(いつでも)
  training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py ledger    # 送れていない台帳の行を送る(op_id で重複しない)

2026-12-16 Codex の指摘で直したこと: 日付(12-21〜24)と開始の締切 17:30 を run.lock の後にもう一度・適用と戻しの全体を
deploy.lock で 1 つずつ・テストの時間切れなど例外でも戻す・表示は新しい項目の値まで決める(年・規則・picks は前の pick と精算から)・
新しい API が応答していること(predict_year がある)・戻すのは今のファイルがこの操作の原本か当てた後のときだけ・
計画と控えは親ディレクトリまで同期・台帳は送る前に pending を書き op_id で重複しない・成功の後に戻したら取り消しの行。

apply の順(rollover-2027.md §5.1):
  1. 条件: 時間の窓・開催日でない・パッチの sha・`git apply --check`・今の配備の整合(パッチ前の run.py の integrity が空)。
  2. 控え: 表示の控え(API の /timed/decisions を live にある日と今日・明日の分)、11 ファイルと lock.json・state.json の原本(同期して書く)。
     パッチを当てた後に各ファイルがなるはずの sha は、原本の写しに一時の置き場でパッチを当てて先に求める。
  3. timed の run.lock を握って: パッチを当てる → 各ファイルの sha が予定どおり → `run.py lock-to <置き場> 2026` で lock の候補を作り
     原子的に置き換える(`run.py lock` は自分で run.lock を取りにいくので、握ったままでは使えない) → `run.py check --golden 2026`。
     どこかで失敗したら、run.lock を握ったまま原本に戻す。
  4. 単体テスト(run 側・API・画面)。失敗したら戻す。
  5. 監視を 1 回回す → state の lock の世代が新しい lock と同じ・整合が空。
  6. API を再起動(scripts/stack.sh restart api)→ 表示の控えと比べる: 前にあった項目はすべて同じ値(heartbeat だけ除く)。
     増えてよいのは新しい項目(predict_year・rule・picks・選んだ馬ごとの精算)だけ。違えば戻して API を再起動する。
  7. 台帳(timed_v1_relock)。失敗しても配備は戻さない(pending に残す)。
画面(vite の開発サーバー)はファイルの変更で自動で新しくなる。新しい画面は前の API の応答も読める(picks が無ければ pick を使う)。
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
WINDOW = (dt.time(11, 0), dt.time(17, 30))  # 始めてよい時刻(テスト・監視の回・API 再起動・戻しまで 18:30 に収める)
DATES = (dt.date(2026, 12, 21), dt.date(2026, 12, 24))  # U3: 当ててよい日(戻すのはいつでもよい)
LEDGER_REF = "refs/heads/forward-v1-ledger"
PATCH = "specs/211-timed-reference-display/rollover-2027-code.patch"
PATCH_SHA = "e040dd920a38a828772a8d5747e438d6b1129f6f004f1f15da4829070449196d"
FILES = ["api/src/horseracing_api/timed.py", "api/tests/unit/test_timed.py", "api/tests/unit/timed_rule_vectors.json",
         "front/src/api/timed.ts", "front/src/pages/TimedPage.test.tsx", "front/src/pages/TimedPage.tsx",
         "scripts/roi_loop/limited/test_limited.py", "scripts/roi_loop/timed_v1/run.py", "scripts/roi_loop/timed_v1/test_run.py",
         "scripts/roi_loop/timed_v1/register_year.py", "scripts/roi_loop/timed_v1/test_register_year.py"]
LOCK = "scripts/roi_loop/timed_v1/lock.json"
STATE = "artifacts/roi_loop/timed-v1/live/state.json"
NEW_KEYS = {"predict_year", "rule", "picks", "settlement"}  # パッチで応答に増える項目
IGNORE = {"heartbeat"}


class Refused(Exception):
    """当てない(何も変えていない)。"""


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _put(path: Path, body: bytes) -> None:
    """同期して書き、名前の置き換えも親ディレクトリごと同期する(電源断の後も控え・計画が残る)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _put_json(path: Path, value) -> None:
    _put(path, (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode())


def expected_display(pre: dict, post: dict, rule: dict) -> list[str]:
    """新しい項目の値まで決める: 年は 2026・規則は lock の 2026 年の規則・picks は前の pick(と前の精算)だけ。
    前の pick と精算から組み立てた形と違えば(空の picks・違う馬・違う精算)違いとして返す。"""
    bad = []
    if "predict_year" not in post:
        return ["/predict_year:missing(old API still serving?)"]
    if post.get("predict_year") != 2026 or post.get("rule") != rule:
        bad.append(f"/year_rule:{post.get('predict_year')}:{post.get('rule')}")
    pr = {r["race_id"]: r for r in pre.get("races") or []}
    for i, r in enumerate(post.get("races") or []):
        old = pr.get(r.get("race_id"))
        if old is None:
            continue  # レースの増減は contained が見る
        want = [] if old.get("pick") is None else [{**old["pick"], "settlement": old.get("settlement")}]
        if r.get("picks") != want:
            bad.append(f"/races[{i}]/picks:{len(r.get('picks') or [])}!={len(want)}")
        if r.get("pick") != (want[0] if want else None):
            bad.append(f"/races[{i}]/pick")
    return bad


def contained(pre, post, path: str = "") -> list[str]:
    """前の応答の項目がすべて後の応答に同じ値であるか(heartbeat は除く)。後に増えてよいのは NEW_KEYS だけ。違う場所の一覧を返す。"""
    if isinstance(pre, dict) and isinstance(post, dict):
        bad = [f"{path}/{k}:missing" for k in pre if k not in post and k not in IGNORE]
        bad += [f"{path}/{k}:added" for k in post if k not in pre and k not in NEW_KEYS]
        for k in pre:
            if k in post and k not in IGNORE:
                bad += contained(pre[k], post[k], f"{path}/{k}")
        return bad
    if isinstance(pre, list) and isinstance(post, list):
        if len(pre) != len(post):
            return [f"{path}:len {len(pre)}!={len(post)}"]
        return [x for i, (a, b) in enumerate(zip(pre, post)) for x in contained(a, b, f"{path}[{i}]")]
    return [] if pre == post else [f"{path}:{str(pre)[:60]}!={str(post)[:60]}"]


@dataclass
class Env:
    root: Path = ROOT
    py: str = str(ROOT / "training/.venv/bin/python")
    base: str = "http://127.0.0.1:8000/api/v1"
    log: list = field(default_factory=list)

    @property
    def run_lock(self) -> Path:
        return self.root / "artifacts/roi_loop/timed-v1/live/run.lock"

    @property
    def live(self) -> Path:
        return self.root / "artifacts/roi_loop/timed-v1/live"

    def now(self) -> dt.datetime:
        return dt.datetime.now(JST)

    def run(self, args: list[str], timeout: int = 1800, cwd: Path | None = None) -> subprocess.CompletedProcess:
        r = subprocess.run(args, cwd=cwd or self.root, capture_output=True, text=True, timeout=timeout)
        self.log.append({"cmd": args[:4], "rc": r.returncode, "out": r.stdout[-300:], "err": r.stderr[-300:]})
        return r

    def race_day(self, day: dt.date) -> bool:
        try:
            import psycopg
            sys.path.insert(0, str(self.root / "scripts/roi_loop/forward"))
            import settle as ST
            with psycopg.connect(ST.DSN) as con, con.cursor() as cur:
                cur.execute("select count(*) from races where race_date = %s", (day,))
                return cur.fetchone()[0] > 0
        except Exception:  # noqa: BLE001
            return True

    def integrity(self) -> list[str]:
        r = self.run([self.py, "-c", "import sys; sys.path.insert(0, 'scripts/roi_loop/timed_v1'); import run, json; "
                                     "print(json.dumps(run.integrity()))"])
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return [f"INTEGRITY_OUTPUT:{r.stderr[-200:]}"]

    def api_get(self, day: dt.date) -> dict:
        with urllib.request.urlopen(f"{self.base}/timed/decisions?date={day.isoformat()}", timeout=60) as r:
            return json.loads(r.read())

    def restart_api(self) -> bool:
        r = self.run(["bash", "scripts/stack.sh", "restart", "api"], timeout=300)
        end = time.monotonic() + 180
        while time.monotonic() < end:
            try:
                self.api_get(self.now().date())
                return r.returncode == 0
            except Exception:  # noqa: BLE001
                time.sleep(3)
        return False

    def tests(self) -> list[str]:
        """パッチの単体テスト。落ちた組の名前を返す。"""
        bad = []
        r = self.run([self.py, "-m", "pytest", "scripts/roi_loop/timed_v1/test_run.py", "scripts/roi_loop/timed_v1/test_register_year.py",
                      "scripts/roi_loop/limited/test_limited.py", "-q", "-p", "no:cacheprovider"])
        bad += [] if r.returncode == 0 else ["run"]
        r = self.run([str(self.root / "api/.venv/bin/python"), "-m", "pytest", "tests/unit/test_timed.py", "-q", "-p", "no:cacheprovider"],
                     cwd=self.root / "api")
        bad += [] if r.returncode == 0 else ["api"]
        r = self.run(["npx", "vitest", "run", "src/pages/TimedPage.test.tsx"], cwd=self.root / "front", timeout=600)
        bad += [] if r.returncode == 0 else ["front"]
        r = self.run(["npx", "tsc", "--noEmit", "-p", "."], cwd=self.root / "front", timeout=600)
        bad += [] if r.returncode == 0 else ["tsc"]
        return bad

    def ledger(self, line: dict) -> bool:
        """操作 ID で重複を避ける: 手元の台帳の枝に同じ ID があれば push だけ、無ければ追記して push。"""
        have = self.run(["git", "show", f"{LEDGER_REF}:ledger.jsonl"])
        if have.returncode == 0 and any(json.loads(x).get("op_id") == line["op_id"] for x in have.stdout.splitlines() if x.strip()):
            return self.run(["git", "push", "origin", f"{LEDGER_REF}:{LEDGER_REF}"]).returncode == 0
        r = self.run([self.py, "scripts/roi_loop/forward/ledger.py", "append", "ledger.jsonl", json.dumps(line, ensure_ascii=False), "--push"])
        return r.returncode == 0

    @property
    def deploy_lock(self) -> Path:
        return self.root / "artifacts/roi_loop/timed-v1/patch-apply/deploy.lock"


def _days(env: Env) -> list[dt.date]:
    today = env.now().date()
    days = {today, today + dt.timedelta(days=1)}
    for p in env.live.iterdir():
        try:
            days.add(dt.date.fromisoformat(p.name))
        except ValueError:
            pass
    return sorted(days)


def _expected(env: Env, patch: Path) -> dict[str, str]:
    """原本の写しに一時の置き場でパッチを当て、当てた後の各ファイルの sha を求める。"""
    with tempfile.TemporaryDirectory() as d:
        for f in FILES:
            src = env.root / f
            if src.exists():
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, Path(d) / f)
        r = env.run(["git", "apply", str(patch)], cwd=Path(d))
        if r.returncode:
            raise Refused(f"PATCH_DRY_APPLY:{r.stderr[-200:]}")
        return {f: sha_bytes((Path(d) / f).read_bytes()) for f in FILES}


def _guard(env: Env) -> None:
    now = env.now()
    if not DATES[0] <= now.date() <= DATES[1]:
        raise Refused(f"OUTSIDE_DATES:{now.date()}")
    if not (WINDOW[0] <= now.time() < WINDOW[1]):
        raise Refused(f"OUTSIDE_WINDOW:{now.time().isoformat(timespec='minutes')}")
    if env.race_day(now.date()):
        raise Refused(f"RACE_DAY:{now.date()}")


def check(env: Env, guard: bool = True) -> dict:
    now = env.now()
    if guard:
        _guard(env)
    patch = env.root / PATCH
    if sha_bytes(patch.read_bytes()) != PATCH_SHA:
        raise Refused("PATCH_SHA")
    r = env.run(["git", "apply", "--check", str(patch)])
    if r.returncode:
        raise Refused(f"PATCH_DOES_NOT_APPLY:{r.stderr[-300:]}")
    lock = json.loads((env.root / LOCK).read_text())
    if "years" in lock:
        raise Refused("ALREADY_APPLIED")  # lock が新しい形
    bad = env.integrity()
    if bad:
        raise Refused(f"CURRENT_INTEGRITY:{bad}")
    w = env.root / "artifacts/roi_loop/timed-v1/patch-apply" / now.strftime("%Y%m%dT%H%M%S")
    w.mkdir(parents=True)
    pre = {d.isoformat(): env.api_get(d) for d in _days(env)}
    _put_json(w / "pre.json", pre)
    plan = {"at": now.isoformat(timespec="seconds"), "patch_sha256": PATCH_SHA, "expected": _expected(env, patch),
            "original": {f: (sha_bytes((env.root / f).read_bytes()) if (env.root / f).exists() else None) for f in FILES + [LOCK, STATE]},
            "days": sorted(pre)}
    plan["op_id"] = sha_bytes(json.dumps(plan, sort_keys=True).encode())[:16]
    _put_json(w / "plan.json", plan)
    return {"work": str(w), **plan}


def _backup(env: Env, w: Path, plan: dict) -> None:
    b = w / "backup"
    for f, s in plan["original"].items():
        if s is not None:
            _put(b / f, (env.root / f).read_bytes())
            if sha_bytes((b / f).read_bytes()) != s:
                raise Refused(f"BACKUP_CHANGED:{f}")  # 控えを取る間に変わった


def _known(env: Env, w: Path, plan: dict) -> list[str]:
    """今の各ファイルが「この操作の原本」か「この操作で当てた後」のどちらかか。違うもの(後の別の変更)を返す。"""
    relocked = [json.loads(x).get("lock_sha256") for x in (w / "stage.jsonl").read_text().splitlines()] if (w / "stage.jsonl").exists() else []
    odd = []
    for f, s in plan["original"].items():
        if f == STATE:
            continue
        p = env.root / f
        cur = sha_bytes(p.read_bytes()) if p.exists() else None
        ok = {s} | ({plan["expected"][f]} if f in plan["expected"] else set()) | (set(relocked) - {None} if f == LOCK else set())
        if cur not in ok:
            odd.append(f)
    for f, s in plan["original"].items():
        if s is not None and f != STATE and sha_bytes((w / "backup" / f).read_bytes()) != s:
            odd.append(f"backup:{f}")
    return odd


def _restore(env: Env, w: Path, plan: dict) -> list[str]:
    """原本のバイトに戻す(パッチで増えたファイルは、パッチの中身のときだけ消す)。戻せなかったものを返す。
    今のファイルがこの操作の原本でも当てた後でもない(後の別の変更がある)なら、何も書かずに止める。"""
    odd = _known(env, w, plan)
    if odd:
        raise Refused(f"REVERT_UNKNOWN_STATE:{odd}")
    left = []
    for f, s in plan["original"].items():
        p = env.root / f
        if f == STATE:
            continue  # state は監視の回が書き直す
        if s is None:
            if p.exists() and sha_bytes(p.read_bytes()) == plan["expected"].get(f):
                p.unlink()
            elif p.exists():
                left.append(f)
            continue
        _put(p, (w / "backup" / f).read_bytes())
        if sha_bytes(p.read_bytes()) != s:
            left.append(f)
    return left


def _hold(env: Env):
    env.run_lock.parent.mkdir(parents=True, exist_ok=True)
    f = env.run_lock.open("w")
    end = time.monotonic() + 900
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            if time.monotonic() > end:
                f.close()
                raise Refused("RUN_LOCK_BUSY") from None
            time.sleep(5)


def _stage(w: Path, name: str, **info) -> None:
    with (w / "stage.jsonl").open("a") as f:
        f.write(json.dumps({"at": dt.datetime.now(JST).isoformat(timespec="seconds"), "stage": name, **info}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _deploy_lock(env: Env):
    """適用・確認・戻しの全体を 1 つずつにする(run.lock は監視の回との排他で、監視の回を回すときは放す)。"""
    env.deploy_lock.parent.mkdir(parents=True, exist_ok=True)
    f = env.deploy_lock.open("w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise Refused("ANOTHER_APPLY_OR_REVERT_RUNNING") from None
    return f


def apply(env: Env, guard: bool = True) -> dict:
    d = _deploy_lock(env)
    try:
        return _apply(env, guard)
    finally:
        fcntl.flock(d, fcntl.LOCK_UN)
        d.close()


def _apply(env: Env, guard: bool) -> dict:
    c = check(env, guard)
    w, plan = Path(c["work"]), {k: c[k] for k in ("at", "patch_sha256", "expected", "original", "days", "op_id")}
    _backup(env, w, plan)
    _stage(w, "backed_up")
    f = _hold(env)
    try:
        if guard:
            _guard(env)  # run.lock を待った後にもう一度(日付・時刻・開催日)
        if {x: (sha_bytes((env.root / x).read_bytes()) if (env.root / x).exists() else None) for x in FILES + [LOCK]} != \
                {x: plan["original"][x] for x in FILES + [LOCK]}:
            raise Refused("CHANGED_SINCE_CHECK")
        try:
            r = env.run(["git", "apply", str(env.root / PATCH)])
            if r.returncode:
                raise RuntimeError(f"GIT_APPLY:{r.stderr[-200:]}")
            got = {x: sha_bytes((env.root / x).read_bytes()) for x in FILES}
            if got != plan["expected"]:
                raise RuntimeError(f"APPLIED_SHA:{[x for x in FILES if got[x] != plan['expected'][x]]}")
            _stage(w, "patched")
            # run.py lock は自分で run.lock を取る(待たない)ので、握ったまま作業の置き場に候補を書き、原子的に置き換える
            cand = w / "new_lock.json"
            r = env.run([env.py, "scripts/roi_loop/timed_v1/run.py", "lock-to", str(cand), "2026"])
            if r.returncode or not cand.exists():
                raise RuntimeError(f"RELOCK:{r.stderr[-300:]}")
            _put(env.root / LOCK, cand.read_bytes())
            _stage(w, "lock_written", lock_sha256=sha_bytes(cand.read_bytes()))  # 戻すときに「この操作の lock」と分かるように
            r = env.run([env.py, "scripts/roi_loop/timed_v1/run.py", "check", "--golden", "2026"])
            if r.returncode:
                raise RuntimeError(f"CHECK:{r.stdout[-300:]}")
            _stage(w, "relocked", lock_sha256=sha_bytes((env.root / LOCK).read_bytes()))
        except Exception as e:  # noqa: BLE001
            left = _restore(env, w, plan)
            _stage(w, "reverted", reason=str(e)[:300], left=left)
            raise Refused(f"NOT_APPLIED:{e}:left={left}") from None
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()
    try:
        return _after(env, w, plan)
    except Exception as e:  # noqa: BLE001  テストの時間切れ・API の例外なども、当てたまま残さない
        why = f"EXCEPTION:{type(e).__name__}:{str(e)[:200]}"
        _stage(w, "after_failed", reason=why)
        try:
            rv = _revert(w, env)
        except Exception as e2:  # noqa: BLE001
            _stage(w, "revert_failed", reason=f"{type(e2).__name__}:{str(e2)[:200]}")
            raise Refused(f"APPLY_AND_REVERT_FAILED:{why}:{e2}:work={w}") from None
        return {"applied": False, "reverted": rv, "reason": why, "work": str(w)}


def _after(env: Env, w: Path, plan: dict) -> dict:
    """テスト → 監視の回 → API の再起動 → 表示の比較。どれかが駄目なら戻す。"""
    lsha = sha_bytes((env.root / LOCK).read_bytes())
    rule = json.loads((env.root / LOCK).read_text())["years"]["2026"]["rule"]
    why = None
    bad = env.tests()
    if bad:
        why = f"TESTS:{bad}"
    if why is None:
        env.run([env.py, "scripts/roi_loop/timed_v1/run.py", "cycle"], timeout=900)
        st = json.loads((env.root / STATE).read_text())
        if st.get("lock_sha256") != lsha or st.get("integrity"):
            why = f"STATE:{st.get('lock_sha256', '')[:12]}:{st.get('integrity')}"
    if why is None:
        if not env.restart_api():
            why = "API_RESTART"
    diff = {}
    if why is None:
        pre = json.loads((w / "pre.json").read_text())
        post = {d: env.api_get(dt.date.fromisoformat(d)) for d in pre}
        _put_json(w / "post.json", post)
        diff = {d: contained(pre[d], post[d]) + expected_display(pre[d], post[d], rule) for d in pre}
        if any(diff.values()):
            why = f"DISPLAY_CHANGED:{ {d: v[:3] for d, v in diff.items() if v} }"
    if why is not None:
        _stage(w, "after_failed", reason=why[:300])
        return {"applied": False, "reverted": _revert(w, env), "reason": why, "work": str(w)}
    _stage(w, "applied", lock_sha256=lsha)
    line = {"at": env.now().isoformat(timespec="seconds"), "kind": "timed_v1_relock", "op_id": plan["op_id"],
            "reason": "rollover_2027_patch", "patch_sha256": PATCH_SHA, "lock_sha256": lsha,
            "previous_lock_sha256": plan["original"][LOCK], "years": [2026], "stop_rule": "integrity_only"}
    pushed = _send(env, w, line)
    _stage(w, "done", ledger=pushed)
    return {"applied": True, "lock_sha256": lsha, "days_compared": sorted(diff), "ledger": pushed, "work": str(w)}


def _send(env: Env, w: Path, line: dict) -> bool:
    """送る前に pending を同期して書き、送れたら ledger_done にする(落ちても pending から送り直せる・ID で重複しない)。"""
    p = w / f"pending_{line['kind']}.json"
    _put_json(p, line)
    if env.ledger(line):
        os.replace(p, p.with_name(f"done_{line['kind']}.json"))
        return True
    return False


def ledger_retry(env: Env) -> list[str]:
    done = []
    for p in sorted((env.root / "artifacts/roi_loop/timed-v1/patch-apply").glob("*/pending_*.json")):
        if env.ledger(json.loads(p.read_text())):
            os.replace(p, p.with_name(p.name.replace("pending_", "done_")))
            done.append(str(p))
    return done


def revert(w: Path, env: Env) -> dict:
    d = _deploy_lock(env)
    try:
        return _revert(w, env)
    finally:
        fcntl.flock(d, fcntl.LOCK_UN)
        d.close()


def _revert(w: Path, env: Env) -> dict:
    """当てる前のバイトに戻し、監視を 1 回回して API を再起動し、表示が控えと同じか確かめる。
    当てた後に台帳へ relock を送っていたら、取り消しの行(同じ op_id を指す)も送る。"""
    plan = json.loads((w / "plan.json").read_text())
    before = sha_bytes((env.root / LOCK).read_bytes())
    f = _hold(env)
    try:
        left = _restore(env, w, plan)
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()
    env.run([env.py, "scripts/roi_loop/timed_v1/run.py", "cycle"], timeout=900)
    ok = env.restart_api()
    pre = json.loads((w / "pre.json").read_text())
    diff = {d: contained(pre[d], env.api_get(dt.date.fromisoformat(d))) for d in pre} if ok else {}
    _stage(w, "reverted", left=left, api=ok)
    out = {"left": left, "api_restarted": ok, "display_same": ok and not any(diff.values()), "integrity": env.integrity()}
    if (w / "done_timed_v1_relock.json").exists() or (w / "pending_timed_v1_relock.json").exists():
        line = {"at": env.now().isoformat(timespec="seconds"), "kind": "timed_v1_relock_reverted", "op_id": f"{plan['op_id']}:reverted",
                "reverts_op_id": plan["op_id"], "reverted_lock_sha256": before,
                "lock_sha256": sha_bytes((env.root / LOCK).read_bytes()), "stop_rule": "integrity_only"}
        out["ledger"] = _send(env, w, line)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    e = Env()
    try:
        if cmd == "check":
            out = check(e)
            print(json.dumps({k: out[k] for k in ("work", "days")}, ensure_ascii=False))
        elif cmd == "apply":
            print(json.dumps(apply(e), ensure_ascii=False))
        elif cmd == "revert":
            print(json.dumps(revert(Path(sys.argv[2]).resolve(), e), ensure_ascii=False))
        elif cmd == "ledger":
            print(json.dumps(ledger_retry(e), ensure_ascii=False))
        else:
            raise SystemExit(__doc__)
    except Refused as ex:
        raise SystemExit(f"REFUSED:{ex}") from None
