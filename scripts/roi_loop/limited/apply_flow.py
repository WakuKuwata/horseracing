"""specs/233 のコードの変更(過去走の流れの 18 列・血統名の扱い)を本番の limited-v1 に当てる・戻す。

  training/.venv/bin/python scripts/roi_loop/limited/apply_flow.py check      # 当てられるかを見るだけ
  training/.venv/bin/python scripts/roi_loop/limited/apply_flow.py apply      # 2026-12-28〜30 の 11:00〜18:00 に 1 回(利用者の承認 2026-12-22「当ててよい」)
  training/.venv/bin/python scripts/roi_loop/limited/apply_flow.py rollback   # 当てる前のバイトに戻す

2026 年の束の列・点数・判断は変わらない(18 列は 2027 年の束から)。当てる順: run.lock を握る → 原本を控える → パッチ → テスト →
lock.json を作り直す → 変わったのが下の CHANGED だけ → 整合の合格 → 台帳。どこかで失敗したら原本に戻す。
"""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PY = str(ROOT / "training/.venv/bin/python")
PATCH = ROOT / "specs/233-flow-correction/code.patch"
PATCH_SHA = "7579f3e68b41c44b7f8da77b5690b8d61aad373c3b67f19e574579eea90e35b9"
OUT = ROOT / "artifacts/roi_loop/limited"
KEEP = OUT / "apply-flow233"  # 当てる前の原本
L = "scripts/roi_loop/limited/"
FILES = [L + n for n in ("freeze.py", "register_year.py", "run.py", "table.py", "test_limited.py")]
CHANGED = sorted([L + "flow.py", L + "freeze.py", L + "run.py", L + "table.py", "scripts/roi_loop/info_screen/srb.py"])  # lock の中で変わってよいもの
JST = dt.timezone(dt.timedelta(hours=9))
DATES = (dt.date(2026, 12, 28), dt.date(2026, 12, 30))  # 承認された日(戻すのはいつでもよい)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sh(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(a, cwd=ROOT, capture_output=True, text=True)


def integrity() -> str:
    r = sh(PY, "-c", "import sys; sys.path.insert(0,'scripts/roi_loop/limited'); import run; print(run.integrity())")
    return r.stdout.strip() or r.stderr[-300:]


def race_day(day: dt.date) -> bool:
    r = sh(PY, "-c", "import sys, datetime as dt; sys.path.insert(0,'scripts/roi_loop/limited'); import live as L, psycopg\n"
           f"with psycopg.connect(L.DSN) as c: print(c.execute('select count(*) from races where race_date=%s', (dt.date.fromisoformat('{day}'),)).fetchone()[0])")
    if r.returncode:
        raise SystemExit("RACE_DAY_UNKNOWN:" + r.stderr[-300:])
    return int(r.stdout) > 0


def problems(now: dt.datetime) -> list[str]:
    bad = []
    if sha(PATCH) != PATCH_SHA:
        bad.append("PATCH_CHANGED")
    if (r := sh("git", "apply", "--check", str(PATCH))).returncode:
        bad.append("PATCH_DOES_NOT_APPLY:" + r.stderr[:200])
    if (i := integrity()) != "[]":
        bad.append("INTEGRITY:" + i)
    if "ACTIVE = (2026,)" not in (HERE / "years.py").read_text():
        bad.append("YEARS_ALREADY_REGISTERED")  # 登録済みの年の成果物は今のコードで作られている
    if not DATES[0] <= now.date() <= DATES[1]:
        bad.append("OUTSIDE_APPROVED_DATES")
    if not dt.time(11) <= now.time() <= dt.time(18):
        bad.append("OUTSIDE_WINDOW")
    if race_day(now.date()):
        bad.append("RACE_DAY")
    return bad


def restore() -> None:
    for f in [*FILES, L + "lock.json"]:
        (ROOT / f).write_bytes((KEEP / Path(f).name).read_bytes())


def ledger(kind: str, **extra: str) -> None:
    line = {"at": dt.datetime.now(JST).isoformat(timespec="seconds"), "kind": kind, "lock_sha256": sha(HERE / "lock.json"), **extra}
    r = sh(PY, "scripts/roi_loop/forward/ledger.py", "append", "ledger.jsonl", json.dumps(line, ensure_ascii=False), "--push")
    if r.returncode:
        raise RuntimeError("ledger:" + r.stderr[-300:])


def main(cmd: str) -> None:
    now = dt.datetime.now(JST)
    if cmd == "check":
        print(json.dumps({"problems": problems(now)}, ensure_ascii=False))
        return
    with (OUT / "run.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # 1 分ごとの回が終わるのを待つ
        if cmd == "rollback":
            if not (KEEP / "lock.json").exists() or "ACTIVE = (2026,)" not in (HERE / "years.py").read_text():
                raise SystemExit("NOTHING_TO_ROLL_BACK_OR_YEAR_REGISTERED")  # 2027 年を登録した後は、先に年の登録を戻す
            restore()
            if (i := integrity()) != "[]":
                raise SystemExit("INTEGRITY:" + i)
            ledger("limited_v1_flow233_rollback")
            print("rolled back")
            return
        if bad := problems(now):
            raise SystemExit(f"NOT_APPLIED:{bad}")
        KEEP.mkdir(parents=True, exist_ok=True)
        for p in [*FILES, L + "lock.json"]:
            (KEEP / Path(p).name).write_bytes((ROOT / p).read_bytes())
        old = json.loads((KEEP / "lock.json").read_text())["files"]
        try:
            for step in (("git", "apply", str(PATCH)),
                         (PY, "-m", "pytest", *(L + t for t in ("test_flow.py", "test_limited.py", "test_t30.py", "test_t60.py")), "-q", "-p", "no:cacheprovider"),
                         (PY, L + "freeze.py", "lock")):
                if (r := sh(*step)).returncode:
                    raise RuntimeError(f"{step[:4]}:{(r.stdout + r.stderr)[-500:]}")
            new = json.loads((HERE / "lock.json").read_text())["files"]
            diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
            if diff != CHANGED:
                raise RuntimeError(f"lock_diff:{diff}")
            if (i := integrity()) != "[]":
                raise RuntimeError("integrity:" + i)
            ledger("limited_v1_flow233_apply", patch_sha256=PATCH_SHA)
        except BaseException as e:
            restore()
            raise SystemExit(f"RESTORED:{e}") from e
        print(json.dumps({"applied": True, "lock": sha(HERE / "lock.json")[:12], "changed": diff}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
