"""specs/239 のコードの変更(出走条件と、市場の見込みとの差の実績の 45 列)を本番の limited-v1 に当てる・戻す。

  training/.venv/bin/python scripts/roi_loop/limited/apply_entry.py check     # 当てられるかを見るだけ
  training/.venv/bin/python scripts/roi_loop/limited/apply_entry.py apply      # specs/234 を当てた後・承認された日の 11:00〜18:00 に 1 回
  training/.venv/bin/python scripts/roi_loop/limited/apply_entry.py rollback   # 当てる前(234 を当てた状態)に戻す。234 を戻すなら、その前にこれ

2026 年の束の列・点数・判断は変わらない(使うのは 2027 年の束から)。60 分前・30 分前の版も同じ関数を読むので、
3 つの置き場の run.lock を全部握ってから当て、lock も 3 つとも作り直す。どこかで失敗したら原本に戻す。
"""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import sys

import apply_flow as A

ROOT, L, HERE = A.ROOT, A.L, A.HERE
PATCH = ROOT / "specs/239-entry-correction/code.patch"
PATCH_SHA = "eba629d5ede7cf59ef77ac7aac879ee004aa5c1a0180da15d03482408237d6cd"
KEEP = A.OUT / "apply-entry239"  # 当てる前の原本
LOCKS = [L + n for n in ("lock.json", "t30-lock.json", "t60-lock.json")]
FILES = [L + n for n in ("freeze.py", "more.py", "register_year.py", "run.py")]
CHANGED = sorted([L + "entry.py", L + "more.py", L + "freeze.py", L + "run.py", "scripts/roi_loop/info_screen/cond.py"])  # lock.json の中で変わってよいもの
TESTS = [L + t for t in ("test_entry.py", "test_more.py", "test_flow.py", "test_limited.py", "test_t30.py", "test_t60.py")]
APPROVED = (dt.date(2026, 12, 28), dt.date(2026, 12, 30))  # 利用者が 2026-12-23 に承認(「入れてよい」)


def self_ok(name: str) -> bool:
    lock = json.loads((HERE / f"{name}-lock.json").read_text())["files"]
    return all(A.sha(ROOT / f) == want for f, want in lock.items())


def problems(now: dt.datetime) -> list[str]:
    bad = []
    if A.sha(PATCH) != PATCH_SHA:
        bad.append("PATCH_CHANGED")
    if (r := A.sh("git", "apply", "--check", str(PATCH))).returncode:
        bad.append("PATCH_DOES_NOT_APPLY(234 が先):" + r.stderr[:200])
    if (i := A.integrity()) != "[]" or not (self_ok("t30") and self_ok("t60")):
        bad.append("INTEGRITY:" + i)
    if "ACTIVE = (2026,)" not in (HERE / "years.py").read_text():
        bad.append("YEARS_ALREADY_REGISTERED")
    if APPROVED is None:
        bad.append("NOT_APPROVED")
    elif not APPROVED[0] <= now.date() <= APPROVED[1]:
        bad.append("OUTSIDE_APPROVED_DATES")
    if not dt.time(11) <= now.time() <= dt.time(18):
        bad.append("OUTSIDE_WINDOW")
    if A.race_day(now.date()):
        bad.append("RACE_DAY")
    return bad


def restore() -> None:
    for f in [*FILES, *LOCKS]:
        (ROOT / f).write_bytes((KEEP / f.rsplit("/", 1)[1]).read_bytes())


@contextlib.contextmanager
def held():
    """朝と直前・30 分前・60 分前の 3 つの回が終わるのを待ち、当てている間は動かさない。"""
    with contextlib.ExitStack() as s:
        for d in ("limited", "limited-t30", "limited-t60"):
            f = s.enter_context((A.OUT.parent / d / "run.lock").open("w"))
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def checked() -> None:
    if (i := A.integrity()) != "[]" or not (self_ok("t30") and self_ok("t60")):
        raise RuntimeError("integrity:" + i)


def main(cmd: str) -> None:
    now = dt.datetime.now(A.JST)
    if cmd == "check":
        print(json.dumps({"problems": problems(now)}, ensure_ascii=False))
        return
    with held():
        if cmd == "rollback":
            if not (KEEP / "lock.json").exists() or "ACTIVE = (2026,)" not in (HERE / "years.py").read_text():
                raise SystemExit("NOTHING_TO_ROLL_BACK_OR_YEAR_REGISTERED")
            restore()
            checked()
            A.ledger("limited_v1_entry239_rollback")
            print("rolled back")
            return
        if bad := problems(now):
            raise SystemExit(f"NOT_APPLIED:{bad}")
        KEEP.mkdir(parents=True, exist_ok=True)
        for p in [*FILES, *LOCKS]:
            (KEEP / p.rsplit("/", 1)[1]).write_bytes((ROOT / p).read_bytes())
        old = json.loads((KEEP / "lock.json").read_text())["files"]
        try:
            for step in (("git", "apply", str(PATCH)), (A.PY, "-m", "pytest", *TESTS, "-q", "-p", "no:cacheprovider"),
                         (A.PY, L + "freeze.py", "lock"), (A.PY, L + "t30.py", "lock"), (A.PY, L + "t60.py", "lock")):
                if (r := A.sh(*step)).returncode:
                    raise RuntimeError(f"{step[:4]}:{(r.stdout + r.stderr)[-500:]}")
            new = json.loads((HERE / "lock.json").read_text())["files"]
            diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
            if diff != CHANGED:
                raise RuntimeError(f"lock_diff:{diff}")
            checked()
            A.ledger("limited_v1_entry239_apply", patch_sha256=PATCH_SHA)
        except BaseException as e:
            restore()
            raise SystemExit(f"RESTORED:{e}") from e
        print(json.dumps({"applied": True, "lock": A.sha(HERE / "lock.json")[:12], "changed": diff}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
