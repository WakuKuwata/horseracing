"""specs/251(ニューラルネットの点数を足した直前・30 分前・60 分前の期待値)を本番で動かす・止める。

  training/.venv/bin/python scripts/roi_loop/limited/apply_net.py check    # できるかを見るだけ
  training/.venv/bin/python scripts/roi_loop/limited/apply_net.py apply    # 承認された日の 11:00〜18:00 に 1 回
  training/.venv/bin/python scripts/roi_loop/limited/apply_net.py stop     # いつでも(開催日でも)。次の判断から今の形に戻る。決めた後のレースは変わらない
  training/.venv/bin/python scripts/roi_loop/limited/apply_net.py resume   # stop を取り消す
  training/.venv/bin/python scripts/roi_loop/limited/apply_net.py undo     # 非開催日に。計算のコードと画面の文・表も当てる前に戻し、朝の仕事を外す

当てる順: 3 つの run.lock を握る → 原本を控える → code.patch と display.patch → テスト → lock 3 本の作り直し(変わったのが run.py・racenet.py・t30.py だけ)
→ 12-20 の再計算が今の本番と同じ(2026 年は変わらない)→ 朝の仕事の登録(launchd)→ 台帳。どこかで失敗したら全部戻す。
使うのは 2027 年の判断から。2027 年の登録(register_year.py)・242・244 の前でも後でも当てられる。
画面の API は、終わった後に scripts/stack.sh restart api で読み直す。
API の「市場の強さつき」の読み方(code.patch の api の分)は undo でも残す: 足した形で決めたレースを正しく読むために要る。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import apply_early as E
import apply_flow as A
import apply_reading as M
import racenet as RN

ROOT, L, HERE = A.ROOT, A.L, A.HERE
SPEC = ROOT / "specs/251-race-net-correction"
PATCHES = {"code": (SPEC / "code.patch", "b473c61b0f7f34e9c6f17abc9096d69d2a81cf6369261e204c068834299ce636"), "display": (SPEC / "display.patch", "098ea623047e8f5d8398683ccf1d9396c6d1d1d8e7c3289dd41fe680811ed3a4")}
KEEP = RN.HOME.parent / "apply251"  # 当てる前の原本
CODE = [L + n for n in ("run.py", "t30.py", "test_t30.py")]
API = ["api/src/horseracing_api/" + n for n in ("limited.py", "live_ev.py", "live_roi.py", "live_roi_place.py", "live_roi_v1.json", "live_roi_place_v1.json")] + ["api/tests/unit/test_live_roi_place.py"]
NEW = ["api/tests/unit/test_live_ev_net.py"]
CHANGED = {"lock.json": sorted([L + "racenet.py", L + "run.py"]), "t30-lock.json": [L + "t30.py"], "t60-lock.json": [L + "t30.py"]}
TESTS = [*M.TESTS, L + "test_racenet.py"]
API_TESTS = ["api/tests/unit/" + n for n in ("test_live_ev_net.py", "test_live_ev.py", "test_limited.py", "test_limited_t30.py", "test_live_roi.py", "test_live_roi_place.py")]
KNOWN_FAILURES = {"test_live_roi.py::test_stop_conditions_return_no_horses[over2-not_decided]"}  # 当てる前から落ちている
LABEL = "jp.horseracing.limited-net"
PLIST, AGENT = HERE / f"launchd/{LABEL}.plist", Path.home() / f"Library/LaunchAgents/{LABEL}.plist"
APPROVED: tuple[dt.date, dt.date] | None = (dt.date(2026, 12, 29), dt.date(2026, 12, 29))  # 利用者の承認(2026-12-25「よい」)


def locks() -> dict:
    return {n: json.loads((HERE / n).read_text())["files"] for n in CHANGED}


def bundles() -> list[str]:
    r = A.sh(str(ROOT / "live/.venv/bin/python"), "-c", f"import sys; sys.path.insert(0, '{L}'); import net_job as J\nfor y in J.RN.FORMS: J.bundle(y)\nprint(sorted(J.RN.FORMS))")
    return [] if r.returncode == 0 and r.stdout.strip() == "[2027]" else ["BUNDLE:" + (r.stdout + r.stderr)[-300:]]


def problems(now: dt.datetime) -> list[str]:
    bad = [f"PATCH_CHANGED:{k}" for k, (p, want) in PATCHES.items() if A.sha(p) != want]
    if (r := A.sh("git", "apply", "--check", *(str(p) for p, _ in PATCHES.values()))).returncode:
        bad.append("ALREADY_APPLIED_OR_CHANGED:" + r.stderr[:300])
    if (i := A.integrity()) != "[]" or not (M.self_ok("t30") and M.self_ok("t60")):
        bad.append("INTEGRITY:" + i)
    if (i := E.timed_integrity()) != "[]":
        bad.append("TIMED_INTEGRITY:" + i)
    bad += bundles()
    if AGENT.exists():
        bad.append("ALREADY_RUNNING")
    if APPROVED is None:
        bad.append("NOT_APPROVED")
    elif not APPROVED[0] <= now.date() <= APPROVED[1]:
        bad.append("OUTSIDE_APPROVED_DATES")
    if not dt.time(11) <= now.time() <= dt.time(18):
        bad.append("OUTSIDE_WINDOW")
    if A.race_day(now.date()):
        bad.append("RACE_DAY")
    return bad


def launchctl(*a: str) -> int:
    return A.sh("launchctl", *a).returncode


def relock() -> None:
    for n in ("freeze", "t30", "t60"):
        E.run(A.PY, L + f"{n}.py", "lock")
    M.checked()
    if (i := E.timed_integrity()) != "[]":
        raise RuntimeError("timed_integrity:" + i)


def tests() -> None:
    E.run(A.PY, "-m", "pytest", *TESTS, "-q", "-p", "no:cacheprovider")
    r = A.sh(str(ROOT / "api/.venv/bin/python"), "-m", "pytest", *API_TESTS, "-q", "-p", "no:cacheprovider")
    failed = {x.split(" ")[1].rsplit("/", 1)[1] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))}
    if r.returncode not in (0, 1) or " passed" not in r.stdout or failed - KNOWN_FAILURES:
        raise RuntimeError(f"api_tests:{sorted(failed)}{r.stdout[-300:]}")


def restore(files: list[str]) -> None:
    kept = json.loads((KEEP / "files.json").read_text())
    for f in files:
        if A.sha(KEEP / "files" / f) != kept[f]:
            raise SystemExit(f"KEPT_FILE_CHANGED:{f}")
    for f in files:
        (ROOT / f).write_bytes((KEEP / "files" / f).read_bytes())


def off() -> None:
    launchctl("bootout", f"gui/{os.getuid()}/{LABEL}")
    AGENT.unlink(missing_ok=True)


def apply() -> None:
    with M.held():
        before, kept = locks(), {}
        for f in [*CODE, *API, *M.LOCKS]:
            (KEEP / "files" / f).parent.mkdir(parents=True, exist_ok=True)
            (KEEP / "files" / f).write_bytes((ROOT / f).read_bytes())
            kept[f] = A.sha(ROOT / f)
        (KEEP / "files.json").write_text(json.dumps(kept, indent=1))
        try:
            E.run("git", "apply", *(str(p) for p, _ in PATCHES.values()))
            tests()
            relock()
            after = locks()
            diff = {n: sorted(k for k in set(before[n]) | set(after[n]) if before[n].get(k) != after[n].get(k)) for n in CHANGED}
            if diff != CHANGED:
                raise RuntimeError(f"lock_diff:{diff}")
            got = E.verify()
            RN.HOME.parent.mkdir(parents=True, exist_ok=True)
            RN.STOP.unlink(missing_ok=True)
            AGENT.write_bytes(PLIST.read_bytes())
            if launchctl("bootstrap", f"gui/{os.getuid()}", str(AGENT)):
                raise RuntimeError("launchctl")
            A.ledger("limited_net251_apply", patches=",".join(w[:12] for _, w in PATCHES.values()), forms=",".join(v[:12] for v in RN.FORMS.values()))
        except BaseException as e:
            off()
            restore([*CODE, *API, *M.LOCKS])
            for f in NEW:
                (ROOT / f).unlink(missing_ok=True)
            M.checked()
            raise SystemExit(f"RESTORED:{e}") from e
    print(json.dumps({"applied": True, "same_as_before_12_20": got, "next": "scripts/stack.sh restart api"}, ensure_ascii=False))


def undo(now: dt.datetime) -> None:
    if not (KEEP / "files.json").exists() or not AGENT.exists():
        raise SystemExit("NOTHING_TO_UNDO")
    if A.race_day(now.date()):
        raise SystemExit("RACE_DAY(開催日は stop を使う)")
    with M.held():
        off()
        restore(CODE)
        E.run("git", "apply", "-R", str(PATCHES["display"][0]))
        relock()  # 年の登録の後でも合うように、控えた lock は使わず作り直す
    A.ledger("limited_net251_undo")
    print("undone(次に scripts/stack.sh restart api)")


def main(cmd: str) -> None:
    now = dt.datetime.now(A.JST)
    if cmd == "check":
        print(json.dumps({"problems": problems(now)}, ensure_ascii=False))
    elif cmd == "apply":
        if bad := problems(now):
            raise SystemExit(f"NOT_APPLIED:{bad}")
        apply()
    elif cmd == "stop":
        RN.STOP.write_text(json.dumps({"at": now.isoformat(timespec="seconds")}))
        A.ledger("limited_net251_stop")
        print("stopped")
    elif cmd == "resume":
        RN.STOP.unlink()
        A.ledger("limited_net251_resume")
        print("resumed")
    elif cmd == "undo":
        undo(now)
    else:
        raise SystemExit("check|apply|stop|resume|undo")


if __name__ == "__main__":
    main(sys.argv[1])
