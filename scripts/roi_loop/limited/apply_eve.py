"""specs/242(前日の夜の補正)を本番で動かす・止める。

  training/.venv/bin/python scripts/roi_loop/limited/apply_eve.py check      # できるかを見るだけ
  training/.venv/bin/python scripts/roi_loop/limited/apply_eve.py apply      # 2027 年の登録(直前の補正)が済んだ後・承認された日の 11:00〜18:00 に 1 回
  training/.venv/bin/python scripts/roi_loop/limited/apply_eve.py rollback   # いつでも。5 分ごとの仕事を止め、画面の API を元に戻す

当てる順: 画面の API の変更 → テスト → 使う年の登録(eve-lock.json) → 整合 → 5 分ごとの仕事の登録(launchd) → 台帳。どこかで失敗したら元に戻す。
画面の API は、終わった後に scripts/stack.sh restart api で読み直す。直前の補正と 211 のファイルには触れない。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import apply_flow as A
import eve as E

ROOT, L, HERE = A.ROOT, A.L, A.HERE
YEAR = 2027
PATCH, PATCH_SHA = ROOT / "specs/242-eve-correction/api.patch", "83cbfcf633f48c42ec431153ae78a9cf56b0731679bad820474da773c893e0f1"
KEEP = ROOT / "artifacts/roi_loop/limited-eve/apply242"  # 当てる前の原本
FILES = ["api/src/horseracing_api/live_ev.py", "api/tests/unit/test_live_ev.py"]
NEW = ["api/src/horseracing_api/live_ev_eve_v1.json"]
LABEL = "jp.horseracing.limited-eve"
PLIST, AGENT = HERE / f"launchd/{LABEL}.plist", Path.home() / f"Library/LaunchAgents/{LABEL}.plist"
APPROVED: tuple[dt.date, dt.date] | None = (dt.date(2027, 1, 2), dt.date(2027, 1, 3))  # 利用者が 2026-12-23 に承認(「3つとも進める」)。1-03 は再試行の枠
FETCH_APPROVED = True  # 前日の夜の追加の取得(1 開催日に最大 3 ファイル)も同じ日に承認


def problems(now: dt.datetime) -> list[str]:
    bad = []
    if A.sha(PATCH) != PATCH_SHA:
        bad.append("PATCH_CHANGED")
    if (r := A.sh("git", "apply", "--check", str(PATCH))).returncode:
        bad.append("PATCH_DOES_NOT_APPLY:" + r.stderr[:200])
    if (i := A.integrity()) != "[]":
        bad.append("LIMITED_INTEGRITY:" + i)
    if E.Y.for_year(YEAR) is None:
        bad.append("LIMITED_YEAR_NOT_REGISTERED")
    b = E.Bundle(YEAR)
    if lost := [str(p.relative_to(ROOT)) for p in b.runtime_files() if not p.exists()]:
        bad.append(f"MISSING:{lost}")
    else:
        bad += bundle(b)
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


def bundle(b: E.Bundle) -> list[str]:
    """束の封入が、今ある表・式・木のとおりか。同じ年の直前の補正の束と、同じ表から作ったか。"""
    man, bad = json.loads(b.manifest.read_text()), []
    if man["version"] != E.VERSION or man["predict_year"] != b.year:
        bad.append("EVE_MANIFEST_YEAR")
    for name, part in (("flow", E.FL), ("more", E.MR), ("entry", E.EN), ("reading", E.RD)):
        try:
            if part.seal(b) != man.get(name):
                bad.append(f"EVE_SEAL:{name}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"EVE_SEAL:{name}:{type(e).__name__}")
    base = json.loads(E.Y.staged(b.year, b.root).manifest.read_text())
    if base["data"] != man["data"]:
        bad.append("EVE_TABLES_DIFFER_FROM_LIMITED")
    try:
        E.golden(b, E.L.manifest(b))
    except Exception as e:  # noqa: BLE001
        bad.append(f"EVE_GOLDEN:{type(e).__name__}")
    return bad


def launchctl(*a: str) -> int:
    return A.sh("launchctl", *a).returncode


def restore() -> None:
    launchctl("bootout", f"gui/{os.getuid()}/{LABEL}")
    AGENT.unlink(missing_ok=True)
    for f in FILES:
        if (KEEP / Path(f).name).exists():
            (ROOT / f).write_bytes((KEEP / Path(f).name).read_bytes())
    for f in NEW:
        (ROOT / f).unlink(missing_ok=True)
    E.LOCK.unlink(missing_ok=True)
    E.write(E.CONFIG, {"fetch": False})


def main(cmd: str) -> None:
    now = dt.datetime.now(A.JST)
    if cmd == "check":
        print(json.dumps({"problems": problems(now)}, ensure_ascii=False))
        return
    if cmd == "rollback":
        if not (KEEP / Path(FILES[0]).name).exists():
            raise SystemExit("NOTHING_TO_ROLL_BACK")
        restore()
        A.ledger("limited_eve_v1_rollback")
        print("rolled back(次に scripts/stack.sh restart api)")
        return
    if bad := problems(now):
        raise SystemExit(f"NOT_APPLIED:{bad}")
    KEEP.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        (KEEP / Path(f).name).write_bytes((ROOT / f).read_bytes())
    try:
        for step in (("git", "apply", str(PATCH)), (str(ROOT / "api/.venv/bin/python"), "-m", "pytest", "api/tests/unit/test_live_ev.py", "-q", "-p", "no:cacheprovider"),
                     (A.PY, "-m", "pytest", L + "test_eve.py", "-q", "-p", "no:cacheprovider"), (A.PY, L + "eve.py", "lock", str(YEAR))):
            if (r := A.sh(*step)).returncode:
                raise RuntimeError(f"{step[:4]}:{(r.stdout + r.stderr)[-500:]}")
        if (i := E.integrity(E.LOCK, code_only=False)) != ([], [YEAR]):
            raise RuntimeError(f"integrity:{i}")
        E.write(E.CONFIG, {"fetch": FETCH_APPROVED})
        E.OUT.mkdir(parents=True, exist_ok=True)
        AGENT.write_bytes(PLIST.read_bytes())
        if launchctl("bootstrap", f"gui/{os.getuid()}", str(AGENT)):
            raise RuntimeError("launchctl")
        A.ledger("limited_eve_v1_start", eve_lock_sha256=A.sha(E.LOCK), manifest_sha256=A.sha(E.Bundle(YEAR).manifest), patch_sha256=PATCH_SHA)
    except BaseException as e:
        restore()
        raise SystemExit(f"RESTORED:{e}") from e
    print(json.dumps({"started": True, "fetch": FETCH_APPROVED, "next": "scripts/stack.sh restart api"}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
