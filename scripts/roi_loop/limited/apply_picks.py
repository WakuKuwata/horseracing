"""specs/244(前日の参考の買いを、新しい補正で期待値 1.00 以上の全頭に替える)を本番で動かす・止める。

  training/.venv/bin/python scripts/roi_loop/limited/apply_picks.py check      # できるかを見るだけ
  training/.venv/bin/python scripts/roi_loop/limited/apply_picks.py apply      # 242(前日の夜の補正)が動いた後・承認された日の 11:00〜18:00 に 1 回
  training/.venv/bin/python scripts/roi_loop/limited/apply_picks.py stop       # いつでも。すぐに前の決め方の画面へ戻る(API の再起動は要らない)
  training/.venv/bin/python scripts/roi_loop/limited/apply_picks.py rollback   # いつでも。stop に加えて、API と画面のコードも元に戻す

当てる順: API と画面の変更 → テスト → 切り替える日の記録(picks-start.json = 次の日から) → 台帳。どこかで失敗したら元に戻す。
API は、終わった後に scripts/stack.sh restart api で読み直す(読み直すまで、画面は前の決め方のまま)。判断を作る側(211・242)には触れない。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import apply_eve as V

A, E, ROOT = V.A, V.E, V.ROOT
PATCH, PATCH_SHA = ROOT / "specs/244-eve-picks/picks.patch", "af9138766f56a081231a2958a9da0b6b6ed5551a45d1099b0a9a31f9301f880f"
KEEP = ROOT / "artifacts/roi_loop/limited-eve/apply244"  # 当てる前の原本
START = E.OUT / "picks-start.json"
FILES = ["api/src/horseracing_api/timed.py", "front/src/components/RaceRecommendationsPanel.tsx", "front/src/pages/TimedPage.tsx", "front/src/tests/server.ts"]
NEW = ["api/src/horseracing_api/eve_picks.py", "api/tests/unit/test_eve_picks.py", "front/src/api/eve.ts", "front/src/lib/evePicks.ts",
       "front/src/components/EvePicks.tsx", "front/src/components/EvePicks.test.tsx"]
APPROVED: tuple[dt.date, dt.date] | None = (dt.date(2027, 1, 2), dt.date(2027, 1, 3))  # 利用者が 2026-12-23 に承認(「当ててよい」)。1-03 は再試行の枠


def running(now: dt.datetime) -> list[str]:
    """242 の 5 分ごとの仕事が、今の年の登録で動いているか。"""
    bad, years = E.integrity()
    if bad or V.YEAR not in years:
        return [f"EVE_NOT_REGISTERED:{bad or years}"]
    try:
        st = json.loads((E.OUT / "state.json").read_text())
        late = now - dt.datetime.fromisoformat(st["heartbeat"])
        return [] if V.AGENT.exists() and st["display"] and late <= dt.timedelta(minutes=15) else ["EVE_NOT_RUNNING"]
    except (OSError, ValueError, KeyError, TypeError):
        return ["EVE_NOT_RUNNING"]


def problems(now: dt.datetime) -> list[str]:
    bad = []
    if A.sha(PATCH) != PATCH_SHA:
        bad.append("PATCH_CHANGED")
    if (r := A.sh("git", "apply", "--check", str(PATCH))).returncode:
        bad.append("PATCH_DOES_NOT_APPLY:" + r.stderr[:200])
    bad += running(now)
    if START.exists():
        bad.append("ALREADY_STARTED")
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
    START.unlink(missing_ok=True)
    for f in FILES:
        if (KEEP / Path(f).name).exists():
            (ROOT / f).write_bytes((KEEP / Path(f).name).read_bytes())
    for f in NEW:
        (ROOT / f).unlink(missing_ok=True)


def edited() -> list[str]:
    """当てた後に、誰かが同じファイルを変えていないか(変えていれば、戻すと消えてしまう)。"""
    want = json.loads((KEEP / "after.json").read_text())
    return [f for f, s in want.items() if not (ROOT / f).is_file() or A.sha(ROOT / f) != s]


def main(cmd: str) -> None:
    now = dt.datetime.now(A.JST)
    if cmd == "check":
        print(json.dumps({"problems": problems(now)}, ensure_ascii=False))
        return
    if cmd == "stop":
        START.unlink(missing_ok=True)
        A.ledger("eve_picks_v1_stop")
        print("stopped(画面は前の決め方に戻った)")
        return
    if cmd == "rollback":
        if not (KEEP / "after.json").exists():
            raise SystemExit("NOTHING_TO_ROLL_BACK")
        START.unlink(missing_ok=True)  # 画面はここで前の決め方に戻る
        if bad := edited():
            raise SystemExit(f"STOPPED_BUT_CODE_KEPT:{bad}")
        restore()
        (KEEP / "after.json").unlink()
        A.ledger("eve_picks_v1_rollback")
        print("rolled back(次に scripts/stack.sh restart api)")
        return
    if cmd != "apply":
        raise SystemExit("USAGE")
    if bad := problems(now):
        raise SystemExit(f"NOT_APPLIED:{bad}")
    KEEP.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        (KEEP / Path(f).name).write_bytes((ROOT / f).read_bytes())
    start = (now.date() + dt.timedelta(days=1)).isoformat()
    try:
        for step in (("git", "apply", str(PATCH)),
                     (str(ROOT / "api/.venv/bin/python"), "-m", "pytest", "api/tests/unit/test_eve_picks.py", "api/tests/unit/test_timed.py", "api/tests/unit/test_live_ev.py", "-q", "-p", "no:cacheprovider"),
                     ("pnpm", "-C", "front", "exec", "tsc", "--noEmit"),
                     ("pnpm", "-C", "front", "exec", "vitest", "run", "src/components/EvePicks.test.tsx", "src/components/RaceRecommendationsPanel.test.tsx", "src/pages/TimedPage.test.tsx")):
            if (r := A.sh(*step)).returncode:
                raise RuntimeError(f"{step[:4]}:{(r.stdout + r.stderr)[-500:]}")
        E.write(KEEP / "after.json", {f: A.sha(ROOT / f) for f in [*FILES, *NEW]})
        E.write(START, {"from": start})
        A.ledger("eve_picks_v1_start", patch_sha256=PATCH_SHA, start=start)
    except BaseException as e:
        restore()
        (KEEP / "after.json").unlink(missing_ok=True)
        raise SystemExit(f"RESTORED:{e}") from e
    print(json.dumps({"started": True, "from": start, "next": "scripts/stack.sh restart api"}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
