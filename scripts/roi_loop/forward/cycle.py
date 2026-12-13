"""forward-v1 の記録を回す 1 回分(launchd から 5 分ごと・training/.venv・nice)。

  training/.venv/bin/python scripts/roi_loop/forward/cycle.py [--dry]

- 朝の固定: 当日の朝のファイル(KYI・BAC・UKC)があり、f がまだ無く、最初の発走の 10 分前より前なら daily.build(push)。
  間に合わなければその日は記録しない(MISSED_BUILD を残す。後から作らない)。
- 判断: 当日の f があれば decide.decide(push は新しく確定したレースがあるときだけ)。
- 精算: その日の 21 時以降、毎時 0〜4 分の回で、14 日以内の未精算の日を settle.settle(本番 DB は読むだけ)。
  新しく精算したら report を作り直し、settle.jsonl の sha を台帳(ledger.jsonl)へ。
実行のたびに何かしたか失敗したときだけ cycle.jsonl に 1 行。
"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daily as D  # noqa: E402

JST = dt.timezone(dt.timedelta(hours=9))
BUILD_LEAD = dt.timedelta(minutes=10)
SETTLE_AFTER = dt.time(21, 0)
SETTLE_DAYS = 14


def _log(out_root: Path, row: dict) -> None:
    with open(out_root / "cycle.jsonl", "a") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")


def first_post(day: dt.date) -> dt.datetime | None:
    path = D.day_file("BAC", day)
    if path is None:
        return None
    posts = D.read_bac(path, day).post_min.dropna()
    if posts.empty:
        return None
    m = int(posts.min())
    return dt.datetime.combine(day, dt.time(m // 60, m % 60), tzinfo=JST)


def step(now: dt.datetime, *, out_root: Path = D.OUT, push: bool = True, dry: bool = False) -> list[dict]:
    import decide as X
    import settle as S

    day = now.date()
    root = out_root / day.isoformat()
    done = []
    # 朝の固定
    morning = all(D.day_file(k, day) is not None for k in ("KYI", "BAC", "UKC"))
    if morning and not (root / "f.parquet").exists() and not (root / "MISSED_BUILD").exists():
        post = first_post(day)
        if post is not None and now < post - BUILD_LEAD:
            if not dry:
                rec = D.build(day, out_root=out_root, push=push)
                done.append({"action": "build", "date": day.isoformat(), "n_races": rec["n_races"], "f_sha256": rec["f_sha256"]})
            else:
                done.append({"action": "build(dry)", "date": day.isoformat()})
        elif post is not None:
            root.mkdir(parents=True, exist_ok=True)
            (root / "MISSED_BUILD").write_text(json.dumps({"at": now.isoformat(), "first_post": post.isoformat()}))
            done.append({"action": "missed_build", "date": day.isoformat(), "first_post": post.isoformat()})
    # 判断
    if (root / "f.parquet").exists() and not dry:
        r = X.decide(day, push=push, out_root=out_root, now=now)
        if r["new"]:
            done.append({"action": "decide", "date": day.isoformat(), "new": r["new"], "decided": r["decided"],
                         "bets_main": r["bets_main"], "excluded": r["excluded"]})
    # 精算
    if now.minute < 5:
        for k in range(SETTLE_DAYS + 1):
            d = day - dt.timedelta(days=k)
            r_dir = out_root / d.isoformat()
            if not (r_dir / "f.parquet").exists() or (k == 0 and now.time() < SETTLE_AFTER):
                continue
            if dry:
                continue
            r = S.settle(d, out_root=out_root)
            if r["settled_new"]:
                S.report(out_root=out_root)
                if push:
                    import ledger

                    ledger.append("ledger.jsonl", json.dumps({"kind": "settle", "version": "forward-v1", "date": d.isoformat(),
                                                              "at": now.isoformat(timespec="seconds"), "settled_new": r["settled_new"],
                                                              "unsettled": r["unsettled"], "settle_sha256": r["settle_sha256"]}), True)
                done.append({"action": "settle", **r})
    return done


def main() -> None:
    dry = "--dry" in sys.argv[1:]
    out_root = D.OUT
    out_root.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(JST)
    with (out_root / "cycle.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            done = step(now, out_root=out_root, push=not dry, dry=dry)
            for row in done:
                _log(out_root, {"at": now.isoformat(timespec="seconds"), **row})
            print(json.dumps({"at": now.isoformat(timespec="seconds"), "done": done}, ensure_ascii=False, default=str))
        except Exception as error:  # noqa: BLE001 — 失敗は残して次の回へ(launchd は 5 分後にまた呼ぶ)
            _log(out_root, {"at": now.isoformat(timespec="seconds"), "error": f"{type(error).__name__}: {error}",
                            "trace": traceback.format_exc()[-2000:]})
            raise


if __name__ == "__main__":
    main()
