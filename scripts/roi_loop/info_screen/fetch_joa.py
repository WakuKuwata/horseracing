"""JOA(情報データ)の年度パック 2009〜2025 と CYB の日ごとのファイル 21 本(照らし合わせ用)・95 本(2026 年・第 11 回用)を、保管庫の取得の仕組みで 1 回だけ取る(利用者の承認 2026-12-19・月曜 12-21 に実行)。

    live/.venv/bin/python scripts/roi_loop/info_screen/fetch_joa.py           # 取るものの一覧だけ(通信なし)
    live/.venv/bin/python scripts/roi_loop/info_screen/fetch_joa.py --send    # 取る

1 本ずつ・10 秒以上あけて、jrdb_archive200.runner._collect を通す(同じ台帳の行・受領・鍵・要求の門・提供元の拒否で止まる・時間帯の規則)。
年度パックは開催のない平日の 10〜23 時しか通らない(門の規則)。
保管庫の分類表には JO フォルダの JOA が無いので、このプロセスの中だけで「JO → JOA」を足す(常駐の取得には触れない)。
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.jrdb_archive200 import catalog, queue  # noqa: E402
from scripts.jrdb_archive200 import runner as A  # noqa: E402

URLS = [f"https://jrdb.com/member/datazip/Jo/JOA_{y}.zip" for y in range(2009, 2026)]
# 調教分析 CYB の日ごとのファイル(2012〜2018 年・各年 3/1・7/1・11/1 以降の最初の日=21 本・2026-12-20 利用者承認)。
# 年度パックの指数が作り直された値か、当時の値かを照らし合わせるためだけに取る(レースの結果は使わない)。
CYB_DAYS = [
    f"https://jrdb.com/member/data/Cyb/CYB{d}.lzh"
    for d in (
        "120303 120701 121103 130302 130706 131102 140301 140705 141101 150301 150704 "
        "151101 160305 160702 161105 170304 170701 171103 180303 180701 181103"
    ).split()
]
# 第 11 回(CYB 指数の採点)の 2026 年分: 年度パックがまだ無いので日ごとの zip(1/4〜11/8 の 95 本・2026-12-20 利用者承認)。
CYB_2026_SQL = ("select url from targets where kind='CYB' and variant='daily' and url like '%.zip' "
                "and day between '2026-01-01' and '2026-11-08' order by day")
PAUSE = 10.0


def one(url, research):
    now = A.local_time(A.clock())
    settings, config, _ = A.common.load_settings(A.SETTINGS)
    if not A.historical_window(now, config["official_calendar"]):
        return "HISTORY_WINDOW_CLOSED"
    target = catalog.classify(url, now.date())
    with (A.BASE / "runner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with closing(queue.connect(A.BASE / "catalog.sqlite3")) as connection:
            if queue.stopped(connection) is not None:
                return "ARCHIVE_STOPPED"
            row = connection.execute("select outcome from targets where url=?", (url,)).fetchone()
            if row and row[0] == "CAPTURED":
                return "ALREADY_CAPTURED"
            return A._collect(
                connection,
                A.ArchiveStore(A.BASE / "raw"),
                (target, None, {"research": research}),
                policy_path=A.Path(settings["policy_path"]),
                config=config,
                now_clock=A.clock,
            )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args(argv)
    catalog._ALIASES["JO"] = frozenset({"JOA"})  # このプロセスの中だけ
    os.umask(0o077)
    with closing(queue.connect(A.BASE / "catalog.sqlite3")) as connection:
        cyb_2026 = [r[0] for r in connection.execute(CYB_2026_SQL)]
    if len(cyb_2026) != 95:
        raise SystemExit(f"CYB_2026_COUNT:{len(cyb_2026)}")
    groups = [(URLS, "info-screen-joa"), (CYB_DAYS, "info-screen-cyb-daily-check"), (cyb_2026, "roi-loop-r11-cyb-2026")]
    for urls, _ in groups:
        targets = [catalog.classify(u, A.local_time(A.clock()).date()) for u in urls]
        print(json.dumps({"targets": [(t.kind, t.variant, str(t.day or t.year)) for t in targets]}), flush=True)
    if not args.send:
        return
    for urls, research in groups:  # 片方で止まっても、もう片方は試す(提供元の拒否・門の閉じは両方で止まる)
        for url in urls:
            outcome = one(url, research)
            print(json.dumps({"url": url.rsplit("/", 1)[-1], "outcome": outcome, "at": time.strftime("%H:%M:%S")}), flush=True)
            if outcome in {"HISTORY_WINDOW_CLOSED", "ARCHIVE_STOPPED"}:
                return
            if outcome not in {"CAPTURED", "ALREADY_CAPTURED", "NOT_LISTED_AT_SOURCE"}:
                break
            time.sleep(PAUSE)


if __name__ == "__main__":
    main()
