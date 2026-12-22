"""SKB の日ごとのファイルを、保管庫の取得の仕組みで 1 回だけ取る(利用者の承認 2026-12-22)。

    live/.venv/bin/python -m scripts.stable_base2007.skb_fetch           # 取るものの一覧だけ(通信なし)
    live/.venv/bin/python -m scripts.stable_base2007.skb_fetch --send    # 取る

- 2026-01-04〜11-08 の 95 日(年度パックがまだ無い)と、2025 年の 4 日(年度パックと同じ文章かの照合)。
- 1 本ずつ・10 秒以上あけて、roi_loop/info_screen/fetch_joa.one を通す(同じ台帳・受領・鍵・時間帯の規則・提供元の拒否で止まる)。
"""

from __future__ import annotations

import argparse
import time
from contextlib import closing

from scripts.jrdb_archive200 import queue
from scripts.jrdb_archive200 import runner as A
from scripts.roi_loop.info_screen.fetch_joa import PAUSE, one

CHECK_DAYS = ("2025-03-01", "2025-06-01", "2025-08-31", "2025-11-01")


def urls():
    with closing(queue.connect(A.BASE / "catalog.sqlite3")) as c:
        found = c.execute("select day, url from targets where kind='SKB' and variant='daily' and url like '%.zip' and "
                          f"(day between '2026-01-01' and '2026-11-08' or day in {CHECK_DAYS}) order by day").fetchall()
    out = {day: url for day, url in found}
    assert len(out) == len(found) == 95 + len(CHECK_DAYS), len(found)
    return [out[d] for d in CHECK_DAYS] + [u for d, u in out.items() if d not in CHECK_DAYS]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--send", action="store_true")
    send = p.parse_args().send
    todo = urls()
    print(len(todo), todo[0], todo[-1], flush=True)
    for url in todo if send else ():
        outcome = one(url, "stable-flat-skb-2026")
        print(url.rsplit("/", 1)[-1], outcome, time.strftime("%H:%M:%S"), flush=True)
        if outcome not in {"CAPTURED", "ALREADY_CAPTURED", "NOT_LISTED_AT_SOURCE"}:
            print("STOPPED", flush=True)
            return
        if outcome != "ALREADY_CAPTURED":
            time.sleep(PAUSE)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
