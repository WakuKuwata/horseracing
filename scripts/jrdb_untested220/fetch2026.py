"""220: capture the 2026 single-day CHA / KAB / KKA zips through the archive collector.

    live/.venv/bin/python -m scripts.jrdb_untested220.fetch2026 --send

The user authorised this one-off capture (2026-12-15) of the 95 meeting days 2026-01-04..11-08
x 3 kinds = 285 files. Each request goes through ``jrdb_archive200.runner._collect``: the same
catalog row, receipt store, owner lock / request gate, supplier-refusal stop and window rules
as the archive runner. One request at a time under ``runner.lock`` (the runner's own tick then
just skips), at least ``PAUSE`` seconds apart, only inside the runner's general window.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sqlite3
import time
from contextlib import closing

from scripts.jrdb_archive200 import catalog, queue
from scripts.jrdb_archive200 import runner as A

KINDS = ("CHA", "KAB", "KKA")
FIRST, LAST = "2026-01-01", "2026-11-08"
PAUSE = 10.0


def pending():
    with closing(sqlite3.connect(f"file:{A.BASE / 'catalog.sqlite3'}?mode=ro", uri=True)) as con:
        return con.execute(
            "select url from targets where variant='daily' and url like '%.zip' and day between ? and ? "
            f"and kind in ({','.join('?' * len(KINDS))}) and coalesce(outcome,'') != 'CAPTURED' "
            "order by day, kind",
            (FIRST, LAST, *KINDS),
        ).fetchall()


def one(url):
    now = A.local_time(A.clock())
    settings, config, _ = A.common.load_settings(A.SETTINGS)
    if not A.general_window(now, config["official_calendar"]):
        return "WINDOW_CLOSED"
    target = catalog.classify(url, now.date())
    with (A.BASE / "runner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with closing(queue.connect(A.BASE / "catalog.sqlite3")) as connection:
            if queue.stopped(connection) is not None:
                return "ARCHIVE_STOPPED"
            return A._collect(
                connection,
                A.ArchiveStore(A.BASE / "raw"),
                (target, None, {"research": "220-2026-daily"}),
                policy_path=A.Path(settings["policy_path"]),
                config=config,
                now_clock=A.clock,
            )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args(argv)
    os.umask(0o077)  # the archive tree is private (same as the runner)
    todo = [row[0] for row in pending()]
    print(json.dumps({"pending": len(todo)}), flush=True)
    if not args.send:
        return
    for url in todo:
        outcome = one(url)
        print(json.dumps({"url": url.rsplit("/", 1)[-1], "outcome": outcome, "at": time.strftime("%H:%M:%S")}), flush=True)
        if outcome not in {"CAPTURED", "NOT_LISTED_AT_SOURCE"}:
            break
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
