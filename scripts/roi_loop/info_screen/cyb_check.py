"""CYB の年度パック(2012〜2018)の指数が、当時の日ごとのファイルと同じ値かを照らし合わせる(レースの結果は使わない)。

    live/.venv/bin/python scripts/roi_loop/info_screen/cyb_check.py

日ごとのファイル(lzh・2026-12-21 取得の 21 本)を受領記録と sha で照合して bsdtar で展開し、
cyb_src/raw/CYB.parquet の同じ file_day の行と (key, horse_number) で突き合わせる。
出力: artifacts/roi_loop/info_screen/cyb_check.json(値は書かない・一致率と時刻だけ)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cyb  # noqa: E402
import fetch_joa  # noqa: E402
from scripts.jrdb_untested220 import raw as J  # noqa: E402

ARCHIVE = ROOT / "artifacts/jrdb-archive200"
OUT = ROOT / "artifacts/roi_loop/info_screen"
COLS = ("workout_index", "finish_index", "week_before_index", "finish_change_code")


def daily(url: str) -> tuple[dt.date, dt.datetime, pd.DataFrame]:
    with sqlite3.connect(f"file:{ARCHIVE / 'catalog.sqlite3'}?mode=ro", uri=True) as con:
        row = con.execute("select day, receipt_sha, outcome from targets where url=?", (url,)).fetchone()
    if row is None or row[2] != "CAPTURED":
        raise SystemExit(f"NOT_CAPTURED:{url}:{row}")
    receipt = json.loads((ARCHIVE / f"raw/receipts/{row[1]}.json").read_text())
    blob = Path(receipt["raw_path"])
    body = blob.read_bytes()
    if hashlib.sha256(body).hexdigest() != receipt["raw_sha256"]:
        raise SystemExit(f"BLOB_SHA:{url}")
    day = dt.date.fromisoformat(row[0])
    want = f"CYB{day:%y%m%d}.txt"
    listing = subprocess.run(["bsdtar", "-tvf", str(blob)], capture_output=True, text=True, check=True).stdout.splitlines()
    line = [x for x in listing if x.split()[-1] == want]
    if len(line) != 1:
        raise SystemExit(f"LZH_MEMBERS:{url}:{listing}")
    stamp = " ".join(line[0].split()[-4:-1])  # 例: "Mar  2 17:41" または "Mar  2  2012"
    raw = subprocess.run(["bsdtar", "-xOf", str(blob), want], capture_output=True, check=True).stdout
    length, fields = 94, cyb.FIELDS
    records, rejected, _ = J.split_records(raw, length)
    if rejected:
        raise SystemExit(f"FRAMING:{url}")
    rows = [{f: data[p - 1 : p - 1 + n].decode("cp932", errors="strict") for f, (p, n) in fields.items()}
            for _l, _n, data in records]
    return day, stamp, pd.DataFrame(rows)


def main() -> None:
    pack = pd.read_parquet(OUT / "cyb_src/raw/CYB.parquet")
    pack["file_day"] = pd.to_datetime(pack.file_day).dt.date
    keys = ["key", "horse_number"]
    out = []
    for url in fetch_joa.CYB_DAYS:
        day, stamp, d = daily(url)
        p = pack[pack.file_day == day]
        m = d.merge(p[keys + list(COLS) + ["member_time"]], on=keys, how="outer", suffixes=("_d", "_p"), indicator=True)
        both = m[m._merge == "both"]
        same = {c: float((both[c + "_d"].str.strip() == both[c + "_p"].str.strip()).mean()) for c in COLS}
        diff = {}
        for c in ("workout_index", "finish_index"):
            a = pd.to_numeric(both[c + "_d"].str.strip(), errors="coerce")
            b = pd.to_numeric(both[c + "_p"].str.strip(), errors="coerce")
            ok = a.notna() & b.notna()
            diff[c] = {"mean_abs": round(float((a - b)[ok].abs().mean()), 3) if ok.any() else None,
                       "corr": round(float(a[ok].corr(b[ok])), 4) if ok.sum() > 2 else None}
        out.append({"day": day.isoformat(), "daily_stamp": stamp,
                    "pack_member_time": str(p.member_time.iloc[0]) if len(p) else None,
                    "daily_rows": len(d), "pack_rows": len(p), "matched": len(both),
                    "only_daily": int((m._merge == "left_only").sum()), "only_pack": int((m._merge == "right_only").sum()),
                    "same": {k: round(v, 4) for k, v in same.items()}, "diff": diff})
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    (OUT / "cyb_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
