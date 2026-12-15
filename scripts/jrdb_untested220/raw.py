"""220: unpack the stored JRDB year packs of CHA / KAB / KKA into one raw table per kind.

    live/.venv/bin/python -m scripts.jrdb_untested220.raw

Reads only the private archive (``artifacts/jrdb-archive200``: catalog + content-addressed blobs).
Every record keeps its fixed-width fields as text, plus the pack, member and day it came from.
Research only: no DB, no HTTP, nothing outside ``artifacts/jrdb-untested220`` is written.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd
from horseracing_scrape.jrdb.decode import split_records

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "artifacts/jrdb-archive200"
ART = ROOT / "artifacts/jrdb-untested220"
YEARS = range(2009, 2026)

# kind -> (data bytes without CRLF, {field: (1-based position, bytes)}) from the public specs
LAYOUTS = {
    "CHA": (
        62,
        {
            "key": (1, 8),
            "horse_number": (9, 2),
            "weekday": (11, 2),
            "workout_date": (13, 8),
            "reps": (21, 1),
            "course": (22, 2),
            "work_kind": (24, 1),
            "work_state": (25, 2),
            "rider": (27, 1),
            "furlongs": (28, 1),
            "ten_raw": (29, 3),
            "middle_raw": (32, 3),
            "last_raw": (35, 3),
            "ten_index": (38, 3),
            "middle_index": (41, 3),
            "last_index": (44, 3),
            "workout_index": (47, 3),
            "paired_result": (50, 1),
            "paired_kind": (51, 1),
            "paired_age": (52, 2),
            "paired_class": (54, 2),
        },
    ),
    "KAB": (
        70,
        {
            "kaisai_key": (1, 6),
            "date": (7, 8),
            "region": (15, 1),
            "weekday": (16, 2),
            "venue_name": (18, 4),
            "weather": (22, 1),
            "turf_state": (23, 2),
            "turf_in": (25, 1),
            "turf_mid": (26, 1),
            "turf_out": (27, 1),
            "turf_baba_sa": (28, 3),
            "straight_innermost": (31, 2),
            "straight_inner": (33, 2),
            "straight_mid": (35, 2),
            "straight_outer": (37, 2),
            "straight_outermost": (39, 2),
            "dirt_state": (41, 2),
            "dirt_in": (43, 1),
            "dirt_mid": (44, 1),
            "dirt_out": (45, 1),
            "dirt_baba_sa": (46, 3),
            "data_kubun": (49, 1),
            "consecutive_day": (50, 2),
            "turf_kind": (52, 1),
            "grass_cm": (53, 4),
            "rolled": (57, 1),
            "antifreeze": (58, 1),
            "rain_mm": (59, 5),
        },
    ),
    "KKA": (
        322,
        {
            "key": (1, 8),
            "horse_number": (9, 2),
            **{
                f"{name}_{place}": (11 + 12 * block + 3 * slot, 3)
                for block, name in enumerate(
                    (
                        "jra",
                        "koryu",
                        "other",
                        "surface",
                        "surface_distance",
                        "track_distance",
                        "rotation",
                        "turn",
                        "jockey",
                        "good",
                        "slightly_heavy",
                        "heavy",
                        "pace_s",
                        "pace_m",
                        "pace_h",
                        "season",
                        "frame",
                        "jockey_distance",
                        "jockey_track_distance",
                        "jockey_trainer",
                        "jockey_owner",
                        "jockey_blinker",
                        "trainer_owner",
                    )
                )
                for slot, place in enumerate(("1", "2", "3", "out"))
            },
            "sire_turf_rentai": (287, 3),
            "sire_dirt_rentai": (290, 3),
            "sire_mean_distance": (293, 4),
            "damsire_turf_rentai": (297, 3),
            "damsire_dirt_rentai": (300, 3),
            "damsire_mean_distance": (303, 4),
        },
    ),
}


def require(value, code):
    if not value:
        raise ValueError(code)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack(kind: str, year: int) -> tuple[str, Path]:
    with sqlite3.connect(f"file:{ARCHIVE / 'catalog.sqlite3'}?mode=ro", uri=True) as con:
        rows = con.execute(
            "select receipt_sha from targets where kind=? and variant='archive' and year=? "
            "and url like '%.zip' and outcome='CAPTURED'",
            (kind, year),
        ).fetchall()
    require(len(rows) == 1, f"PACK_NOT_UNIQUE:{kind}:{year}:{len(rows)}")
    receipt = json.loads((ARCHIVE / f"raw/receipts/{rows[0][0]}.json").read_text())
    path = Path(receipt["raw_path"])
    require(sha(path.read_bytes()) == receipt["raw_sha256"], f"PACK_SHA_MISMATCH:{kind}:{year}")
    return receipt["raw_sha256"], path


def member_day(kind: str, name: str) -> dt.date:
    stem = Path(name).name
    require(stem.startswith(kind) and stem.endswith(".txt") and len(stem) == len(kind) + 10, f"MEMBER_NAME:{name}")
    return dt.datetime.strptime(stem[len(kind) : len(kind) + 6], "%y%m%d").date()


def read_kind(kind: str, years=YEARS) -> tuple[pd.DataFrame, list[dict]]:
    length, fields = LAYOUTS[kind]
    rows, packs = [], []
    for year in years:
        try:
            pack_sha, path = pack(kind, year)
        except ValueError as error:
            packs.append({"year": year, "missing": str(error)})
            continue
        with zipfile.ZipFile(path) as archive:
            members = sorted(archive.namelist())
            # a suffixed member (CHA130917sv.txt: the 2013 typhoon substitute day) is a second
            # version of a day that already has a plain member; it is listed, never read
            odd = [n for n in members if len(Path(n).name) != len(kind) + 10]
            members = [n for n in members if n not in odd]
            for name in members:
                day = member_day(kind, name)
                raw = archive.read(name)
                stamp = dt.datetime(*archive.getinfo(name).date_time)
                records, rejected, _ = split_records(raw, length)
                require(not rejected, f"FRAMING_REJECTED:{kind}:{name}")
                for _line, _no, data in records:
                    row = {
                        "file_day": day,
                        "pack_year": year,
                        "member": Path(name).name,
                        "member_sha": sha(raw),
                        "member_time": stamp,
                    }
                    for field, (pos, size) in fields.items():
                        row[field] = data[pos - 1 : pos - 1 + size].decode("cp932", errors="strict")
                    rows.append(row)
        packs.append({"year": year, "pack_sha": pack_sha, "members": len(members), "not_read": odd})
    return pd.DataFrame(rows), packs


def read_daily(kind: str, first="2026-01-01", last="2026-11-08") -> tuple[pd.DataFrame, list[dict]]:
    """The single-day zips captured by ``fetch2026.py`` (one member each, the day's file)."""
    length, fields = LAYOUTS[kind]
    with sqlite3.connect(f"file:{ARCHIVE / 'catalog.sqlite3'}?mode=ro", uri=True) as con:
        rows = con.execute(
            "select day, receipt_sha from targets where kind=? and variant='daily' and url like '%.zip' "
            "and outcome='CAPTURED' and day between ? and ? order by day",
            (kind, first, last),
        ).fetchall()
    out, files = [], []
    for day_text, receipt_sha in rows:
        receipt = json.loads((ARCHIVE / f"raw/receipts/{receipt_sha}.json").read_text())
        path = Path(receipt["raw_path"])
        require(sha(path.read_bytes()) == receipt["raw_sha256"], f"DAILY_SHA_MISMATCH:{kind}:{day_text}")
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            require(len(names) == 1, f"DAILY_MEMBERS:{kind}:{day_text}:{names}")
            day = member_day(kind, names[0])
            require(day.isoformat() == day_text, f"DAILY_DAY_DIFFERS:{kind}:{day_text}")
            raw = archive.read(names[0])
            stamp = dt.datetime(*archive.getinfo(names[0]).date_time)
        records, rejected, _ = split_records(raw, length)
        require(not rejected, f"FRAMING_REJECTED:{kind}:{names[0]}")
        for _line, _no, data in records:
            row = {"file_day": day, "pack_year": 2026, "member": Path(names[0]).name, "member_sha": sha(raw),
                   "member_time": stamp}
            for field, (pos, size) in fields.items():
                row[field] = data[pos - 1 : pos - 1 + size].decode("cp932", errors="strict")
            out.append(row)
        files.append({"day": day_text, "zip_sha": receipt["raw_sha256"], "fetched_at": receipt["fetched_at"],
                      "last_modified": receipt.get("last_modified")})
    return pd.DataFrame(out), files


def main():
    (ART / "raw").mkdir(parents=True, exist_ok=True)
    summary = {}
    for kind in LAYOUTS:
        frame, packs = read_kind(kind)
        daily, files = read_daily(kind)
        if len(daily):
            frame = pd.concat([frame, daily], ignore_index=True)
        packs.append({"year": 2026, "daily_files": files})
        frame.to_parquet(ART / f"raw/{kind}.parquet", index=False)
        summary[kind] = {"rows": len(frame), "packs": packs}
        print(kind, len(frame), sum(1 for p in packs if "missing" in p), "missing packs")
    (ART / "raw/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
